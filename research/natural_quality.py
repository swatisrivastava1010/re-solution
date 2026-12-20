"""Quality check for Natural (Kandinsky ImageSR 2.0), after Upcello's parity harness.

Each picture is shrunk by the scale (area average), enlarged back by an engine through the app's own
tiled path (upscaler.kandinsky.base.run_tiles), and scored against the original: PSNR, SSIM on
luminance, and the mean CIEDE2000 colour difference (below 1 can't be seen; Upcello reports it too).
Generative upscalers invent detail, so their PSNR is modest by nature; the numbers are for comparing
engines and settings on the same pictures, not for ranking against classic upscalers.

    .venv/bin/python research/natural_quality.py run --engine mlx --scale 4 --out /tmp/q/mlx
    .venv/bin/python research/natural_quality.py run --engine torch --scale 4 --out /tmp/q/torch
    .venv/bin/python research/natural_quality.py compare /tmp/q/torch /tmp/q/mlx

Run each engine in its own process: two copies of the 8 GB model don't fit beside each other.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SAMPLES = sorted(p for p in (ROOT / "upscaler" / "web" / "samples").glob("*.jpg") if not p.stem.endswith("-thumb"))


# --- Metrics ---------------------------------------------------------------------------------


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0**2 / mse))


def _luma(rgb: np.ndarray) -> np.ndarray:
    return rgb.astype(np.float64) @ np.array([0.299, 0.587, 0.114])


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """SSIM on luminance with an 11 px Gaussian window (sigma 1.5), as in Wang et al. 2004."""
    import cv2

    x, y = _luma(a), _luma(b)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2

    def blur(img):
        return cv2.GaussianBlur(img, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)

    mx, my = blur(x), blur(y)
    sxx, syy, sxy = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
    value = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return float(value.mean())


def _lab(rgb: np.ndarray) -> np.ndarray:
    srgb = rgb.astype(np.float64) / 255.0
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    xyz = linear @ np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                             [0.0193339, 0.1191920, 0.9503041]]).T  # fmt: skip
    xyz /= np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def delta_e2000(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-pixel CIEDE2000 between two sRGB pictures (Sharma, Wu and Dalal's formulation)."""
    l1, a1, b1 = np.moveaxis(_lab(a), -1, 0)
    l2, a2, b2 = np.moveaxis(_lab(b), -1, 0)
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    cbar7 = ((c1 + c2) / 2) ** 7
    g = 0.5 * (1 - np.sqrt(cbar7 / (cbar7 + 25.0**7)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dlp, dcp = l2 - l1, c2p - c1p
    dh = h2p - h1p
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(c1p * c2p == 0, 0, dh)
    dhp = 2 * np.sqrt(c1p * c2p) * np.sin(np.radians(dh / 2))
    lbar, cbarp = (l1 + l2) / 2, (c1p + c2p) / 2
    hsum = h1p + h2p
    hbar = np.where(np.abs(h1p - h2p) > 180, (hsum + 360) / 2, hsum / 2)
    hbar = np.where(c1p * c2p == 0, hsum, hbar) % 360
    t = (1 - 0.17 * np.cos(np.radians(hbar - 30)) + 0.24 * np.cos(np.radians(2 * hbar))
         + 0.32 * np.cos(np.radians(3 * hbar + 6)) - 0.20 * np.cos(np.radians(4 * hbar - 63)))  # fmt: skip
    sl = 1 + 0.015 * (lbar - 50) ** 2 / np.sqrt(20 + (lbar - 50) ** 2)
    sc, sh = 1 + 0.045 * cbarp, 1 + 0.015 * cbarp * t
    cbarp7 = cbarp**7
    rt = -2 * np.sqrt(cbarp7 / (cbarp7 + 25.0**7)) * np.sin(np.radians(60 * np.exp(-(((hbar - 275) / 25) ** 2))))
    return np.sqrt((dlp / sl) ** 2 + (dcp / sc) ** 2 + (dhp / sh) ** 2 + rt * (dcp / sc) * (dhp / sh))


def scores(result: np.ndarray, original: np.ndarray) -> dict:
    de = delta_e2000(result, original)
    return {
        "psnr": round(psnr(result, original), 3),
        "ssim": round(ssim(result, original), 4),
        "delta_e": round(float(de.mean()), 3),
        "delta_e_under_2": round(float((de < 2).mean()), 4),
    }


# --- Running an engine -----------------------------------------------------------------------


class _Route:
    """One of the app's other ways to enlarge a picture (pipeline_image.UPSCALE_ROUTES), for comparison."""

    def __init__(self, route: str):
        self.route = route

    def upscale(self, rgb, scale, *, progress, cancel, creativity=4):
        from upscaler.pipeline_image import upscale_array

        size = (rgb.shape[1] * scale, rgb.shape[0] * scale)
        return upscale_array(rgb, self.route, size, progress=progress, cancel=cancel)


def _engine(name: str):
    if name.startswith("route:"):
        return _Route(name.split(":", 1)[1])
    if name.startswith("mlx"):
        from upscaler.kandinsky.mlx_engine import MLXNaturalEngine

        return MLXNaturalEngine(quantize=name == "mlx-q8", idle_seconds=3600)
    from upscaler.kandinsky.torch_engine import TorchNaturalEngine

    return TorchNaturalEngine(None if name == "torch" else name.split("-", 1)[1])


def _shrink(rgb: np.ndarray, scale: int) -> tuple[np.ndarray, np.ndarray]:
    """The original cropped to a multiple of `scale`, and its area-average reduction."""
    h, w = (rgb.shape[0] // scale) * scale, (rgb.shape[1] // scale) * scale
    original = np.ascontiguousarray(rgb[:h, :w])
    small = np.asarray(Image.fromarray(original).resize((w // scale, h // scale), Image.BOX))
    return original, small


def run(engine_name: str, scale: int, creativity: int, out: Path, pictures: list[Path]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    engine = _engine(engine_name)
    report = {"engine": engine_name, "scale": scale, "creativity": creativity, "pictures": {}}
    for path in pictures:
        original, small = _shrink(np.asarray(Image.open(path).convert("RGB")), scale)
        started = time.perf_counter()
        result = engine.upscale(
            small, scale, progress=lambda f, m: None, cancel=threading.Event(), creativity=creativity
        )
        seconds = time.perf_counter() - started
        Image.fromarray(result).save(out / f"{path.stem}.png")
        bicubic = np.asarray(Image.fromarray(small).resize(original.shape[1::-1], Image.BICUBIC))
        report["pictures"][path.stem] = {
            "seconds": round(seconds, 2),
            **scores(result, original),
            "bicubic": scores(bicubic, original),
        }
        print(path.stem, report["pictures"][path.stem], flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))


def compare(folders: list[Path]) -> None:
    """Each folder's scores, and how far each one's pictures are from the first folder's."""
    reports = [json.loads((folder / "report.json").read_text()) for folder in folders]
    names = list(reports[0]["pictures"])
    header = f"{'picture':12s} " + " ".join(f"{r['engine']:>34s}" for r in reports)
    print(header)
    for name in names:
        cells = []
        for report, folder in zip(reports, folders, strict=True):
            s = report["pictures"][name]
            agree = psnr(np.asarray(Image.open(folder / f"{name}.png")), np.asarray(Image.open(folders[0] / f"{name}.png")))
            cells.append(f"{s['psnr']:6.2f}dB {s['ssim']:.3f} dE{s['delta_e']:.2f} ~{agree:5.1f}")
        print(f"{name:12s} " + " ".join(f"{c:>34s}" for c in cells))
    bic = reports[0]["pictures"]
    print("bicubic      " + " ".join(f"{bic[n]['bicubic']['psnr']:.2f}dB" for n in names))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--engine", default="mlx", help="mlx, mlx-q8, torch, torch-mps, torch-cuda, torch-cpu, or route:<one of the app's routes, e.g. photoreal:rich or faithful>")
    r.add_argument("--scale", type=int, default=4, choices=(2, 4))
    r.add_argument("--creativity", type=int, default=4, choices=range(9))
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("pictures", nargs="*", type=Path)
    c = sub.add_parser("compare")
    c.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        run(args.engine, args.scale, args.creativity, args.out, args.pictures or SAMPLES)
    else:
        compare(args.folders)


if __name__ == "__main__":
    main()
