"""Make the README's before-and-after pictures and the web page's landing demo, from real runs.

Each picture (the bundled samples, and the public-domain pictures in docs/readme/sources/) is shrunk to
256 px on the long side, then enlarged 4x twice: once with a plain Lanczos resize ("before") and once by
Natural, Re:Solution's Kandinsky ImageSR 2.0 mode, at Creativity 0 and the Rich level (its own 4x). The two
halves are shown side by side with a divider, and two loupes zoom into the same detail in each. Nothing
is retouched.

Three strips show features at work on the same crop: Natural's Creativity dial (0, 4 and 8), the quality
modes side by side (Faithful, Photo-real and Natural), and "Same size, cleaned up" on a deliberately
compressed, noisy picture.

    .venv/bin/python scripts/make_showcase.py           # needs Natural downloaded and an Apple or NVIDIA GPU

Writes docs/readme/showcase-<name>.jpg, docs/readme/feature-<name>.jpg, site/assets/showcase/,
docs/readme/hero-before.jpg / hero-after.jpg (small copies for the
README's hero) and upscaler/web/samples/demo-before.jpg / demo-after.jpg.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SAMPLES = ROOT / "upscaler" / "web" / "samples"
SOURCES = ROOT / "docs" / "readme" / "sources"
OUT = ROOT / "docs" / "readme"
SITE = ROOT / "site" / "assets" / "showcase"
FONT = ROOT / "upscaler" / "web" / "fonts" / "inter-latin-wght-normal.woff2"
SERIF_FONT = ROOT / "upscaler" / "web" / "fonts" / "noto-serif-latin-wght-normal.woff2"
SCALE = 4
SMALL_EDGE = 256

# name -> (picture, the detail the loupes zoom into: x, y, size in the 4x result, and a caption)
SHOWCASE = {
    "food": (SAMPLES / "food.jpg", (470, 560, 150), "Food · carrot tops, nut shells and a steel scoop"),
    "old-photo": (SAMPLES / "old-photo.jpg", (300, 330, 150), "Old photo · rivets, steel and fabric from a 1920 print"),
    "interior": (SAMPLES / "interior.jpg", (560, 330, 150), "Interior · wood grain, stone and garden leaves"),
    "product": (SAMPLES / "product.jpg", (560, 380, 140), "Product · polished silver and a crisp ebony handle"),
    "bedroom": (SOURCES / "bedroom.jpg", (340, 290, 150), "Bedroom · a gilded headboard and silk damask"),
    "damascus-room": (SOURCES / "damascus-room.jpg", (300, 420, 150), "Damascus Room · painted panels and inlaid niches"),
    "armchairs": (SOURCES / "armchairs.jpg", (650, 110, 150), "Armchairs · embroidered crewelwork fabric"),
    "portrait": (SOURCES / "portrait.jpg", (170, 210, 150), "Portrait · faces and beards from an 1860s print"),
    "pocket-watch": (SOURCES / "pocket-watch.jpg", (450, 440, 140), "Pocket watch · engraved gold and enamel numerals"),
    "flowers": (SOURCES / "flowers.jpg", (330, 170, 150), "Flowers · petals and leaves from a 1716 painting"),
}
DEMO = ("food", (180, 300, 640, 420))  # the landing page's slider: x, y, width, height in the 4x result


def _font(size: int, weight: str = "SemiBold", path: Path = FONT) -> ImageFont.FreeTypeFont:
    font = ImageFont.truetype(str(path), size)
    try:
        font.set_variation_by_name(weight)
    except (OSError, ValueError):
        pass
    return font


def _quarter(path: Path) -> tuple[np.ndarray, tuple[int, int]]:
    """The picture shrunk to SMALL_EDGE on the long side (area average), and the 4x size."""
    original = Image.open(path).convert("RGB")
    w, h = original.size
    factor = SMALL_EDGE / max(w, h)
    small = original.resize((max(1, round(w * factor)), max(1, round(h * factor))), Image.BOX)
    return np.asarray(small), (small.width * SCALE, small.height * SCALE)


def _natural(engine, rgb: np.ndarray) -> np.ndarray:
    return engine.upscale(rgb, SCALE, progress=lambda f, m: None, cancel=threading.Event(), creativity=0)


def _chip(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, *, anchor_right: bool = False) -> None:
    font = _font(17)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    w, h = right - left + 24, bottom - top + 14
    x, y = (xy[0] - w, xy[1]) if anchor_right else xy
    draw.rounded_rectangle((x, y, x + w, y + h), radius=h // 2, fill=(28, 21, 18, 215))
    draw.text((x + 12, y + 7 - top), text, font=font, fill=(244, 241, 226, 255))


def _loupe(image: Image.Image, box: tuple[int, int, int], size: int) -> Image.Image:
    x, y, s = box
    crop = image.crop((x, y, x + s, y + s)).resize((size, size), Image.LANCZOS)
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, size - 1, size - 1), radius=18, fill=255)
    framed = Image.new("RGBA", (size, size))
    framed.paste(crop, (0, 0), mask)
    return framed


def compose(before: Image.Image, after: Image.Image, box: tuple[int, int, int]) -> Image.Image:
    """Left half plain, right half Natural, a divider with a handle, labels, and two loupes."""
    w, h = after.size
    canvas = before.copy().convert("RGBA")
    canvas.paste(after.crop((w // 2, 0, w, h)), (w // 2, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.rectangle((w // 2 - 1, 0, w // 2 + 1, h), fill=(255, 253, 248, 235))
    r = 22
    draw.ellipse((w // 2 - r, h // 2 - r, w // 2 + r, h // 2 + r), fill=(255, 253, 248, 245))
    for sign in (-1, 1):
        cx = w // 2 + sign * 8
        draw.polygon([(cx + sign * 6, h // 2), (cx, h // 2 - 7), (cx, h // 2 + 7)], fill=(81, 50, 41, 255))
    if w >= 900:
        _chip(draw, (16, 16), f"Before · {w // SCALE} × {h // SCALE}, plain 4× enlargement")
        _chip(draw, (w - 16, 16), "After · Natural 4× (Creativity 0)", anchor_right=True)
    else:
        _chip(draw, (16, 16), "Before · plain 4×")
        _chip(draw, (w - 16, 16), "After · Natural 4×", anchor_right=True)

    x, y, s = box
    draw.rounded_rectangle((x, y, x + s, y + s), radius=10, outline=(242, 198, 109, 255), width=3)
    size = min(250, h // 3)
    shadow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    gap, margin = 14, 18
    positions = [(w - margin - 2 * size - gap, h - margin - size), (w - margin - size, h - margin - size)]
    for px, py in positions:
        ImageDraw.Draw(shadow).rounded_rectangle((px, py + 6, px + size, py + size + 6), radius=18, fill=(0, 0, 0, 120))
    canvas = Image.alpha_composite(canvas, shadow.filter(ImageFilter.GaussianBlur(8)))
    for (px, py), source, label in zip(positions, (before, after), ("Before, zoomed", "Natural, zoomed"), strict=True):
        canvas.alpha_composite(_loupe(source, box, size), (px, py))
        _chip(ImageDraw.Draw(canvas, "RGBA"), (px + 10, py + 10), label)
    return canvas.convert("RGB")


def strip(panels: list[tuple[str, Image.Image]], title: str) -> Image.Image:
    """Crops side by side on a warm card, each with its label, under a title."""
    gap, pad, head = 16, 24, 64
    size = panels[0][1].width
    w = pad * 2 + len(panels) * size + (len(panels) - 1) * gap
    h = head + size + pad
    card = Image.new("RGB", (w, h), (251, 249, 241))
    draw = ImageDraw.Draw(card)
    draw.text((pad, 20), title, font=_font(26, "SemiBold", SERIF_FONT), fill=(81, 50, 41))
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, size - 1, size - 1), radius=16, fill=255)
    for i, (label, image) in enumerate(panels):
        x = pad + i * (size + gap)
        card.paste(image.convert("RGB"), (x, head), mask)
        overlay = card.convert("RGBA")
        _chip(ImageDraw.Draw(overlay, "RGBA"), (x + 10, head + 10), label)
        card = overlay.convert("RGB")
    return card


def _crop(image: Image.Image, box: tuple[int, int, int]) -> Image.Image:
    x, y, s = box
    return image.crop((x, y, x + s, y + s))


def feature_creativity(engine) -> Image.Image:
    """Natural's Creativity dial on the same crop of the flower painting: 0, 4 and 8."""
    small, size = _quarter(SOURCES / "flowers.jpg")
    box = (300, 120, 340)
    panels = [("Plain 4×", _crop(Image.fromarray(small).resize(size, Image.LANCZOS), box))]
    for level, word in ((0, "strict"), (4, "balanced"), (8, "reimagined")):
        result = engine.upscale(small, SCALE, progress=lambda f, m: None, cancel=threading.Event(), creativity=level)
        panels.append((f"Creativity {level} · {word}", _crop(Image.fromarray(result), box)))
    return strip(panels, "Natural's Creativity dial: from strict to reimagined")


def feature_modes() -> Image.Image:
    """The same crop of the bedroom in Faithful, Photo-real Balanced and Natural Balanced, at 4x."""
    from upscaler.pipeline_image import upscale_array

    small, size = _quarter(SOURCES / "bedroom.jpg")
    box = (250, 230, 340)
    panels = [("Plain 4×", _crop(Image.fromarray(small).resize(size, Image.LANCZOS), box))]
    for route, label in (("faithful", "Faithful"), ("photoreal:balanced", "Photo-real"), ("natural:balanced", "Natural")):
        result = upscale_array(small, route, size, progress=lambda f, m: None, cancel=threading.Event())
        panels.append((label, _crop(Image.fromarray(result), box)))
    return strip(panels, "One picture, four ways: pick the look you want")


def feature_same_size() -> Image.Image:
    """'Same size, cleaned up' on a deliberately damaged copy of the portrait: heavy JPEG and noise."""
    import io

    from upscaler.pipeline_image import upscale_array

    original = Image.open(SOURCES / "portrait.jpg").convert("RGB")
    rng = np.random.default_rng(7)
    noisy = np.clip(np.asarray(original, np.float32) + rng.normal(0, 7, (original.height, original.width, 1)), 0, 255)
    buffer = io.BytesIO()
    Image.fromarray(noisy.astype(np.uint8)).save(buffer, "JPEG", quality=14)
    damaged = np.asarray(Image.open(io.BytesIO(buffer.getvalue())).convert("RGB"))
    size = (damaged.shape[1], damaged.shape[0])
    box = (140, 180, 340)
    panels = [("Compressed and noisy", _crop(Image.fromarray(damaged), box))]
    for route, label in (("faithful", "Faithful · Same size"), ("natural:balanced", "Natural · Same size")):
        result = upscale_array(damaged, route, size, progress=lambda f, m: None, cancel=threading.Event())
        panels.append((label, _crop(Image.fromarray(result), box)))
    return strip(panels, "Same size, cleaned up: noise and JPEG blocks gone, size unchanged")


def social_preview(before: Image.Image, after: Image.Image) -> Image.Image:
    """The 1280 x 640 card GitHub and chat apps show for a link to the repository."""
    w, h = 1280, 640
    card = Image.new("RGB", (w, h), (244, 241, 226))
    glow = Image.new("RGB", (w, h), (244, 241, 226))
    draw = ImageDraw.Draw(glow)
    for (cx, cy, r, colour) in ((120, 40, 520, (233, 176, 74)), (1180, 80, 480, (179, 139, 208)), (700, 660, 420, (157, 179, 58))):
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=colour)
    card = Image.blend(card, glow.filter(ImageFilter.GaussianBlur(160)), 0.35)
    draw = ImageDraw.Draw(card)
    draw.text((72, 140), "Re:Solution", font=_font(92, "SemiBold", SERIF_FONT), fill=(81, 50, 41))
    draw.rounded_rectangle((76, 272, 236, 282), radius=5, fill=(168, 111, 26))
    draw.text((72, 312), "More resolution. Problem solved.", font=_font(31), fill=(81, 50, 41))
    for i, line in enumerate(("Free AI upscaler: pictures up to 16K,", "videos to 4K, on your own Mac or PC.")):
        draw.text((72, 380 + i * 40), line, font=_font(28, "Regular"), fill=(107, 85, 72))
    frame = (700, 120, 1208, 120 + round(508 * after.height / after.width))
    fw, fh = frame[2] - frame[0], frame[3] - frame[1]
    half = after.resize((fw, fh), Image.LANCZOS)
    left = before.resize((fw, fh), Image.LANCZOS).crop((0, 0, fw // 2, fh))
    half.paste(left, (0, 0))
    mask = Image.new("L", (fw, fh), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, fw - 1, fh - 1), radius=26, fill=255)
    draw.rounded_rectangle((frame[0] - 8, frame[1] - 8, frame[2] + 8, frame[3] + 8), radius=32, fill=(255, 253, 248))
    card.paste(half, frame[:2], mask)
    draw.rectangle((frame[0] + fw // 2 - 2, frame[1], frame[0] + fw // 2 + 2, frame[3]), fill=(255, 253, 248))
    for label, x in (("Before", frame[0] + 18), ("Natural 4×", frame[2] - 160)):
        draw.rounded_rectangle((x, frame[1] + 16, x + 142, frame[1] + 54), radius=19, fill=(28, 21, 18))
        draw.text((x + 18, frame[1] + 22), label, font=_font(22), fill=(244, 241, 226))
    return card


def main() -> None:
    from upscaler.hardware import detect_hardware, natural_support
    from upscaler.kandinsky import get_natural_engine

    hardware = detect_hardware()
    engine = get_natural_engine(hardware)
    if engine is None or not natural_support(hardware)[0] or not engine.weights_present():
        sys.exit("Natural isn't downloaded or can't run on this computer.")
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    only = set(sys.argv[1:])  # names to make; all of them when none are given
    for name, (path, box, caption) in SHOWCASE.items():
        if only and name not in only and not (name == DEMO[0] and "demo" in only):
            continue
        small, size = _quarter(path)
        before = Image.fromarray(small).resize(size, Image.LANCZOS)
        after = Image.fromarray(_natural(engine, small))
        results[name] = (before, after)
        compose(before, after, box).save(OUT / f"showcase-{name}.jpg", quality=86, optimize=True, progressive=True)
        SITE.mkdir(parents=True, exist_ok=True)  # the website's sliders: each half on its own
        before.save(SITE / f"{name}-before.jpg", quality=84, optimize=True, progressive=True)
        after.save(SITE / f"{name}-after.jpg", quality=84, optimize=True, progressive=True)
        print(f"showcase-{name}.jpg  {caption}")
    for feature, make in (("creativity", lambda: feature_creativity(engine)), ("modes", feature_modes),
                          ("same-size", feature_same_size)):  # fmt: skip
        if only and feature not in only:
            continue
        image = make()
        image.save(OUT / f"feature-{feature}.jpg", quality=86, optimize=True, progressive=True)
        image.save(SITE / f"feature-{feature}.jpg", quality=84, optimize=True, progressive=True)
        print(f"feature-{feature}.jpg")
    name, (x, y, w, h) = DEMO
    if name not in results:
        engine.release()
        return
    before, after = results[name]
    before.crop((x, y, x + w, y + h)).save(SAMPLES / "demo-before.jpg", quality=86, optimize=True)
    after.crop((x, y, x + w, y + h)).save(SAMPLES / "demo-after.jpg", quality=86, optimize=True)
    for kind, image in (("before", before), ("after", after)):  # small copies the README's hero embeds
        piece = image.crop((x, y, x + w, y + h)).resize((480, round(480 * h / w)), Image.LANCZOS)
        piece.save(OUT / f"hero-{kind}.jpg", quality=80, optimize=True)
    print("demo-before.jpg, demo-after.jpg, hero-before.jpg, hero-after.jpg")
    social_preview(before.crop((x, y, x + w, y + h)), after.crop((x, y, x + w, y + h))).save(
        OUT / "social-preview.png", optimize=True
    )
    print("social-preview.png")
    engine.release()


if __name__ == "__main__":
    main()
