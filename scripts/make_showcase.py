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
    "damascus-room": (SOURCES / "damascus-room.jpg", (156, 490, 80), "Damascus Room · painted panels and inlaid niches"),
    "armchairs": (SOURCES / "armchairs.jpg", (650, 110, 150), "Armchairs · embroidered crewelwork fabric"),
    "portrait": (SOURCES / "portrait.jpg", (170, 210, 150), "Portrait · faces and beards from an 1860s print"),
    "pocket-watch": (SOURCES / "pocket-watch.jpg", (546, 396, 109), "Pocket watch · engraved gold and enamel numerals"),
    "flowers": (SOURCES / "flowers.jpg", (330, 170, 150), "Flowers · petals and leaves from a 1716 painting"),
    # Real people (NASA, public domain), framed like Upcello's portrait sample: a 384 x 256 copy, enlarged 4x.
    "astronaut-meir": (SOURCES / "astronaut-meir.jpg", (835, 345, 150), "Jessica Meir · skin, curls and spacesuit fabric", 384),
    "astronaut-menon": (SOURCES / "astronaut-menon.jpg", (690, 290, 150), "Anil Menon · skin, eyes and a broad smile", 384),
    "crew": (SOURCES / "crew.jpg", (1045, 320, 140), "Crew-11 · four faces, mission patches and flight suits", 384),
}
DEMO = ("bedroom", (120, 220, 640, 420))  # the landing slider: x, y, width, height in the 4x result


def _font(size: int, weight: str = "SemiBold", path: Path = FONT) -> ImageFont.FreeTypeFont:
    font = ImageFont.truetype(str(path), size)
    try:
        font.set_variation_by_name(weight)
    except (OSError, ValueError):
        pass
    return font


def _quarter(path: Path, edge: int = SMALL_EDGE) -> tuple[np.ndarray, tuple[int, int]]:
    """The picture shrunk to `edge` px on the long side (area average), and the 4x size."""
    original = Image.open(path).convert("RGB")
    w, h = original.size
    factor = edge / max(w, h)
    small = original.resize((max(1, round(w * factor)), max(1, round(h * factor))), Image.BOX)
    return np.asarray(small), (small.width * SCALE, small.height * SCALE)


def _natural(engine, rgb: np.ndarray) -> np.ndarray:
    return engine.upscale(rgb, SCALE, progress=lambda f, m: None, cancel=threading.Event(), creativity=0)


def _chip(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, *, anchor_right: bool = False,
          outline: tuple[int, int, int, int] | None = None, size: int = 17) -> None:
    font = _font(size)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    w, h = right - left + 26, bottom - top + 14
    x, y = (xy[0] - w, xy[1]) if anchor_right else xy
    draw.rounded_rectangle((x, y, x + w, y + h), radius=h // 2, fill=(20, 16, 14, 190), outline=outline, width=2 if outline else 0)
    draw.text((x + 13, y + 7 - top), text, font=font, fill=(244, 241, 226, 255))


def _rounded(image: Image.Image, radius: int) -> Image.Image:
    mask = Image.new("L", image.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, image.width - 1, image.height - 1), radius=radius, fill=255)
    framed = Image.new("RGBA", image.size)
    framed.paste(image.convert("RGB"), (0, 0), mask)
    return framed


ZOOM = 2  # how far the panel magnifies the 4x result, as in Upcello's portrait sample
NATURAL_LINE = (157, 179, 58, 255)  # the olive of Natural's mode colour, brightened
NEUTRAL_LINE = (244, 241, 226, 150)


def compose(before: Image.Image, after: Image.Image, box: tuple[int, int, int]) -> Image.Image:
    """Upcello's layout: plain on the left, Natural on the right, a thin divider with a handle, outlined
    labels, a fine box on the zoomed spot, and one dark panel of two large captioned zooms."""
    w, h = after.size
    canvas = before.copy().convert("RGBA")
    canvas.paste(after.crop((w // 2, 0, w, h)), (w // 2, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.rectangle((w // 2 - 1, 0, w // 2, h), fill=(255, 253, 248, 220))
    r = 17
    cx, cy = w // 2, h // 2
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(20, 16, 14, 200), outline=(255, 253, 248, 230), width=2)
    for sign in (-1, 1):
        x = cx + sign * 6
        draw.line([(x, cy - 5), (x + sign * 4, cy), (x, cy + 5)], fill=(255, 253, 248, 255), width=2)
    small = 15 if w < 900 else 17
    _chip(draw, (14, 14), f"Original · {w // SCALE} × {h // SCALE} (plain 4×)", outline=NEUTRAL_LINE, size=small)
    _chip(draw, (w - 14, 14), f"Natural · 4× ({w} × {h})", anchor_right=True, outline=NATURAL_LINE, size=small)

    pad, gap, caption = 12, 10, 30
    panel_w = max(320, min(int(w * 0.46), 640))
    zoom = (panel_w - 2 * pad - gap) // 2
    x, y, s = box  # the spot to zoom into, re-centred at the size that makes every zoom exactly ZOOM x
    cx, cy, s = x + s / 2, y + s / 2, round(zoom / ZOOM)
    x, y = round(min(max(cx - s / 2, 0), w - s)), round(min(max(cy - s / 2, 0), h - s))
    draw.rounded_rectangle((x, y, x + s, y + s), radius=6, outline=(244, 241, 226, 230), width=2)
    panel_h = pad + zoom + caption
    px, py = w - panel_w - 14, h - panel_h - 14
    shadow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle((px, py + 6, px + panel_w, py + panel_h + 6), radius=16, fill=(0, 0, 0, 120))
    canvas = Image.alpha_composite(canvas, shadow.filter(ImageFilter.GaussianBlur(10)))
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.rounded_rectangle((px, py, px + panel_w, py + panel_h), radius=16, fill=(20, 16, 14, 232), outline=(244, 241, 226, 60), width=1)
    factor = zoom / s
    font = _font(13 if zoom < 220 else 15, "Medium")
    for i, (source, label) in enumerate(((before, "plain 4×"), (after, "Natural"))):
        zx = px + pad + i * (zoom + gap)
        crop = source.crop((x, y, x + s, y + s)).resize((zoom, zoom), Image.LANCZOS)
        canvas.alpha_composite(_rounded(crop, 10), (zx, py + pad))
        colour = (244, 241, 226, 255) if i == 0 else NATURAL_LINE
        draw.text((zx + 2, py + pad + zoom + 7), f"{factor:.1f}× zoom · {label}", font=font, fill=colour)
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
    for name, (path, box, caption, *edge) in SHOWCASE.items():
        if only and name not in only and not (name == DEMO[0] and "demo" in only):
            continue
        small, size = _quarter(path, *edge)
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
