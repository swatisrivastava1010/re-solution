#!/usr/bin/env python3
"""Generate the README's artwork as deterministic SVG, in the app's "Earth & Light" palette.

Every graphic comes in four versions, so GitHub shows the right one: light and dark (the reader's
theme) and wide (880 px) and narrow (400 px, for phones). The README picks between them with
<picture> and media queries. Numbers come from the app itself (upscaler.sizing, upscaler.server)
and from the measurements in docs/RESEARCH.md, so the charts can't drift from what ships.

Standard library only (plus the app's own modules for the numbers), and byte-for-byte deterministic:

    .venv/bin/python scripts/generate_readme_art.py           # rebuild docs/readme/*.svg
    .venv/bin/python scripts/generate_readme_art.py --check   # fail if a committed SVG is stale

The hero embeds small copies of the landing demo (docs/readme/hero-*.jpg, from scripts/make_showcase.py),
and its before/after divider sweeps gently, except for readers who ask for reduced motion.
"""

from __future__ import annotations

import argparse
import base64
import sys
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "readme"
DEMO = ROOT / "upscaler" / "web" / "samples"
WIDE, NARROW = 880, 400

SERIF = "Georgia, 'Noto Serif', 'Times New Roman', serif"
SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"


@dataclass(frozen=True)
class Theme:
    name: str
    canvas: tuple[str, str]
    card: str
    card_border: str
    text: str
    text2: str
    muted: str
    accent: str
    track: str


LIGHT = Theme("light", ("#FFFDF8", "#F4F1E2"), "#FFFDF8", "#E3DCC6", "#513229", "#6B5548", "#76635A", "#A86F1A", "#ECE6D2")
DARK = Theme("dark", ("#261D19", "#1C1512"), "#30251F", "#4A3C33", "#F4F1E2", "#CDBFAD", "#A9998A", "#F2C66D", "#3A2E27")

# Each mode's colour as a gradient (the app's mode tokens, brightened): (from, to).
MODES = {
    "photoreal": ("#7E57A0", "#B38BD0"),
    "natural": ("#5A6A12", "#9DB33A"),
    "faithful": ("#2F6B5E", "#4FA593"),
    "fast": ("#B8731A", "#E9B04A"),
    "illustration": ("#A3455E", "#E07A95"),
    "cloud": ("#2F5F86", "#5FA2D6"),
    "video": ("#4A5687", "#8592D6"),
}

# The app's own icons (upscaler/web/icons.svg): 24 x 24 stroke paths.
ICONS = {
    "photoreal": ["M10.5 3.5l1.7 4.8 4.8 1.7-4.8 1.7-1.7 4.8-1.7-4.8L4 10l4.8-1.7z", "M18 14.5l.8 2.2 2.2.8-2.2.8-.8 2.2-.8-2.2-2.2-.8 2.2-.8z"],
    "natural": ["M5 19c-.5-7.5 4.5-14 15-14 .5 10-5.5 15-12 15-1.1 0-2.1-.3-3-1z", "M4 20c3.5-4.5 7-7.5 11.5-10"],
    "faithful": ["M12 3l7 3v5c0 4.5-3 8.3-7 10-4-1.7-7-5.5-7-10V6z", "M8.5 12l2.5 2.5 4.5-5"],
    "fast": ["M13 2.75L4.75 13.5H12l-1 7.75 8.25-10.75H12z"],
    "illustration": ["M14.5 4.5l5 5L10 19H5v-5z", "M12.5 6.5l5 5"],
    "cloud": ["M7 18h10.5a4 4 0 0 0 .5-7.97A6 6 0 0 0 6.2 9.1 4.5 4.5 0 0 0 7 18z"],
    "video": ["M4 6h12v12H4z", "M16 10l4-2.5v9L16 14"],
    "size": ["M4 9V4h5", "M20 9V4h-5", "M4 15v5h5", "M20 15v5h-5"],
    "files": ["M7 3h7l5 5v13H7z", "M14 3v5h5", "M10 13h6", "M10 17h6"],
    "wand": ["M5 19L15 9", "M14 4l.7 1.8L16.5 6.5l-1.8.7L14 9l-.7-1.8L11.5 6.5l1.8-.7z", "M19 11l.5 1.2 1.2.5-1.2.5-.5 1.2-.5-1.2-1.2-.5 1.2-.5z"],
    "compare": ["M12 3v18", "M4 6h16v12H4z", "M8 12h2", "M14 12h2"],
    "wifi": ["M2.5 9.5a13.5 13.5 0 0 1 19 0", "M5.5 12.5a9.3 9.3 0 0 1 13 0", "M8.5 15.5a5 5 0 0 1 7 0", "M12 19h.01"],
    "lock": ["M6 11h12v9H6z", "M8.5 11V8a3.5 3.5 0 0 1 7 0v3"],
    "terminal": ["M4 5h16v14H4z", "M7.5 9.5l3 2.5-3 2.5", "M12.5 15h4"],
    "broom": ["M12 3v8", "M7 21l1.5-10h7L17 21", "M10 15v6", "M14 15v6"],
}


# --- SVG helpers ------------------------------------------------------------------------------


def _attrs(**attrs) -> str:
    return "".join(f' {k.rstrip("_").replace("_", "-")}="{v}"' for k, v in attrs.items() if v is not None)


def text(x, y, content, *, size, color, weight=400, family=SANS, anchor="start", opacity=None, spacing=None) -> str:
    return (
        f"<text{_attrs(x=_n(x), y=_n(y), font_family=family, font_size=_n(size), font_weight=weight, fill=color, text_anchor=anchor, fill_opacity=opacity, letter_spacing=spacing)}>"
        f"{escape(content)}</text>"
    )


def _n(value) -> str:
    """Numbers without trailing zeros, so output never depends on float formatting quirks."""
    if isinstance(value, str):
        return value
    rounded = round(float(value), 2)
    return str(int(rounded)) if rounded == int(rounded) else f"{rounded:.2f}".rstrip("0")


def wrap(words: str, width: int) -> list[str]:
    """Greedy word wrap at `width` characters (SVG text doesn't wrap by itself)."""
    lines: list[str] = []
    for word in words.split():
        if lines and len(lines[-1]) + 1 + len(word) <= width:
            lines[-1] += " " + word
        else:
            lines.append(word)
    return lines


def gradient(gid: str, colors: tuple[str, str], *, x1=0, y1=0, x2=1, y2=1) -> str:
    return (
        f'<linearGradient id="{gid}" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}">'
        f'<stop offset="0" stop-color="{colors[0]}"/><stop offset="1" stop-color="{colors[1]}"/></linearGradient>'
    )


def glow(gid: str, cx, cy, r, color, opacity) -> str:
    return (
        f'<radialGradient id="{gid}" cx="{_n(cx)}" cy="{_n(cy)}" r="{_n(r)}" gradientUnits="userSpaceOnUse">'
        f'<stop offset="0" stop-color="{color}" stop-opacity="{opacity}"/>'
        f'<stop offset="1" stop-color="{color}" stop-opacity="0"/></radialGradient>'
    )


def icon(name: str, x, y, size, color="#FFFFFF", stroke=2.0) -> str:
    scale = size / 24
    paths = "".join(f'<path d="{d}"/>' for d in ICONS[name])
    return (
        f'<g transform="translate({_n(x)} {_n(y)}) scale({_n(scale)})" fill="none" stroke="{color}" '
        f'stroke-width="{_n(stroke / scale * scale)}" stroke-linecap="round" stroke-linejoin="round">{paths}</g>'
    )


def badge(gid: str, x, y, size, name: str) -> str:
    """A rounded square in a mode's gradient with its white icon."""
    pad = size * 0.22
    return (
        f'<rect x="{_n(x)}" y="{_n(y)}" width="{_n(size)}" height="{_n(size)}" rx="{_n(size * 0.28)}" fill="url(#{gid})"/>'
        + icon(name, x + pad, y + pad, size - 2 * pad, stroke=2.2)
    )


def svg(width: int, height: int, title: str, desc: str, theme: Theme, body: list[str], defs: list[str], glows) -> str:
    glow_defs = [glow(f"g{i}", cx, cy, r, color, op) for i, (cx, cy, r, color, op) in enumerate(glows)]
    glow_rects = "".join(
        f'<rect width="{width}" height="{height}" rx="22" fill="url(#g{i})"/>' for i in range(len(glows))
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'role="img" aria-labelledby="title desc">\n'
        f'<title id="title">{escape(title)}</title>\n<desc id="desc">{escape(desc)}</desc>\n'
        f"<defs>{gradient('canvas', theme.canvas, x1=0, y1=0, x2=0.4, y2=1)}{''.join(glow_defs)}{''.join(defs)}</defs>\n"
        f'<rect width="{width}" height="{height}" rx="22" fill="url(#canvas)"/>{glow_rects}'
        f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="21.5" fill="none" stroke="{theme.card_border}"/>\n'
        + "\n".join(body)
        + "\n</svg>\n"
    )


def card(x, y, w, h, theme: Theme, *, radius=16) -> str:
    return (
        f'<rect x="{_n(x)}" y="{_n(y)}" width="{_n(w)}" height="{_n(h)}" rx="{radius}" fill="{theme.card}" '
        f'fill-opacity="0.86" stroke="{theme.card_border}"/>'
    )


def mode_defs() -> list[str]:
    return [gradient(f"m-{name}", colors) for name, colors in MODES.items()]


def _image_data(path: Path) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


# --- The graphics -----------------------------------------------------------------------------


def hero(theme: Theme, wide: bool) -> str:
    title = "Re:Solution: more resolution, problem solved"
    desc = (
        "The Re:Solution wordmark over a free AI upscaler that makes pictures up to 16K and videos 4K on your own "
        "Mac or PC, with a before-and-after demo of a 256-pixel piece enlarged 4 times by Natural, and the "
        "chips Up to 16K, Video to 4K, Runs offline and No sign-up."
    )
    w = WIDE if wide else NARROW
    h = 380 if wide else 600
    before, after = _image_data(OUT / "hero-before.jpg"), _image_data(OUT / "hero-after.jpg")
    defs = mode_defs() + [
        gradient("brand", ("#A86F1A", "#7E57A0"), x1=0, y1=0, x2=1, y2=0),
        '<style>@keyframes sweep{0%,100%{transform:translateX(-26%)}50%{transform:translateX(26%)}}'
        ".sweep{animation:sweep 7s ease-in-out infinite;transform-box:view-box}"
        "@media (prefers-reduced-motion:reduce){.sweep{animation:none}}</style>",
    ]
    if wide:
        fx, fy, fw, fh = 470, 44, 370, 243
    else:
        fx, fy, fw, fh = 28, 330, 344, 226
    defs.append(f'<clipPath id="frame"><rect x="{fx}" y="{fy}" width="{fw}" height="{fh}" rx="16"/></clipPath>')
    defs.append(f'<clipPath id="left"><rect class="sweep" x="{fx}" y="{fy}" width="{fw / 2}" height="{fh}"/></clipPath>')
    tx = 44 if wide else 28
    body = [
        text(tx, 92 if wide else 84, "Re:Solution", size=54 if wide else 46, color=theme.text, weight=600, family=SERIF),
        f'<rect x="{tx}" y="{108 if wide else 100}" width="96" height="5" rx="2.5" fill="url(#brand)"/>',
        text(tx, 152 if wide else 146, "More resolution. Problem solved.", size=24 if wide else 21, color=theme.text, weight=600),
    ]
    lines = (
        ["A free AI upscaler for pictures up to 16K and", "videos to 4K, on your own Mac or PC.", "No sign-up, no watermark, no uploads."]
        if wide
        else ["A free AI upscaler for pictures up to 16K", "and videos to 4K, on your own Mac or PC.", "No sign-up, no watermark, no uploads."]
    )
    for i, line in enumerate(lines):
        body.append(text(tx, (186 if wide else 178) + i * 22, line, size=15.5 if wide else 14.5, color=theme.text2))
    chips = [("Up to 16K", "photoreal"), ("Video to 4K", "video"), ("Runs offline", "faithful"), ("No sign-up", "natural")]
    chip_y = 262 if wide else 240
    for i, (label, mode) in enumerate(chips):
        row, col = divmod(i, 2)
        width = 132
        cx, cy = tx + col * (width + 10), chip_y + row * 36
        body.append(
            f'<rect x="{cx}" y="{cy}" width="{width}" height="28" rx="14" fill="{theme.card}" stroke="{theme.card_border}"/>'
            f'<circle cx="{cx + 15}" cy="{cy + 14}" r="5" fill="url(#m-{mode})"/>'
            + text(cx + 28, cy + 19, label, size=13, color=theme.text, weight=600)
        )
    body += [
        f'<rect x="{fx - 6}" y="{fy - 6}" width="{fw + 12}" height="{fh + 12}" rx="20" fill="{theme.card}" stroke="{theme.card_border}"/>',
        f'<g clip-path="url(#frame)"><image x="{fx}" y="{fy}" width="{fw}" height="{fh}" preserveAspectRatio="xMidYMid slice" href="{after}"/>'
        f'<g clip-path="url(#left)"><image x="{fx}" y="{fy}" width="{fw}" height="{fh}" preserveAspectRatio="xMidYMid slice" href="{before}"/></g>'
        f'<g class="sweep"><rect x="{fx + fw / 2 - 1.5}" y="{fy}" width="3" height="{fh}" fill="#FFFDF8"/>'
        f'<circle cx="{fx + fw / 2}" cy="{fy + fh / 2}" r="15" fill="#FFFDF8"/>'
        f'<path d="M{fx + fw / 2 - 4} {fy + fh / 2 - 5}l-5 5 5 5M{fx + fw / 2 + 4} {fy + fh / 2 - 5}l5 5-5 5" fill="none" stroke="#513229" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></g></g>',
        f'<rect x="{fx + 10}" y="{fy + 10}" width="64" height="22" rx="11" fill="#1C1512" fill-opacity="0.75"/>'
        + text(fx + 42, fy + 25, "Before", size=12, color="#F4F1E2", weight=600, anchor="middle"),
        f'<rect x="{fx + fw - 94}" y="{fy + 10}" width="84" height="22" rx="11" fill="#1C1512" fill-opacity="0.75"/>'
        + text(fx + fw - 52, fy + 25, "Natural 4×", size=12, color="#F4F1E2", weight=600, anchor="middle"),
        text(fx + fw / 2, fy + fh + 30, "A 256-pixel piece, enlarged 4× on a Mac", size=12.5, color=theme.muted, anchor="middle"),
    ]
    glows = [(w * 0.1, 30, 420, MODES["fast"][1], 0.22), (w * 0.95, 60, 380, MODES["photoreal"][1], 0.2),
             (w * 0.55, h, 360, MODES["natural"][1], 0.16)]  # fmt: skip
    return svg(w, h, title, desc, theme, body, defs, glows)


MODE_CARDS = [
    ("photoreal", "Photo-real", "AI images and photos that look like", "genuine high-resolution photos.", "SeedVR2 · default"),
    ("natural", "Natural", "Crisp, natural texture with a", "Creativity dial. New in 1.2.", "Kandinsky ImageSR 2.0"),
    ("faithful", "Faithful", "Keeps faces, logos and text", "exactly as they are.", "DAT2"),
    ("fast", "Fast", "Results in seconds, for", "trying things out.", "ClearReality"),
    ("illustration", "Illustration", "Drawings, cartoons and anime", "with clean lines.", "Real-ESRGAN anime"),
    ("cloud", "Cloud", "Optional paid services with", "your own key.", "fal.ai · Replicate · Magnific"),
]


def modes(theme: Theme, wide: bool) -> str:
    title = "Six quality modes, each with its own colour"
    desc = "Photo-real, Natural, Faithful, Fast, Illustration and Cloud, each shown with its colour, icon, what it's for and the model behind it."
    cols = 3 if wide else 1
    w = WIDE if wide else NARROW
    cw = (w - 48 - (cols - 1) * 14) / cols
    ch = 128 if wide else 104
    rows = (len(MODE_CARDS) + cols - 1) // cols
    h = 70 + rows * ch + (rows - 1) * 14 + 26
    body = [text(24, 46, "Pick how it looks", size=22, color=theme.text, weight=600, family=SERIF),
            text(w - 24, 46, "colour-coded everywhere in the app", size=13, color=theme.muted, anchor="end") if wide else ""]  # fmt: skip
    for i, (mode, name, line1, line2, model) in enumerate(MODE_CARDS):
        r, c = divmod(i, cols)
        x, y = 24 + c * (cw + 14), 70 + r * (ch + 14)
        body.append(card(x, y, cw, ch, theme))
        body.append(f'<rect x="{_n(x)}" y="{_n(y)}" width="{_n(cw)}" height="4" rx="2" fill="url(#m-{mode})"/>')
        if wide:
            body.append(badge(f"m-{mode}", x + 16, y + 20, 38, mode))
            body.append(text(x + 66, y + 45, name, size=17, color=theme.text, weight=700))
            body.append(text(x + 16, y + 80, line1, size=13, color=theme.text2))
            body.append(text(x + 16, y + 98, line2, size=13, color=theme.text2))
            body.append(text(x + 16, y + ch - 12, model, size=11.5, color=theme.muted, family=MONO))
        else:
            body.append(badge(f"m-{mode}", x + 14, y + 22, 40, mode))
            body.append(text(x + 66, y + 38, name, size=16, color=theme.text, weight=700))
            for j, line in enumerate(wrap(f"{line1} {line2}", 40)[:2]):
                body.append(text(x + 66, y + 56 + j * 16, line, size=12, color=theme.text2))
            body.append(text(x + 66, y + 92, model, size=11, color=theme.muted, family=MONO))
    glows = [(w * 0.15, 0, 300, MODES["photoreal"][1], 0.12), (w * 0.9, h, 320, MODES["natural"][1], 0.12)]
    return svg(w, h, title, desc, theme, body, mode_defs(), glows)


FEATURES = [
    ("size", "photoreal", "Up to 16K", "4K to 16K, TV sizes, 2× to 4×,", "or same size, cleaned up"),
    ("files", "faithful", "Every kind of picture", "HEIC, RAW, PSD, TIFF, SVG,", "EXR and 20 more"),
    ("wand", "natural", "Auto-suggest", "Looks for faces, text, drawings", "and AI mesh, then picks"),
    ("compare", "illustration", "Before and after", "Slider, side by side, deep", "zoom to 200%"),
    ("video", "video", "Video to 4K", "Sound kept, resumes after", "a restart"),
    ("wifi", "cloud", "Share on Wi-Fi", "Phones use it by QR code,", "with a guest password"),
    ("lock", "faithful", "Private by design", "Nothing leaves your computer", "unless you pick cloud"),
    ("terminal", "fast", "Command line", "Scripts with --json and", "every option"),
]


def features(theme: Theme, wide: bool) -> str:
    title = "Made for real work"
    desc = "Eight features: up to 16K, every kind of picture, auto-suggest, before and after, video to 4K, share on Wi-Fi, private by design, and a command line."
    cols = 4 if wide else 2
    w = WIDE if wide else NARROW
    gap = 12
    cw = (w - 48 - (cols - 1) * gap) / cols
    ch = 132 if wide else 150
    rows = (len(FEATURES) + cols - 1) // cols
    h = 70 + rows * ch + (rows - 1) * gap + 24
    body = [text(24, 46, "Made for real work", size=22, color=theme.text, weight=600, family=SERIF)]
    for i, (ico, mode, name, l1, l2) in enumerate(FEATURES):
        r, c = divmod(i, cols)
        x, y = 24 + c * (cw + gap), 70 + r * (ch + gap)
        body.append(card(x, y, cw, ch, theme, radius=14))
        body.append(badge(f"m-{mode}", x + 14, y + 16, 34, ico))
        size = 14.5 if wide else 13.5
        body.append(text(x + 14, y + 74, name, size=size, color=theme.text, weight=700))
        small = 12 if wide else 11
        lines = [l1, l2] if wide else wrap(f"{l1} {l2}", 24)[:4]
        for j, line in enumerate(lines):
            body.append(text(x + 14, y + 96 + j * 16, line, size=small, color=theme.text2))
    glows = [(w * 0.85, 0, 320, MODES["fast"][1], 0.14), (0, h, 320, MODES["cloud"][1], 0.12)]
    return svg(w, h, title, desc, theme, body, mode_defs(), glows)


NUMBERS = [
    ("16K", "biggest picture", "16,384 px, for big prints", "photoreal"),
    ("6", "quality modes", "plus 3 for video", "natural"),
    ("30+", "file types", "HEIC, RAW, PSD, SVG…", "faithful"),
    ("0", "uploads", "unless you choose cloud", "fast"),
]


def numbers(theme: Theme, wide: bool) -> str:
    title = "Re:Solution by the numbers"
    desc = "16K biggest picture, 6 quality modes plus 3 for video, more than 30 file types, and no uploads unless you choose a cloud service."
    w = WIDE if wide else NARROW
    cols = 4 if wide else 2
    rows = len(NUMBERS) // cols
    cell_h = 110
    h = 40 + rows * cell_h + 20
    defs = mode_defs() + [gradient(f"n-{m}", MODES[m], x1=0, y1=0, x2=1, y2=0) for m in MODES]
    body = [text(24, 30, "BY THE NUMBERS", size=11.5, color=theme.muted, weight=700, spacing="1.5")]
    cw = (w - 48) / cols
    for i, (big, label, sub, mode) in enumerate(NUMBERS):
        r, c = divmod(i, cols)
        x, y = 24 + c * cw, 40 + r * cell_h
        body.append(text(x, y + 56, big, size=48 if wide else 42, color=f"url(#n-{mode})", weight=700, family=SERIF))
        body.append(text(x, y + 80, label, size=14, color=theme.text, weight=700))
        body.append(text(x, y + 98, sub, size=12, color=theme.muted))
    glows = [(w * 0.5, 0, 380, MODES["photoreal"][1], 0.1)]
    return svg(w, h, title, desc, theme, body, defs, glows)


def _speed_rows():
    """2K to 8K on an M4, from the app's own estimates (upscaler.sizing), as (mode, label, low, high) seconds."""
    sys.path.insert(0, str(ROOT))
    from upscaler import sizing
    from upscaler.hardware import Hardware

    m4 = Hardware("mps", "Apple M4", 16, "mac", True)
    pictures = ((941, 1672), (2048, 1539))  # the README's range of test pictures
    rows = []
    for mode, level, label in (
        ("fast", "balanced", "Fast"),
        ("illustration", "balanced", "Illustration"),
        ("faithful", "balanced", "Faithful"),
        ("photoreal", "balanced", "Photo-real · Balanced"),
        ("natural", "balanced", "Natural · Balanced"),
        ("photoreal", "rich", "Photo-real · Rich"),
        ("natural", "rich", "Natural · Rich"),
    ):
        times = [sizing.estimate(w_, h_, "8k", mode, "jpeg", m4, level=level)["seconds"] for w_, h_ in pictures]
        rows.append((mode, label, min(times), max(times)))
    return rows


def _duration(seconds: float) -> str:
    if seconds < 60:
        return f"{max(1, round(seconds))} s"
    return f"{round(seconds / 60)} min"


def _span(lo: float, hi: float) -> str:
    """'2–3 s', '6–8 min', '45 s–2 min': one unit when both ends share it."""
    a, b = _duration(lo), _duration(hi)
    if a == b:
        return a
    unit_a, unit_b = a.split()[1], b.split()[1]
    return f"{a.split()[0]}–{b}" if unit_a == unit_b else f"{a}–{b}"


def speed(theme: Theme, wide: bool) -> str:
    title = "How long a 1–2K picture takes to reach 8K on an M4"
    rows = _speed_rows()
    desc = "Bars for each mode, from the app's own estimates for an Apple M4 with 16 GB: " + "; ".join(
        f"{label} {_span(lo, hi)}" for _, label, lo, hi in rows
    ) + "."
    w = WIDE if wide else NARROW
    label_w = 190 if wide else 150
    row_h = 38
    sub_lines = ["A 1–2K picture to 8K on an Apple M4 (16 GB). Faster on newer Macs and NVIDIA cards."] if wide else wrap(
        "A 1–2K picture to 8K on an Apple M4 (16 GB). Faster on newer Macs and NVIDIA cards.", 58
    )
    top_y = 76 + 16 * len(sub_lines)
    h = top_y + len(rows) * row_h + 40
    track_x, track_w = 24 + label_w, w - 48 - label_w - (86 if wide else 66)
    top = max(hi for *_, hi in rows)
    import math

    def scale(seconds):  # a square-root scale, so seconds and half an hour both read
        return track_w * math.sqrt(seconds / top)

    defs = [gradient(f"b-{m}", MODES[m], x1=0, y1=0, x2=1, y2=0) for m in MODES]
    body = [
        text(24, 40, "How long it takes", size=22, color=theme.text, weight=600, family=SERIF),
    ] + [text(24, 62 + j * 16, line, size=12.5 if wide else 11, color=theme.muted) for j, line in enumerate(sub_lines)]
    for i, (mode, label, lo, hi) in enumerate(rows):
        y = top_y + i * row_h
        body.append(text(24, y + 17, label, size=13.5 if wide else 12, color=theme.text, weight=600))
        body.append(f'<rect x="{track_x}" y="{y + 5}" width="{_n(track_w)}" height="16" rx="8" fill="{theme.track}"/>')
        x0, x1 = track_x + scale(lo), track_x + max(scale(hi), scale(lo) + 8)
        body.append(f'<rect x="{_n(track_x)}" y="{y + 5}" width="{_n(x1 - track_x)}" height="16" rx="8" fill="url(#b-{mode})" fill-opacity="0.35"/>')
        body.append(f'<rect x="{_n(track_x)}" y="{y + 5}" width="{_n(max(x0 - track_x, 16))}" height="16" rx="8" fill="url(#b-{mode})"/>')
        span = _span(lo, hi)
        body.append(text(w - 24, y + 17, span, size=12.5 if wide else 11.5, color=theme.text2, weight=600, anchor="end"))
    foot = "Bars use a square-root scale. Solid: the smaller picture; faded: the larger one."
    for j, line in enumerate([foot] if wide else wrap(foot, 62)):
        body.append(text(24, h - 18 - (0 if wide else 14) + j * 14, line, size=11 if wide else 10, color=theme.muted))
    glows = [(w, 0, 360, MODES["natural"][1], 0.12)]
    return svg(w, h, title, desc, theme, body, defs, glows)


def natural_engine(theme: Theme, wide: bool) -> str:
    title = "Natural on Apple Silicon: the same quality in a fraction of the memory"
    desc = (
        "Working memory for one 1,024-pixel tile: encode 5.4 GB before and 1.9 GB after, decode 9.6 GB before and "
        "1.8 GB after, and the whole engine's peak 17.7 GB before and 10 GB after, at 8.8 seconds a tile on an M4 "
        "Pro. The MLX and PyTorch engines score within 0.05 dB of each other on all five samples."
    )
    w = WIDE if wide else NARROW
    rows = [("Encode a tile", 5.4, 1.9), ("Decode a tile", 9.6, 1.8), ("Whole engine, peak", 17.7, 10.0)]
    h = 300 if wide else 470
    defs = mode_defs() + [gradient("nat", MODES["natural"], x1=0, y1=0, x2=1, y2=0)]
    if wide:
        body = [
            text(24, 40, "Natural, rebuilt for every Apple Silicon Mac", size=21, color=theme.text, weight=600, family=SERIF),
            text(24, 62, "Strip-by-strip autoencoder with exact whole-picture statistics (Upcello's idea).", size=12.5, color=theme.muted),
        ]
    else:
        body = [
            text(24, 38, "Natural, rebuilt for", size=19, color=theme.text, weight=600, family=SERIF),
            text(24, 62, "every Apple Silicon Mac", size=19, color=theme.text, weight=600, family=SERIF),
        ] + [text(24, 84 + j * 15, line, size=11, color=theme.muted) for j, line in enumerate(wrap(
            "Strip-by-strip autoencoder with exact whole-picture statistics (Upcello's idea).", 56))]
    chart_w = (540 if wide else w - 48)
    label_w = 150 if wide else 0
    bar_w = chart_w - label_w - 60
    first = 92 if wide else 132
    step = 52 if wide else 64
    for i, (label, before, after) in enumerate(rows):
        y = first + i * step
        if wide:
            body.append(text(24, y + 14, label, size=13, color=theme.text, weight=600))
        else:
            body.append(text(24, y - 6, label, size=12.5, color=theme.text, weight=600))
        x = 24 + label_w
        body.append(f'<rect x="{x}" y="{y}" width="{_n(bar_w * before / 17.7)}" height="14" rx="7" fill="{theme.track}"/>')
        body.append(text(x + bar_w * before / 17.7 + 6, y + 12, f"{before:g} GB", size=11.5, color=theme.muted))
        body.append(f'<rect x="{x}" y="{y + 18}" width="{_n(bar_w * after / 17.7)}" height="14" rx="7" fill="url(#nat)"/>')
        body.append(text(x + bar_w * after / 17.7 + 6, y + 30, f"{after:g} GB", size=11.5, color=theme.text, weight=700))
    legend_y = first + len(rows) * step + (4 if wide else -8)
    body.append(f'<rect x="24" y="{legend_y}" width="12" height="12" rx="6" fill="{theme.track}"/>')
    body.append(text(42, legend_y + 10, "mflux autoencoder as it comes", size=11.5, color=theme.muted))
    body.append(f'<rect x="{230 if wide else 24}" y="{legend_y + (0 if wide else 20)}" width="12" height="12" rx="6" fill="url(#nat)"/>')
    body.append(text((248 if wide else 42), legend_y + (10 if wide else 30), "in strips, as shipped", size=11.5, color=theme.text, weight=600))
    stats = [("8.8 s", "per 1,024 px tile", "M4 Pro, full precision"), ("0.05 dB", "between engines", "MLX vs PyTorch, 5 samples"), ("16 GB", "Macs supported", "8-bit weights below 24 GB")]
    if wide:
        sx = 600
        for i, (big, label, sub) in enumerate(stats):
            y = 96 + i * 66
            body.append(text(sx, y + 22, big, size=28, color="url(#nat)", weight=700, family=SERIF))
            body.append(text(sx, y + 42, label, size=12.5, color=theme.text, weight=700))
            body.append(text(sx, y + 57, sub, size=11, color=theme.muted))
    else:
        for i, (big, label, sub) in enumerate(stats):
            x = 24 + i * 120
            y = legend_y + 64
            body.append(text(x, y, big, size=22, color="url(#nat)", weight=700, family=SERIF))
            body.append(text(x, y + 18, label, size=11, color=theme.text, weight=700))
            body.append(text(x, y + 33, sub.split(",")[0], size=10, color=theme.muted))
    glows = [(w * 0.8, h, 360, MODES["natural"][1], 0.18)]
    return svg(w, h, title, desc, theme, body, defs, glows)


STEPS = [
    ("files", "photoreal", "Your picture", "JPEG, HEIC, RAW…"),
    ("wand", "natural", "Auto-suggest", "faces, text, mesh"),
    ("photoreal", "photoreal", "AI engine", "MLX or PyTorch"),
    ("compare", "faithful", "Seam-free tiles", "Hann blend"),
    ("lock", "fast", "Colour lock", "tone, grain, DPI"),
    ("size", "illustration", "Saved", "+ deep-zoom viewer"),
]


def pipeline(theme: Theme, wide: bool) -> str:
    title = "How Re:Solution works"
    desc = "Your picture goes through auto-suggest, an AI engine (MLX on Apple Silicon, PyTorch on NVIDIA), seam-free tiles, a colour lock with grain and DPI, and is saved with a deep-zoom viewer."
    w = WIDE if wide else NARROW
    body = [text(24, 40, "How it works", size=22, color=theme.text, weight=600, family=SERIF)]
    if wide:
        h = 200
        step_w = (w - 48 - 5 * 14) / 6
        for i, (ico, mode, name, sub) in enumerate(STEPS):
            x = 24 + i * (step_w + 14)
            body.append(card(x, 64, step_w, 108, theme, radius=14))
            body.append(badge(f"m-{mode}", x + step_w / 2 - 18, 78, 36, ico))
            body.append(text(x + step_w / 2, 136, name, size=13, color=theme.text, weight=700, anchor="middle"))
            body.append(text(x + step_w / 2, 154, sub, size=11, color=theme.muted, anchor="middle"))
            if i < len(STEPS) - 1:
                ax = x + step_w + 2
                body.append(f'<path d="M{_n(ax)} 118h10m-4-4 4 4-4 4" fill="none" stroke="{theme.accent}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>')
    else:
        h = 70 + len(STEPS) * 58 + 10
        for i, (ico, mode, name, sub) in enumerate(STEPS):
            y = 62 + i * 58
            body.append(card(24, y, w - 48, 48, theme, radius=12))
            body.append(badge(f"m-{mode}", 34, y + 8, 32, ico))
            body.append(text(78, y + 22, name, size=13.5, color=theme.text, weight=700))
            body.append(text(78, y + 38, sub, size=11, color=theme.muted))
    glows = [(0, 0, 320, MODES["fast"][1], 0.12)]
    return svg(w, h, title, desc, theme, body, mode_defs(), glows)


def button(theme: Theme, label: str, sub: str, mode: str, ico: str) -> str:
    title = f"{label}: {sub}"
    w, h = 260, 64
    defs = [gradient("btn", MODES[mode], x1=0, y1=0, x2=1, y2=1)]
    body = [
        f'<rect x="4" y="4" width="{w - 8}" height="{h - 8}" rx="28" fill="url(#btn)"/>',
        icon(ico, 24, 20, 24, stroke=2.2),
        text(60, 31, label, size=16, color="#FFFFFF", weight=700),
        text(60, 48, sub, size=11.5, color="#FFFFFF", opacity="0.85"),
    ]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="{escape(title)}">'
        f"<title>{escape(title)}</title><defs>{''.join(defs)}</defs>" + "".join(body) + "</svg>\n"
    )


GRAPHICS = {"hero": hero, "modes": modes, "features": features, "numbers": numbers, "speed": speed,
            "natural": natural_engine, "pipeline": pipeline}  # fmt: skip
BUTTONS = {
    "install-mac": ("Install on a Mac", "Apple Silicon · one line in Terminal", "photoreal", "terminal"),
    "install-windows": ("Install on Windows", "Windows 10 or 11 · one line", "cloud", "terminal"),
}


def render() -> dict[str, str]:
    files: dict[str, str] = {}
    for name, make in GRAPHICS.items():
        for theme in (LIGHT, DARK):
            for wide in (True, False):
                suffix = ("" if theme is LIGHT else "-dark") + ("" if wide else "-narrow")
                files[f"{name}{suffix}.svg"] = make(theme, wide)
    for name, args in BUTTONS.items():
        files[f"{name}.svg"] = button(LIGHT, *args)
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="fail if a committed SVG differs from what this makes")
    args = parser.parse_args()
    files = render()
    if args.check:
        stale = [name for name, content in files.items() if not (OUT / name).is_file() or (OUT / name).read_text(encoding="utf-8") != content]
        if stale:
            print("Out of date (run scripts/generate_readme_art.py):", ", ".join(sorted(stale)))
            return 1
        print(f"All {len(files)} README graphics are up to date.")
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (OUT / name).write_text(content, encoding="utf-8")
    print(f"Wrote {len(files)} graphics to {OUT.relative_to(ROOT)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
