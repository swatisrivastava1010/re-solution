"""Take the README's screenshots of the app, in a real headless Google Chrome against a real Re:Solution.

The app runs on its own port with its own data and Pictures folders (in a temporary folder), so nothing
of yours is touched; the downloaded models are used from the shared Hugging Face cache. Pictures are the
bundled samples under made-up names. It really upscales them (with Fast, at 4K), so the batch and the
viewer show real results.

    .venv/bin/python scripts/take_screenshots.py              # every scene
    .venv/bin/python scripts/take_screenshots.py hero quality # just these

Scenes: hero, quality, workspace, batch, viewer (also viewer-zoom), wizard, preview-styles. The phone, Wi-Fi
share and video comparison screenshots need a second device, a network listener or a video job, so they
stay as they are. After retaking one, check its alt text in README.md and its fingerprint in
tests/test_docs.py (the tests say so).
"""

from __future__ import annotations

import base64
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_e2e_compare import Chrome, find_chrome  # noqa: E402

SHOTS = ROOT / "docs" / "images"
SAMPLES = ROOT / "upscaler" / "web" / "samples"
NAMES = {  # made-up names, so a batch looks like a real one
    "interior": ["lounge", "living-room", "reading-corner", "sofa-wall", "dining", "studio-flat"],
    "product": ["teapot", "silver-jug", "kettle", "sugar-bowl"],
    "food": ["breakfast", "market-table", "harvest", "fruit-bowl", "pantry"],
    "old-photo": ["grandad-1920", "workshop", "steam-pump", "engine-room"],
    "illustration": ["great-wave", "poster-wave", "print-study"],
}


def _free_port() -> int:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class App:
    """An isolated Re:Solution server for the shots."""

    def __init__(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="resolution-shots-"))
        (self.tmp / "home" / "Pictures").mkdir(parents=True)
        models = self.tmp / "data" / "models"
        models.mkdir(parents=True)
        real_models = Path.home() / "Library" / "Application Support" / "Upscaler" / "models"
        for model in real_models.glob("*"):
            (models / model.name).symlink_to(model)
        self.port = _free_port()
        env = {
            **os.environ,
            "HOME": str(self.tmp / "home"),
            "UPSCALER_DATA_DIR": str(self.tmp / "data"),
            "HF_HOME": os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")),
        }
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "upscaler", "serve", "--no-browser", "--port", str(self.port)],
            cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )  # fmt: skip
        deadline = time.monotonic() + 60
        while True:
            try:
                urllib.request.urlopen(f"{self.url}/api/status", timeout=2).read()
                break
            except OSError:
                if time.monotonic() > deadline or self.proc.poll() is not None:
                    raise RuntimeError("The app didn't start") from None
                time.sleep(0.2)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def pictures(self, count: int) -> list[str]:
        """Up to `count` copies of the samples under made-up names, taking the samples in turn."""
        folder = self.tmp / "in"
        folder.mkdir(exist_ok=True)
        queues = {sample: list(names) for sample, names in NAMES.items()}
        out: list[str] = []
        while len(out) < count and any(queues.values()):
            for sample, names in queues.items():
                if names and len(out) < count:
                    target = folder / f"{names.pop(0)}.jpg"
                    shutil.copy(SAMPLES / f"{sample}.jpg", target)
                    out.append(str(target))
        return out

    def close(self) -> None:
        self.proc.terminate()
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        shutil.rmtree(self.tmp, ignore_errors=True)


def shoot(chrome: Chrome, name: str, clip_selector: str | None = None) -> None:
    chrome.pump(0.8)  # let transitions settle
    params = {"format": "png"}
    if clip_selector:
        box = chrome.js(
            f"(() => {{ const r = document.querySelector({clip_selector!r}).getBoundingClientRect();"
            " return {x: r.x, y: r.y, width: r.width, height: r.height}; })()"
        )
        params["clip"] = {**box, "scale": 1}
    data = chrome.send("Page.captureScreenshot", **params)["data"]
    (SHOTS / f"{name}.png").write_bytes(base64.b64decode(data))
    print(f"docs/images/{name}.png")


def fresh(chrome: Chrome, app: App, theme: str = "light") -> None:
    chrome.send("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": theme}])
    chrome.goto(app.url + "/")
    chrome.js("localStorage.clear(); sessionStorage.clear(); true")
    chrome.goto(app.url + "/")
    chrome.wait("[...document.images].filter((i) => i.loading !== 'lazy').every((i) => i.complete)", what="pictures to load")


def freeze_demo(chrome: Chrome) -> None:
    chrome.js(
        "(() => { const f = document.querySelector('#demo-frame'); if (!f) return true;"
        " for (let i = 0; i < 2; i++) f.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowLeft', bubbles: true}));"
        " return true; })()"
    )


def add_files(chrome: Chrome, paths: list[str]) -> None:
    root = chrome.send("DOM.getDocument", depth=0)["root"]["nodeId"]
    node = chrome.send("DOM.querySelector", nodeId=root, selector="#photo-input")["nodeId"]
    chrome.send("DOM.setFileInputFiles", files=paths, nodeId=node)
    chrome.wait(
        f"document.querySelectorAll('#photo-tray li.item[data-id]').length >= {len(paths)}"
        " && document.getElementById('tray-checking').hidden",
        timeout=180,
        what="the pictures to be checked",
    )


def pick(chrome: Chrome, name: str, value: str) -> None:
    chrome.js(f"(() => {{ document.querySelector('input[name=\"{name}\"][value=\"{value}\"]').click(); return true; }})()")


def scroll_to(chrome: Chrome, selector: str, offset: int = 80) -> None:
    chrome.js(
        f"(() => {{ const el = document.querySelector({selector!r});"
        f" window.scrollTo(0, el.getBoundingClientRect().top + window.scrollY - {offset}); return true; }})()"
    )


def scene_hero(chrome: Chrome, app: App) -> None:
    fresh(chrome, app)
    freeze_demo(chrome)
    shoot(chrome, "hero")


def scene_quality(chrome: Chrome, app: App) -> None:
    fresh(chrome, app)
    add_files(chrome, [str(SAMPLES / "interior.jpg")])
    pick(chrome, "photo-mode", "natural")
    scroll_to(chrome, "#photo-step-mode")
    shoot(chrome, "quality")


def scene_workspace_batch_viewer(chrome: Chrome, app: App, wanted: set[str]) -> None:
    fresh(chrome, app)
    add_files(chrome, app.pictures(22))
    pick(chrome, "photo-size", "4k")
    pick(chrome, "photo-mode", "fast")
    if "workspace" in wanted:
        scroll_to(chrome, "#photo-tray", 90)
        shoot(chrome, "workspace")
    if not wanted & {"batch", "viewer"}:
        return
    chrome.js("document.getElementById('photo-start').click(); true")
    chrome.wait(
        "(() => { const m = (document.getElementById('results').innerText.match(/(\\d+) of 22/) || []);"
        " return Number(m[1]) >= 7; })()",
        timeout=300,
        every=0.2,
        what="part of the batch to finish",
    )
    if "batch" in wanted:
        scroll_to(chrome, "#results", 70)
        shoot(chrome, "batch")
    chrome.wait("document.getElementById('results').innerText.includes('Done')", timeout=600, every=0.5, what="the batch")
    if "viewer" in wanted:
        chrome.js(
            "(() => { const tile = [...document.querySelectorAll('#results .result-tile')]"
            ".find((b) => b.textContent.includes('lounge-')) || document.querySelector('#results .result-tile');"
            " tile.click(); return true; })()"
        )
        chrome.wait("document.querySelector('dialog[open]')", what="the viewer")
        chrome.pump(2.5)
        shoot(chrome, "viewer")
        chrome.js(
            "(() => { [...document.querySelectorAll('dialog[open] button')].find((b) => b.textContent.trim() === '100%')"
            ".click(); return true; })()"
        )
        chrome.pump(3)
        shoot(chrome, "viewer-zoom")


def scene_wizard(chrome: Chrome, app: App) -> None:
    fresh(chrome, app)
    add_files(chrome, [str(SAMPLES / "product.jpg")])
    chrome.js("document.getElementById('unlock-button').click(); true")
    chrome.wait("document.querySelector('dialog[open]')", what="the cloud guide")
    shoot(chrome, "wizard", "dialog[open]")


def scene_preview_styles(chrome: Chrome, app: App) -> None:
    fresh(chrome, app)
    add_files(chrome, [str(SAMPLES / "food.jpg")])
    chrome.js("document.querySelector('#photo-tray button[aria-label*=\"Show details\"]').click(); true")
    chrome.wait("document.querySelector('#photo-drawer[open]')", what="the picture's details")
    chrome.js(
        "(() => { const b = [...document.querySelectorAll('#photo-drawer button')].find((x) => /Preview styles/.test(x.textContent));"
        " b.click(); return true; })()"
    )
    chrome.wait("document.querySelector('#styles-dialog[open] .btn-primary')", what="the styles dialog")
    chrome.js("document.querySelector('#styles-dialog[open] .btn-primary').click(); true")
    chrome.wait(
        "[...document.querySelectorAll('#styles-dialog button')].some((b) => b.textContent.trim() === 'Done')",
        timeout=600,
        every=0.5,
        what="the styles to be previewed",
    )
    chrome.js("document.querySelectorAll('#styles-dialog img').forEach((i) => { i.loading = 'eager'; }); true")
    chrome.wait("[...document.querySelectorAll('#styles-dialog img')].every((i) => i.complete)", what="the crops")
    shoot(chrome, "preview-styles", "dialog[open]")


def main() -> None:
    binary = find_chrome()
    if not binary:
        sys.exit("Google Chrome is needed for the screenshots.")
    scenes = {"hero", "quality", "workspace", "batch", "viewer", "wizard", "preview-styles"}
    wanted = set(sys.argv[1:]) or scenes
    app = App()
    chrome = Chrome(binary, 1440, 900)
    try:
        if "hero" in wanted:
            scene_hero(chrome, app)
        if "quality" in wanted:
            scene_quality(chrome, app)
        if wanted & {"workspace", "batch", "viewer"}:
            scene_workspace_batch_viewer(chrome, app, wanted)
        if "wizard" in wanted:
            scene_wizard(chrome, app)
        if "preview-styles" in wanted:
            scene_preview_styles(chrome, app)
    finally:
        chrome.close()
        app.close()


if __name__ == "__main__":
    main()
