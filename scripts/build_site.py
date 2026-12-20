#!/usr/bin/env python3
"""Put Re:Solution's website together in _site/, for GitHub Pages (.github/workflows/pages.yml) or a local look.

The page (site/) uses the README's artwork (docs/readme/), the app's screenshots (docs/images/) and the
app's own fonts (upscaler/web/fonts/), so nothing is kept twice in the repository. Standard library only.

    python3 scripts/build_site.py && python3 -m http.server -d _site 8000
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "_site"
PARTS = {  # where it comes from -> where it goes in the site, and which files
    ROOT / "site": (OUT, "*"),
    ROOT / "docs" / "readme": (OUT / "readme", "*"),
    ROOT / "docs" / "images": (OUT / "images", "*.png"),
    ROOT / "upscaler" / "web" / "fonts": (OUT / "fonts", "*.woff2"),
}


def main() -> None:
    shutil.rmtree(OUT, ignore_errors=True)
    for source, (target, pattern) in PARTS.items():
        for path in source.rglob(pattern):
            if path.is_file() and not path.name.startswith(("_", ".")):
                destination = target / path.relative_to(source)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
    (OUT / ".nojekyll").write_text("")
    count = sum(1 for p in OUT.rglob("*") if p.is_file())
    print(f"Built the website in {OUT.relative_to(ROOT)} ({count} files).")


if __name__ == "__main__":
    main()
