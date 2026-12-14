"""Every image the built documentation site refers to exists.

MkDocs rewrites Markdown links but not the paths inside raw HTML, such as the ``<picture>``
elements that switch figures with the reader's theme, and ``mkdocs build --strict`` does not
check those. Run after the build, from the repository root:

    python docs/scripts/check_site_images.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parents[2] / "site"


def main() -> int:
    missing = []
    for page in sorted(SITE.rglob("*.html")):
        text = page.read_text(errors="ignore")
        for ref in re.findall(r'(?:src|srcset)="([^"]+)"', text):
            if ref.startswith(("http://", "https://", "data:", "#")):
                continue
            path = ref.split("#")[0].split("?")[0]
            base = SITE if path.startswith("/") else page.parent  # a path from the site root
            target = (base / path.lstrip("/")).resolve()
            if not target.exists():
                missing.append(f"{page.relative_to(SITE)}: {ref}")
    for m in missing:
        print("MISSING", m)
    print(f"site images: {len(missing)} missing")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
