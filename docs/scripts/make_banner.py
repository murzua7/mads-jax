"""Build docs/assets/banner.svg with the logo inlined, and a PNG copy for GitHub's link preview.

GitHub shows an SVG as an image, and an SVG image may not load another file, so the banner holds
the logo's drawing itself rather than a reference to logo.svg. Run from the repository root:

    python docs/scripts/make_banner.py
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "assets"


def inline_logo(x: int, y: int, width: int, height: int) -> str:
    logo = (ASSETS / "logo.svg").read_text()
    body = logo[logo.index(">", logo.index("<svg")) + 1 : logo.rindex("</svg>")]
    body = re.sub(r"<title[^>]*>.*?</title>|<desc[^>]*>.*?</desc>", "", body, flags=re.S)
    for name in set(re.findall(r'id="([^"]+)"', body)):  # keep the logo's ids apart
        body = body.replace(f'id="{name}"', f'id="logo-{name}"').replace(
            f"#{name})", f"#logo-{name})"
        )
    return (
        f'<svg x="{x}" y="{y}" width="{width}" height="{height}" viewBox="0 0 520 600">{body}</svg>'
    )


BANNER = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 640" width="1280" height="640" role="img" aria-labelledby="bt bd">
  <title id="bt">mads-jax: multi-agent differentiable simulators in JAX</title>
  <desc id="bd">The mads-jax hexagon beside the package name and its one-line description.</desc>
  <defs>
    <linearGradient id="bbg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#1e2452"/>
      <stop offset="1" stop-color="#0b0e24"/>
    </linearGradient>
    <radialGradient id="bglow" cx="0.28" cy="0.45" r="0.5">
      <stop offset="0" stop-color="#6366f1" stop-opacity="0.28"/>
      <stop offset="1" stop-color="#6366f1" stop-opacity="0"/>
    </radialGradient>
    <pattern id="dots" width="32" height="32" patternUnits="userSpaceOnUse">
      <circle cx="2" cy="2" r="1.4" fill="#a5b4fc" fill-opacity="0.12"/>
    </pattern>
  </defs>
  <rect width="1280" height="640" rx="28" fill="url(#bbg)"/>
  <rect width="1280" height="640" rx="28" fill="url(#dots)"/>
  <rect width="1280" height="640" rx="28" fill="url(#bglow)"/>
  {logo}
  <text x="540" y="290" fill="#f8fafc" font-family="'Inter','Helvetica Neue',Helvetica,Arial,sans-serif"
        font-size="96" font-weight="800" letter-spacing="1">mads-jax</text>
  <text x="544" y="356" fill="#c7d2fe" font-family="'Inter','Helvetica Neue',Helvetica,Arial,sans-serif"
        font-size="34" font-weight="500">Multi-agent differentiable simulators in JAX</text>
  <text x="544" y="440" fill="#a5b4fc" font-family="'JetBrains Mono','DejaVu Sans Mono',Menlo,Consolas,monospace"
        font-size="24">ontology  →  model  →  simulate  →  fit  →  audit</text>
  <rect x="544" y="474" width="560" height="4" rx="2" fill="#818cf8" fill-opacity="0.55"/>
</svg>
"""


def main() -> None:
    (ASSETS / "banner.svg").write_text(BANNER.replace("{logo}", inline_logo(90, 100, 380, 438)))
    subprocess.run(
        [
            "rsvg-convert",
            "-w",
            "1280",
            str(ASSETS / "banner.svg"),
            "-o",
            str(ASSETS / "social-preview.png"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
