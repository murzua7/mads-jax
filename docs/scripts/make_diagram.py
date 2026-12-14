"""Draw the workflow diagram, ontology to audit, once per GitHub theme.

Run from the repository root:

    python docs/scripts/make_diagram.py
"""

from __future__ import annotations

from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "assets"

THEMES = {
    "light": {"surface": "#ffffff", "card": "#f6f8fa", "edge": "#d1d9e0", "ink": "#1f2328",
              "muted": "#59636e", "accent": "#6250d6", "accent_soft": "#ece9fb"},
    "dark": {"surface": "#0d1117", "card": "#151b23", "edge": "#30363d", "ink": "#f0f6fc",
             "muted": "#9198a1", "accent": "#9085e9", "accent_soft": "#221f3d"},
}  # fmt: skip

STAGES = [
    (
        "1",
        "Ontology",
        "what the system holds,",
        "each entry tiered by",
        "how certain it is",
        "mads_jax.ontology",
    ),
    (
        "2",
        "Model",
        "one function per",
        "mechanism, checked",
        "against the ontology",
        "mads_jax.model",
    ),
    (
        "3",
        "Simulate",
        "every flow booked",
        "twice, conserved",
        "totals checked",
        "mads_jax.simulate",
    ),
    ("4", "Fit", "gradients, search,", "or both in one step", "", "mads_jax.inference"),
    ("5", "Audit", "Table 2 marks, weak", "directions, claims,", "validation", "mads_jax.audit"),
]

W, H = 1200, 330
CARD_W, CARD_H, GAP, TOP = 200, 196, 40, 34
SANS = "'Inter','Helvetica Neue',Helvetica,Arial,sans-serif"
MONO = "'JetBrains Mono','DejaVu Sans Mono',Menlo,Consolas,monospace"


def svg(theme: str) -> str:
    c = THEMES[theme]
    x0 = (W - (5 * CARD_W + 4 * GAP)) / 2
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        'role="img" aria-labelledby="wt wd">',
        '<title id="wt">The mads-jax workflow</title>',
        '<desc id="wd">Five steps from ontology to audit, with the audit\'s evidence returning to the '
        "ontology.</desc>",
        f'<defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c["accent"]}"/></marker></defs>',
        f'<rect width="{W}" height="{H}" rx="18" fill="{c["surface"]}"/>',
    ]
    for i, (num, title, a, b, d, module) in enumerate(STAGES):
        x = x0 + i * (CARD_W + GAP)
        parts += [
            f'<rect x="{x}" y="{TOP}" width="{CARD_W}" height="{CARD_H}" rx="14" fill="{c["card"]}" '
            f'stroke="{c["edge"]}" stroke-width="1.5"/>',
            f'<circle cx="{x + 30}" cy="{TOP + 32}" r="15" fill="{c["accent_soft"]}"/>',
            f'<text x="{x + 30}" y="{TOP + 38}" text-anchor="middle" font-family="{SANS}" font-size="15" '
            f'font-weight="700" fill="{c["accent"]}">{num}</text>',
            f'<text x="{x + 54}" y="{TOP + 39}" font-family="{SANS}" font-size="20" font-weight="700" '
            f'fill="{c["ink"]}">{title}</text>',
        ]
        for j, line in enumerate((a, b, d)):
            parts.append(
                f'<text x="{x + 18}" y="{TOP + 82 + 22 * j}" font-family="{SANS}" font-size="15" '
                f'fill="{c["muted"]}">{line}</text>'
            )
        parts.append(
            f'<text x="{x + 18}" y="{TOP + CARD_H - 18}" font-family="{MONO}" font-size="12.5" '
            f'fill="{c["accent"]}">{module}</text>'
        )
        if i < 4:
            ax = x + CARD_W + 6
            parts.append(
                f'<line x1="{ax}" y1="{TOP + CARD_H / 2}" x2="{ax + GAP - 12}" y2="{TOP + CARD_H / 2}" '
                f'stroke="{c["accent"]}" stroke-width="2.5" marker-end="url(#arrow)"/>'
            )
    first_mid = x0 + CARD_W / 2
    last_mid = x0 + 4 * (CARD_W + GAP) + CARD_W / 2
    y = TOP + CARD_H
    parts += [
        f'<path d="M{last_mid},{y + 6} C{last_mid},{y + 62} {first_mid},{y + 62} {first_mid},{y + 10}" '
        f'fill="none" stroke="{c["accent"]}" stroke-width="2" stroke-dasharray="6 5" marker-end="url(#arrow)"/>',
        f'<text x="{W / 2}" y="{y + 72}" text-anchor="middle" font-family="{SANS}" font-size="15" '
        f'fill="{c["muted"]}">identifiability and claim checks return to the ontology as evidence</text>',
        "</svg>",
    ]
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    for theme in THEMES:
        (ASSETS / f"workflow-{theme}.svg").write_text(svg(theme))
