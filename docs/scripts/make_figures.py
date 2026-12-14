"""Draw the gallery of smooth stand-ins for the README and the documentation.

Each panel shows one stand-in from ``mads_jax.smooth`` beside the exact operation it replaces,
both computed by the package: the exact curve in exact mode, the stand-in in smooth mode. One
figure per GitHub theme, each with its own validated colours (dataviz validator: the series
colour passes every check on its surface; the exact curve is a neutral, dashed reference).
Run from the repository root with the docs dependency group:

    uv run --group docs python docs/scripts/make_figures.py
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mads_jax.smooth as S

jax.config.update("jax_enable_x64", True)
ASSETS = Path(__file__).resolve().parents[1] / "assets"

THEMES = {
    "light": {"surface": "#ffffff", "ink": "#1f2328", "muted": "#59636e", "grid": "#d1d9e0",
              "series": "#6250d6", "exact": "#52514e"},
    "dark": {"surface": "#0d1117", "ink": "#f0f6fc", "muted": "#9198a1", "grid": "#30363d",
             "series": "#9085e9", "exact": "#c3c2b7"},
}  # fmt: skip

X = jnp.linspace(-2.0, 2.0, 801)
TAU = 0.25

# (title, the stand-in's name, function of x)
PANELS: list[tuple[str, str, Callable[[jax.Array], jax.Array]]] = [
    ("floor at zero", "relu", lambda x: S.relu("g_relu", x, TAU)),
    ("minimum with a cap", "smin", lambda x: S.smin("g_smin", x, jnp.asarray(1.0), TAU)),
    ("step, logistic", "step", lambda x: S.step("g_step", x, jnp.asarray(0.0), TAU)),
    ("step, exact outside a band", "step_cubic", lambda x: S.step_cubic("g_cubic", x, jnp.asarray(0.0), 2 * TAU)),
    ("magnitude", "abs_smooth", lambda x: S.abs_smooth("g_abs", x, TAU)),
    ("rounding", "round_", lambda x: S.round_("g_round", 1.5 * x, TAU)),
    ("two-sided bound", "clip", lambda x: S.clip("g_clip", x, jnp.asarray(-1.0), jnp.asarray(1.0), TAU)),
    ("rationing: share filled", "ration",
     lambda x: S.ration("g_ration", jnp.ones((x.shape[0], 1)), x + 2.0, TAU)[:, 0]),
]  # fmt: skip


def draw(theme: str) -> None:
    c = THEMES[theme]
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": c["ink"],
        "axes.labelcolor": c["muted"], "xtick.color": c["muted"], "ytick.color": c["muted"],
    })  # fmt: skip
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.4), facecolor=c["surface"])
    for ax, (title, name, fn) in zip(axes.flat, PANELS, strict=True):
        with S.exact():
            hard = fn(X)
        soft = fn(X)
        ax.set_facecolor(c["surface"])
        ax.grid(True, color=c["grid"], linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(c["grid"])
        ax.tick_params(length=0, labelsize=8)
        xs = X + 2.0 if name == "ration" else X  # rationing is drawn against supply over demand
        ax.plot(xs, hard, color=c["exact"], linewidth=1.6, linestyle=(0, (4, 3)), label="exact")
        ax.plot(
            xs, soft, color=c["series"], linewidth=2.2, solid_capstyle="round", label="stand-in"
        )
        ax.set_title(title, fontsize=10.5, color=c["ink"], loc="left", pad=6, fontweight="bold")
        ax.text(
            0.0,
            1.0,
            f"smooth.{name}",
            transform=ax.transAxes,
            fontsize=8.5,
            color=c["muted"],
            family="DejaVu Sans Mono",
            va="bottom",
            ha="left",
        ).set_position((0.0, 1.13))
        if name == "ration":
            ax.set_xlabel("supply over demand", fontsize=8)
    handles, _ = axes.flat[0].get_legend_handles_labels()
    legend = fig.legend(
        handles,
        ["exact operation", "smooth stand-in"],
        loc="upper right",
        ncol=2,
        frameon=False,
        fontsize=10,
        bbox_to_anchor=(0.995, 1.0),
    )
    for text in legend.get_texts():
        text.set_color(c["ink"])
    fig.suptitle(
        f"8 of the {len(S.CATALOGUE)} named smooth stand-ins, with temperature {TAU}",
        x=0.01,
        ha="left",
        fontsize=12,
        color=c["ink"],
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=2.2)
    fig.savefig(ASSETS / f"standins-{theme}.svg", facecolor=c["surface"], metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    for theme in THEMES:
        draw(theme)
