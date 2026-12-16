"""Shared look for every figure in docs/: light + dark variants, text as vector outlines (renders identically
everywhere, no font needed on the reader's machine).  Palette = validated default (dataviz reference palette):
slots 1-3 pass all-pairs CVD checks in both modes; light-mode orange/aqua are < 3:1 on white, so every chart
carries direct labels and the article repeats the numbers in a table."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

plt.rcParams.update({
    "font.family": ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS"],
    "svg.fonttype": "path",
    "axes.unicode_minus": False,
    "svg.hashsalt": "recon-bench",  # deterministic element ids -> regenerating an unchanged figure gives no git diff
})

THEMES = {
    "light": dict(bg="#ffffff", plane="#f6f7f9", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  border="#dcdcdc", muted="#b8b8b8", s=["#257de0", "#f47230", "#00b894"],
                  tint=["#e9f2fc", "#fef0e8", "#e5f7f3"], on_fill="#ffffff"),
    "dark": dict(bg="#0d1117", plane="#161b22", ink="#efefef", ink2="#9c9c9c", grid="#262b33", axis="#474747",
                 border="#30363d", muted="#5a5f66", s=["#338ced", "#e76624", "#00a888"],
                 tint=["#14253a", "#33200f", "#0e2b25"], on_fill="#ffffff"),
}


def canvas(t, w_px, h_px, dpi=100):
    """A blank drawing area in pixel units, y pointing down."""
    fig = plt.figure(figsize=(w_px / dpi, h_px / dpi), dpi=dpi)
    fig.patch.set_facecolor(t["bg"])
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w_px)
    ax.set_ylim(h_px, 0)
    ax.axis("off")
    return fig, ax


def box(ax, t, x, y, w, h, fill=None, edge=None, lw=1.0, r=10, dashed=False, z=2):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", linewidth=lw,
                       facecolor=fill or t["bg"], edgecolor=edge or t["border"], zorder=z,
                       linestyle=(0, (5, 3)) if dashed else "solid")
    ax.add_patch(p)
    return p


def arrow(ax, t, p0, p1, color=None, lw=1.5, dashed=False, rad=0.0, z=1):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>,head_length=7,head_width=3.5", mutation_scale=1, lw=lw,
                        color=color or t["ink2"], zorder=z, connectionstyle=f"arc3,rad={rad}",
                        linestyle=(0, (5, 3)) if dashed else "solid", shrinkA=0, shrinkB=0)
    ax.add_patch(a)


def text(ax, t, x, y, s, size=11, color=None, weight="normal", ha="left", va="top", z=5, ls=1.35):
    ax.text(x, y, s, fontsize=size * 0.75, color=color or t["ink"], fontweight=weight, ha=ha, va=va, zorder=z,
            linespacing=ls)


def chip(ax, t, x, y, label, color, z=6):
    """Small pill with a coloured dot + label (identity never by colour alone)."""
    w = 14 + 7.5 * sum(2 if ord(c) > 0x2E80 else 1.05 for c in label) + 6
    box(ax, t, x, y, w, 20, fill=t["plane"], edge=t["border"], lw=0.8, r=10, z=z)
    ax.add_patch(matplotlib.patches.Circle((x + 11, y + 10), 4, color=color, zorder=z + 1))
    text(ax, t, x + 20, y + 10.5, label, size=10.5, color=t["ink2"], va="center", z=z + 1)
    return w


def save(fig, path_stem, theme, preview_dir=None):
    """docs/figures/<name>.svg (light) and <name>-dark.svg; optional PNG preview elsewhere for checking."""
    from pathlib import Path

    suffix = "" if theme == "light" else "-dark"
    fig.savefig(f"{path_stem}{suffix}.svg", facecolor=fig.get_facecolor(), metadata={"Date": None})
    if preview_dir:
        fig.savefig(Path(preview_dir) / f"{Path(path_stem).name}{suffix}.png", facecolor=fig.get_facecolor(), dpi=150)
    plt.close(fig)
