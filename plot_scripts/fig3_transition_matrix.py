#!/usr/bin/env python3
"""
Figure 3: the Galactic transition matrix P_oi = P(v_o | v_i) over the bound
output range (Eq. 2.13), 27 x 27 bins of 20 km/s.  Rows are output bins o
(vertical axis, v_o), columns are input bins i (horizontal axis, v_i); the
diagonal (fixed by normalisation) is drawn in light grey, cells with P = 0 in white.
Colour on a log scale, white contours at every decade.

Orientation: both result pickles store the matrix with rows = output and
columns = input (checked against evaluation_run.py, where the change
operator is transition.T - diag), so no transposition is needed.

Usage:  python fig3_transition_matrix.py [result pickle] [--out stem]
"""

import argparse
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, LogNorm
from matplotlib.ticker import LogFormatterSciNotation, LogLocator, MultipleLocator, NullFormatter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paperstyle as ps   # noqa: E402
import paperdata          # noqa: E402

LEVELS = [1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8]   # decades
VMIN, VMAX = 1e-14, 1e-7


RAMPS = {
    # single-hue ramps from white or a near-white tint to a deep shade of a palette colour
    "teal":   ["#F2FAF8", ps.TINTS["dark_matter"], ps.C["dark_matter"], "#0B4A3E", "#04231D"],
    "violet": ["#F6F4FC", ps.TINTS["stars"],       ps.C["stars"],       "#3B2E7A", "#1C1540"],
    "amber":  ["#FBF7EC", ps.TINTS["highlight"],   ps.C["highlight"],   "#6B4A00", "#332300"],
    "coral":  ["#FDF4F1", ps.TINTS["change"],      ps.C["change"],      "#7A2E1A", "#3D160C"],
    "ink":    ["#F7F7F5", "#CFCFCB", "#8C8C87", "#4A4A47", "#111111"],      # neutral greys
    "pastel": ps.RAMP_BLUE,                                                # white -> pastel blue -> outline blue
    "navy":   ["#F3F6FA", "#A9C0DA", "#2F4F7F", "#1B2F4D", "#0D1826"],      # pastel blue -> navy
    "royal":  [(0.00, "#FFFFFF"), (0.53, "#6495ED"), (0.73, "#4169E1"), (0.88, "#2C4CC0"), (1.00, "#1F3A99")],
}
SEABORN_MAPS = ("mako", "rocket", "flare", "crest", "icefire", "vlag")
CONTOUR = {"teal": "white", "violet": "white", "amber": "white", "coral": "white", "ink": ps.C["change"], "navy": "white",
           "pastel": ps.LINE_BLUE, "royal": "white", "mako": "white", "viridis": "white", "cividis": "white"}
DIAGONAL = "#D9D9D9"


def sequential_cmap(name="teal"):
    """A one-hue light-to-dark ramp from RAMPS, or any matplotlib or seaborn colormap name."""
    if name in RAMPS:
        return LinearSegmentedColormap.from_list("paper_" + name, RAMPS[name])
    if name.removesuffix("_r") in SEABORN_MAPS:
        import seaborn as sns
        return sns.color_palette(name if name.endswith("_r") else name + "_r", as_cmap=True)
    return plt.get_cmap(name).copy()


# ---- small numpy-only helpers (no scipy dependency) -------------------------
def _gauss1d(sigma):
    n = int(3 * sigma)
    x = np.arange(-n, n + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def gaussian_blur(a, sigma):
    k = _gauss1d(sigma)
    pad = len(k) // 2
    b = np.pad(a, pad, mode="reflect")
    b = np.apply_along_axis(lambda m: np.convolve(m, k, mode="valid"), 0, b)
    b = np.apply_along_axis(lambda m: np.convolve(m, k, mode="valid"), 1, b)
    return b


def fill_nan_with_neighbours(a):
    a = a.copy()
    nan = np.isnan(a)
    if not nan.any():
        return a
    padded = np.pad(a, 1, mode="edge")
    neigh = np.stack([padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]])
    a[nan] = np.nanmean(neigh, axis=0)[nan]
    return a


def smooth_log_field(absG, upscale=6, sigma=4, floor=1e-15):
    """log10|G| on a finer grid, Gaussian-smoothed, for drawing contours."""
    logd = np.log10(np.maximum(absG, floor))
    logd = fill_nan_with_neighbours(logd)
    fine = np.kron(logd, np.ones((upscale, upscale)))
    return gaussian_blur(fine, sigma)


# ---- figure ----------------------------------------------------------------
def make_figure(G, edges, cmap_name="teal", label_contours=False, contour_color=None):
    absG = np.abs(G)
    n = absG.shape[0]
    vmax_axis = edges[-1]
    extent = [0, vmax_axis, vmax_axis, 0]           # (left, right, bottom, top): v_out increases downwards

    fig = plt.figure(figsize=(6.4, 6.0))
    ax = fig.add_axes([0.11, 0.10, 0.62, 0.62])
    cax = fig.add_axes([0.83, 0.10, 0.04, 0.62])

    cmap = sequential_cmap(cmap_name)
    line_c = contour_color or CONTOUR.get(cmap_name, "white")
    dark_c = cmap(0.97)
    cmap.set_bad(DIAGONAL)                                                  # NaN diagonal
    img = ax.imshow(np.ma.masked_invalid(absG), origin="upper", extent=extent, aspect="auto",
                    cmap=cmap, norm=LogNorm(vmin=VMIN, vmax=VMAX), interpolation="none")
    img.set_rasterized(True)
    zero = np.ma.masked_where(~(absG == 0), np.ones_like(absG))
    ax.imshow(zero, origin="upper", extent=extent, aspect="auto", cmap=ListedColormap(["white"]),
              interpolation="none").set_rasterized(True)

    # contours of the smoothed log field at the decades in LEVELS
    fine = smooth_log_field(absG)
    nf = fine.shape[0]
    xf = (np.arange(nf) + 0.5) * vmax_axis / nf
    # levels are log10 values (negative), so force solid lines: matplotlib
    # would otherwise draw negative levels dashed
    cs = ax.contour(xf, xf, fine, levels=np.log10(LEVELS), colors=line_c,
                    linewidths=ps.EDGE_LW if cmap_name == "pastel" else (1.3 if cmap_name == "royal" else 0.9), linestyles="solid")
    if line_c == "white" and cmap_name != "royal":
        cs.set(path_effects=[pe.Stroke(linewidth=1.4, foreground="black"), pe.Normal()])
    fmt = {np.log10(l): rf"$10^{{{int(round(np.log10(l)))}}}$" for l in LEVELS}
    # no in-plot labels: the contours sit exactly at the decades of the colour
    # scale, which are marked on the colour bar, so the bar is the key
    if label_contours:
        labels = ax.clabel(cs, fmt=fmt, fontsize=10, inline=False)
        for txt in labels:
            txt.set_rotation(0); txt.set_color(ps.INK)
            txt.set_bbox(dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85))

    # the diagonal (P_ii, fixed by normalisation) is drawn in the DIAGONAL grey

    ax.set_xlim(0, vmax_axis); ax.set_ylim(vmax_axis, 0)
    ax.set_xlabel(r"$v_i\ \mathrm{[km\,s^{-1}]}$")
    ax.set_ylabel(r"$v_o\ \mathrm{[km\,s^{-1}]}$")
    ax.xaxis.set_major_locator(MultipleLocator(100)); ax.yaxis.set_major_locator(MultipleLocator(100))
    ax.tick_params(which="major", direction="inout", length=5)

    # bin indices i (input, columns) on top and o (output, rows) on the right
    cell = vmax_axis / n
    top = ax.secondary_xaxis("top", functions=(lambda v: v / cell + 0.5, lambda j: (j - 0.5) * cell))
    right = ax.secondary_yaxis("right", functions=(lambda v: v / cell + 0.5, lambda i: (i - 0.5) * cell))
    top.set_xlabel("$i$"); right.set_ylabel("$o$")
    for sec in (top, right):
        sec.xaxis.set_major_locator(MultipleLocator(1)) if sec is top else sec.yaxis.set_major_locator(MultipleLocator(1))
        sec.tick_params(labelsize=6, length=2, colors=ps.INK2)
    plt.setp(top.get_xticklabels(), rotation=90)

    # colour bar with the contour levels marked
    cb = fig.colorbar(img, cax=cax)
    cb.set_label(r"$P_{oi}$")
    cb.ax.yaxis.set_major_locator(LogLocator(base=10))
    cb.ax.yaxis.set_major_formatter(LogFormatterSciNotation(base=10))
    cb.ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
    cb.ax.yaxis.set_minor_formatter(NullFormatter())
    cb.ax.tick_params(labelsize=9)
    for lvl in LEVELS:                                   # contour levels = colour-bar decades
        cb.ax.axhline(lvl, color=line_c, lw=1.2)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pickle", nargs="?")
    ap.add_argument("--out", default="fig3_transition_matrix")
    ap.add_argument("--cmap", default="royal", help="royal (default) | mako | pastel | teal | violet | amber | coral | ink | navy | any matplotlib or seaborn map")
    ap.add_argument("--contour", default=None, help="contour colour (default: chosen per colour map)")
    ap.add_argument("--labels", action="store_true", help="also write the decade labels on the contours")
    args = ap.parse_args()

    d = paperdata.load(args.pickle)
    G = d["G"]
    print(f"source: {d['source']} ({d['path']})")
    print(f"|P| off-diagonal range: {np.nanmin(np.abs(G[G != 0])):.2e} .. {np.nanmax(np.abs(G)):.2e}")

    ps.set_style()
    fig = make_figure(G, d["edges"], cmap_name=args.cmap, label_contours=args.labels, contour_color=args.contour)
    fig.savefig(args.out + ".pdf", dpi=400, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(args.out + ".png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    print(f"wrote {args.out}.pdf/.png")


if __name__ == "__main__":
    main()
