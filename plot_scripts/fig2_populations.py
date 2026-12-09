#!/usr/bin/env python3
"""
Figure 2 (alternative layout): population histories with the scale and the
shape separated.

Left:  N_s(t) / max_t N_s(t), linear axis.  Shows when each class builds up
       or declines without the 10^6 dynamic range of the absolute numbers.
Right: present-day census N_s(T_MW) as a horizontal bar chart on a log axis,
       same colours; this carries the scale information and doubles as the
       legend, so the left panel needs none.

Usage:  python fig2_populations_alt.py [result pickle] [--out stem] [--linear-t]
"""

import argparse
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
from matplotlib.ticker import AutoMinorLocator, FixedLocator, FuncFormatter, LogFormatterSciNotation, LogLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paperstyle as ps   # noqa: E402
import paperdata          # noqa: E402

T_MW = 13.808
ORDER = ["O", "B", "A", "F", "G", "K", "M", "BD", "WD", "NS", "BH"]
MAIN_SEQ = ORDER[:8]
REMNANTS = ORDER[8:]
AXIS_BLACK = "black"
LABEL_SIZE = 9


def usetex():
    return bool(plt.rcParams["text.usetex"])


def bold(size=LABEL_SIZE):
    return dict(fontsize=size, fontweight="bold", family="sans-serif")


def sf(text):
    return rf"\textsf{{\textbf{{{text}}}}}" if usetex() else text


def sci(v):
    e = int(np.floor(np.log10(v)))
    m = round(v / 10**e, 2)
    if m >= 10:
        m, e = round(m / 10, 2), e + 1
    s = f"{m:.2f}".rstrip("0")
    s = s + "0" if s.endswith(".") else s
    return rf"${s}\times10^{{{e}}}$"


def two_hue_colours():
    """Red family for main-sequence stars and brown
    dwarfs (a light-to-dark ramp from O to M), blue for the remnants.  Every
    curve is labelled directly, so the shade only helps to follow a curve
    through a crossing."""
    from matplotlib.colors import LinearSegmentedColormap, to_hex
    ramp = LinearSegmentedColormap.from_list("reds", ["#DB8F86", ps.LINE_RED, "#5E1B1B"])
    col = {k: to_hex(ramp(x)) for k, x in zip(MAIN_SEQ, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.0, 1.0])}
    col.update({k: ps.LINE_BLUE for k in REMNANTS})
    return col


def add_named_major_tick(ax, label, value):
    lo, hi = ax.get_xlim()
    base_fmt = LogFormatterSciNotation(base=10)

    def fmt(val, pos):
        return label if np.isclose(val, value, rtol=1e-3) else base_fmt(val, pos)

    decades = [t for t in LogLocator(base=10).tick_values(lo, hi) if lo <= t <= hi]
    ax.xaxis.set_major_locator(FixedLocator(sorted(set(decades) | {value})))
    ax.xaxis.set_major_formatter(FuncFormatter(fmt))


def make_figure(t, N, log_t=True, scheme="classes"):
    fig, (ax, axb) = plt.subplots(1, 2, figsize=(8.4, 4.0), gridspec_kw={"width_ratios": [2.3, 1], "wspace": 0.16})

    unified = scheme == "unified"
    COL = two_hue_colours() if unified else ps.STELLAR
    TXT = {k: COL[k] for k in ORDER}

    # ---- left: normalised histories ------------------------------------------
    for key in ORDER:
        y = N[key] / N[key].max()
        ls = "-" if key in MAIN_SEQ else (0, (4, 2))
        ax.plot(t, y, color=COL[key], lw=1.6 if unified else 1.8, ls=ls)

    # direct labels: at the peak for classes that peak and decline, and one
    # label for the group of long-lived classes, whose normalised histories
    # coincide (they all follow the cumulative star-formation history)
    peaked = [k for k in MAIN_SEQ if N[k][-1] / N[k].max() < 0.9]
    for k in peaked:
        i = int(np.argmax(N[k]))
        x = t[i] if t[i] > 0.12 else (0.13 if log_t else 0.3)
        ax.annotate(sf(k), xy=(x, 1.0), xytext=(0, 5), textcoords="offset points",
                    color=TXT[k], ha="center", va="bottom", **bold())
    ref = N["M"] / N["M"].max()
    accum = [k for k in ORDER if np.max(np.abs(N[k] / N[k].max() - ref)) < 0.02]
    others = [k for k in ORDER if k not in peaked and k not in accum]      # e.g. G, WD

    def leader_label(names, key, t_anchor, xy_text):
        i = int(np.argmin(np.abs(t - t_anchor)))
        parts = []
        for j, name in enumerate(names):
            parts.append(TextArea(sf(name), textprops=dict(color=TXT[name], **bold())))
            if j < len(names) - 1:
                parts.append(TextArea(", ", textprops=dict(color=ps.INK2, fontsize=LABEL_SIZE)))
        box = HPacker(children=parts, align="baseline", pad=0, sep=0)
        ab = AnnotationBbox(box, xy=(t[i], N[key][i] / N[key].max()), xybox=xy_text,
                            xycoords="data", boxcoords="data", box_alignment=(0, 0.5), frameon=False,
                            pad=0.1, arrowprops=dict(arrowstyle="-", color=ps.MUTED, lw=0.6, shrinkA=2, shrinkB=2))
        ax.add_artist(ab)
        return ab

    if log_t:
        leader_label(accum, "M", 4.0, (5.2, 0.12))
        if "WD" in others:
            leader_label(["WD"], "WD", 5.5, (5.4, 0.21))
        if "G" in others:
            leader_label(["G"], "G", 9.0, (7.2, 1.06))
    else:
        leader_label(accum, "M", 2.0, (4.0, 0.055))   # leader crosses only the WD curve
        if "WD" in others:
            leader_label(["WD"], "WD", 9.3, (9.6, 0.50))
        if "G" in others:
            leader_label(["G"], "G", 10.5, (9.6, 1.06))

    if log_t:
        ax.set_xscale("log"); ax.set_xlim(1e-1, T_MW)
        add_named_major_tick(ax, r"$T_{\mathrm{MW}}$", T_MW)
    else:
        ax.set_xlim(0, T_MW)
        ax.set_xticks([0, 2, 4, 6, 8, 10, 12, T_MW])
        ax.set_xticklabels(["0", "2", "4", "6", "8", "10", "12", r"$T_{\mathrm{MW}}$"])
    ax.set_ylim(0, 1.14)
    ax.set_xlabel(r"$t\ \mathrm{[Gyr]}$")
    ax.set_ylabel(r"$N_s(t)\,/\,\max N_s(t)$")
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.grid(True, which="major", color=ps.GRID, lw=0.6); ax.set_axisbelow(True)

    # ---- right: present-day census -------------------------------------------
    ypos = np.arange(len(ORDER))[::-1]
    vals = [N[k][-1] for k in ORDER]
    if unified:      # pastel bodies with outlines in the dark shade of the same hue
        axb.barh(ypos, vals, height=0.72, lw=ps.EDGE_LW,
                 color=[ps.FILL_RED if k in MAIN_SEQ else ps.FILL_BLUE for k in ORDER],
                 edgecolor=[ps.LINE_RED if k in MAIN_SEQ else ps.LINE_BLUE for k in ORDER])
    else:
        axb.barh(ypos, vals, color=[COL[k] for k in ORDER], height=0.72)
    axb.set_xscale("log"); axb.set_xlim(3e4, 1e12)
    axb.set_ylim(-0.6, len(ORDER) - 0.4)
    axb.set_xlabel(r"$N_s(T_{\mathrm{MW}})$")
    axb.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
    axb.grid(True, axis="x", which="major", color=ps.GRID, lw=0.6); axb.set_axisbelow(True)

    axb.set_yticks(ypos)
    axb.set_yticklabels([sf(k) for k in ORDER], **bold())
    for lbl, k in zip(axb.get_yticklabels(), ORDER):
        lbl.set_color(TXT[k])
    axb.tick_params(axis="y", length=0, pad=4)

    for s in ("top", "right"):
        axb.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        axb.spines[s].set_color(AXIS_BLACK)
    axb.tick_params(axis="x", colors=AXIS_BLACK)

    for y, v in zip(ypos, vals):
        axb.text(v * 1.4, y, sci(v), va="center_baseline", ha="left", color=AXIS_BLACK, fontsize=LABEL_SIZE)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pickle", nargs="?")
    ap.add_argument("--out", default="fig2_populations_alt")
    ap.add_argument("--scheme", default="classes", choices=["classes", "unified"],
                    help="classes: one colour per stellar class; unified: red (stars) / blue (remnants)")
    ap.add_argument("--linear-t", action="store_true", help="linear instead of logarithmic time axis")
    args = ap.parse_args()

    d = paperdata.load(args.pickle)
    print(f"source: {d['source']} ({d['path']})")
    if abs(d["t"][-1] - T_MW) > 0.1:
        print(f"warning: the data end at t = {d['t'][-1]:.3f} Gyr, but T_MW = {T_MW} Gyr in this script")
    ps.set_style()
    fig = make_figure(d["t"], d["N"], log_t=not args.linear_t, scheme=args.scheme)
    fig.savefig(args.out + ".pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(args.out + ".png", bbox_inches="tight", pad_inches=0.02)
    print(f"wrote {args.out}.pdf/.png")


if __name__ == "__main__":
    main()
