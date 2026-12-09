#!/usr/bin/env python3
"""
Figure 4 (alternative): the manoeuvre acting on the standard halo model,
told as loss below U and gain above U.

Top:    Δf(v) with the sign encoded in colour: bins that lose particles in
        red, bins that gain in blue.  Reading: mass is moved mostly from the
        bins between ~60 and 220 km/s to the bins above 220 km/s (the lowest
        bins, below 60 km/s, also gain).
Bottom: the relative change |δf| = |Δf / f| on a log axis (or δf on a clipped
        linear axis with --rel linear), with the same sign colouring.

Axis labels put the power of ten into the unit (e.g. [10^-11 km^-1 s]), so
the tick values read as the small numbers they are.

Usage:  python fig4_shm_change_alt.py [result pickle] [--out stem]
"""

import argparse
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.ticker import AutoMinorLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paperstyle as ps   # noqa: E402
import paperdata          # noqa: E402


def sf(text):
    return rf"\textsf{{{text}}}" if plt.rcParams["text.usetex"] else text


SF = dict(family="sans-serif")

V0, VESC, U = 220.0, 540.0, 200.0
# colours shared with Fig. 1 (override the paperstyle palette here)
C_LOSS, C_GAIN = "#C0504D", "#4169E1"        # outline / text colours: red (lost), blue (gained)
F_LOSS, F_GAIN = "#E8A09E", "#6495ED"        # fills, shared with Fig. 1
ALPHA_LOSS, ALPHA_GAIN = 0.5, 0.5
EDGE = None                                 # bar outlines use C_LOSS / C_GAIN
X_LOST, X_GAINED = 150.0, 350.0
Y_BOTTOM_LABELS = 10**-7.5
V_PLOT_MAX = 520.0           # x axis stops before the last bin (520-540 km/s), which is
                             # dominated by the hard cut-off at v_esc


def make_figure(edges, f, df, rel_mode="abslog"):
    c_loss, c_gain = C_LOSS, C_GAIN
    t_loss, t_gain = to_rgba(F_LOSS, ALPHA_LOSS), to_rgba(F_GAIN, ALPHA_GAIN)
    dv = edges[1] - edges[0]
    centres = 0.5 * (edges[:-1] + edges[1:])

    fig, (ax_d, ax_c) = plt.subplots(2, 1, sharex=True, figsize=(6.0, 5.2),
                                     gridspec_kw={"height_ratios": [1.0, 1.0], "hspace": 0})

    # ---- top: Δf, colour by sign --------------------------------------------
    pos, neg = df.clip(min=0), df.clip(max=0)
    ax_d.bar(centres, neg / 1e-11, width=dv, color=t_loss, edgecolor=c_loss, lw=0.8, align="center")
    ax_d.bar(centres, pos / 1e-11, width=dv, color=t_gain, edgecolor=c_gain, lw=0.8, align="center")
    ax_d.axhline(0, color=ps.AXIS, lw=0.6)
    ax_d.set_ylabel(r"$\Delta f(v)\ \mathrm{[10^{-11}\,km^{-1}\,s]}$")
    ylo, yhi = ax_d.get_ylim()
    ax_d.text(X_LOST, -5, sf("lost"), color=c_loss, ha="center", va="center", fontsize=9, **SF)
    ax_d.annotate(sf("gained"), xy=(X_GAINED, yhi * 0.80), xytext=(0, -3), textcoords="offset points",
                  color=c_gain, ha="center", va="center", fontsize=9, **SF)

    # ---- bottom: relative change δf = Δf / f -------------------------------
    rel = np.divide(df, f, out=np.zeros_like(df), where=f > 0)
    if rel_mode == "abslog":
        # |δf| on a clean log axis; the sign is already carried by the colour
        # (blue = gain, red = loss), exactly as in the top panel
        gain, loss = np.where(rel > 0, rel, np.nan), np.where(rel < 0, -rel, np.nan)
        ax_c.bar(centres, gain, width=dv, color=t_gain, edgecolor=c_gain, lw=0.8, align="center")
        ax_c.bar(centres, loss, width=dv, color=t_loss, edgecolor=c_loss, lw=0.8, align="center")
        ax_c.set_yscale("log")
        ax_c.set_ylim(1e-9, 3e-7)
        ax_c.set_ylabel(r"$|\delta f(v)|$")
        ax_c.text(X_LOST, Y_BOTTOM_LABELS, sf("lost"), color=c_loss, ha="center", va="center", fontsize=9, **SF)
        ax_c.text(X_GAINED, Y_BOTTOM_LABELS, sf("gained"), color=c_gain, ha="center", va="center", fontsize=9, **SF)
    else:
        # linear axis in units of 1e-8, clipped; off-scale bins get an arrow
        pos, neg = rel.clip(min=0), rel.clip(max=0)
        ax_c.bar(centres, neg / 1e-8, width=dv, color=t_loss, edgecolor=c_loss, lw=0.8, align="center")
        ax_c.bar(centres, pos / 1e-8, width=dv, color=t_gain, edgecolor=c_gain, lw=0.8, align="center")
        ax_c.set_ylim(-1.5, 1.5)
        for c, val in zip(centres, rel / 1e-8):
            if val > 1.5:
                ax_c.annotate(f"{val:.0f}", xy=(c, 1.5), xytext=(c, 1.15), ha="center", va="top", fontsize=8,
                              color=c_gain, arrowprops=dict(arrowstyle="->", color=c_gain, lw=0.8))
        ax_c.axhline(0, color=ps.AXIS, lw=0.6)
        ax_c.set_ylabel(r"$\delta f(v)\ [10^{-8}]$")
    ax_c.set_xlabel(r"$v\ \mathrm{[km\,s^{-1}]}$")
    F = np.abs(df).sum() * dv / 2
    print(f"F = sum|Δf| dv / 2 = {F:.3e}")

    for ax in (ax_d, ax_c):
        ax.grid(True, which="major", color=ps.GRID, lw=0.45)            # behind the bars
        ax.set_axisbelow(True)
        ax.set_xlim(0, V_PLOT_MAX)
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.axvline(U, color=ps.MUTED, lw=0.6, ls=":")
    ax_c.text(U + 6, 2.2e-7, r"$U$", color=ps.MUTED, fontsize=9, va="top")   # bottom panel, above the bars
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pickle", nargs="?")
    ap.add_argument("--out", default="fig4_shm_change_alt")
    ap.add_argument("--rel", default="abslog", choices=["abslog", "linear"], help="bottom panel: |δf| on a log axis, or δf linear and clipped")
    args = ap.parse_args()

    d = paperdata.load(args.pickle)
    print(f"source: {d['source']} ({d['path']})")
    ps.set_style()
    fig = make_figure(d["edges"], d["f"], d["df"], rel_mode=args.rel)
    fig.savefig(args.out + ".pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(args.out + ".png", bbox_inches="tight", pad_inches=0.02)
    print(f"wrote {args.out}.pdf/.png")


if __name__ == "__main__":
    main()
