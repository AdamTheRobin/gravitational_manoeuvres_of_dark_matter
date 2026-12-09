#!/usr/bin/env python3
"""
Figure 1: stellar spatial probability density p_s(r) (spherically averaged
Sormani et al. 2022 model) and the NFW dark-matter density rho_chi(r) of
Eq. (2.1) versus radius.

Usage:  python fig1_density.py [result pickle] [--out stem] [--rvir kpc]
Reads results_paper.pkl or result_database.pkl (see paperdata.py);
fonts and grid colour from paperstyle.py.
"""

import argparse
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import (AutoMinorLocator, FixedLocator, FuncFormatter,
                               LogFormatterSciNotation, LogLocator)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paperstyle as ps   # noqa: E402
import paperdata          # noqa: E402


def sf(text):
    return rf"\textsf{{{text}}}" if plt.rcParams["text.usetex"] else text


SF = dict(family="sans-serif")

BLUE_LINE = "#4169E1"
BLUE_FILL = "#6495ED"
RED_LINE = "#C0504D"
RED_FILL = "#E8A09E"


def add_named_major_tick(ax, label, value):
    """Keep the decade ticks of a log x axis and add one labelled tick at `value`."""
    lo, hi = ax.get_xlim()
    base_fmt = LogFormatterSciNotation(base=10)

    def fmt(val, pos):
        return label if np.isclose(val, value, rtol=1e-3) else base_fmt(val, pos)

    decades = [t for t in LogLocator(base=10).tick_values(lo, hi) if lo <= t <= hi]
    ax.xaxis.set_major_locator(FixedLocator(sorted(set(decades) | {value})))
    ax.xaxis.set_major_formatter(FuncFormatter(fmt))


def make_figure(r, p_star, rho_nfw, rvir, shell=False, rvir_label=r"$R_{\mathrm{vir}}$", fill=True):
    """Both quantities of the same kind on the two axes: densities (default)
    or, with shell=True, radial distributions 4 pi r^2 x density."""
    c_star, c_dm = RED_LINE, BLUE_LINE
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    axt = ax.twinx()

    y_s = 4 * np.pi * r**2 * p_star if shell else p_star
    y_d = 4 * np.pi * r**2 * rho_nfw if shell else rho_nfw
    ax.plot(r, y_s, color=c_star, lw=1.2, zorder=3)
    axt.plot(r, y_d, color=c_dm, lw=1.2, zorder=3)

    ax.set_xscale("log"); ax.set_yscale("log"); axt.set_yscale("log")
    ax.set_xlim(r.min(), rvir)
    # same number of decades on both axes, so the slopes are comparable by eye
    decades = 7
    ax.set_ylim(y_s.max() * 3 / 10**decades, y_s.max() * 3)
    axt.set_ylim(y_d.max() * 3 / 10**decades, y_d.max() * 3)

    if fill:
        # translucent fills under the curves, as the bars of Fig. 4
        ax.fill_between(r, y_s, ax.get_ylim()[0], color=RED_FILL, alpha=0.5, lw=0, zorder=1)
        axt.fill_between(r, y_d, axt.get_ylim()[0], color=BLUE_FILL, alpha=0.5, lw=0, zorder=1)

    ax.set_xlabel(r"$r\ \mathrm{[kpc]}$")
    if shell:
        ax.set_ylabel(r"$4\pi r^2 p_s(r)\ \mathrm{[kpc^{-1}]}$", color=c_star)
        axt.set_ylabel(r"$4\pi r^2 \rho_\chi(r)\ [M_\odot\,\mathrm{kpc^{-1}}]$", color=c_dm)
    else:
        ax.set_ylabel(r"$p_s(r)\ \mathrm{[kpc^{-3}]}$", color=c_star)
        axt.set_ylabel(r"$\rho_\chi(r)\ [M_\odot\,\mathrm{kpc^{-3}}]$", color=c_dm)

    ax.grid(True, which="major", color=ps.GRID, lw=0.6); ax.set_axisbelow(True)
    ax.tick_params(axis="y", which="both", colors=c_star)
    ax.spines["right"].set_visible(False)
    axt.tick_params(axis="y", which="both", colors=c_dm)
    axt.spines["left"].set_visible(False)
    for sp in axt.spines.values():                  # black frame as in Fig. 4; colour only on ticks and labels
        sp.set_zorder(5)

    # direct labels, so the colours are not the only key
    i = int(np.argmin(np.abs(r - 1.0)))
    ax.annotate(sf("stars"), xy=(r[i], y_s[i]), xytext=(6, 8), textcoords="offset points", color=c_star, fontsize=9, **SF)
    i = int(np.argmin(np.abs(r - 40.0)))
    axt.annotate(sf("dark matter"), xy=(r[i], y_d[i]), xytext=(6, 8), textcoords="offset points", color=c_dm, fontsize=9, **SF)

    add_named_major_tick(ax, rvir_label, rvir)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pickle", nargs="?")
    ap.add_argument("--out", default="fig1_density")
    ap.add_argument("--rvir", type=float, default=None, help="right edge of the x axis [kpc]; default: end of the stored radius grid")
    ap.add_argument("--rvir-label", default=r"$R_{\mathrm{vir}}$", help="tick label at the right edge, e.g. $R_{200}$")
    ap.add_argument("--no-fill", action="store_true", help="lines only, no fill under the curves")
    ap.add_argument("--shell", action="store_true", help="plot 4 pi r^2 x density instead of density")
    args = ap.parse_args()

    d = paperdata.load(args.pickle)
    trap = getattr(np, "trapezoid", None) or np.trapz
    print(f"source: {d['source']} ({d['path']})")
    print(f"check: int 4 pi r^2 p_s dr = {trap(4*np.pi*d['r']**2*d['p_star'], d['r']):.4f} (should be ~1)")

    ps.set_style()
    rvir = args.rvir if args.rvir else d["rvir"]
    print(f"halo boundary: {rvir:.1f} kpc")
    fig = make_figure(d["r"], d["p_star"], d["rho_nfw"], rvir, shell=args.shell, rvir_label=args.rvir_label, fill=not args.no_fill)
    fig.savefig(args.out + ".pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(args.out + ".png", bbox_inches="tight", pad_inches=0.02)
    print(f"wrote {args.out}.pdf/.png")


if __name__ == "__main__":
    main()
