# ——— samostatná buňka: vlastní importy, styl i načtení databáze (nezávisí na jiných buňkách) ———
import glob
import os
import pickle
import plot_options   # ukládání a zobrazení grafů: viz plot_options.py
import numpy as np
import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.ticker import LogLocator, LogFormatterSciNotation, FixedLocator, FuncFormatter, AutoMinorLocator

mpl.rcdefaults()   # čistý start, žádná závislost na tom, co běželo před touto buňkou
for _f in glob.glob(os.path.expanduser("~/Library/Fonts/cmun*.ttf")):
    fm.fontManager.addfont(_f)
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["CMU Serif"], "mathtext.fontset": "cm",
    "font.size": 12, "axes.titlesize": 14, "axes.labelsize": 10,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10, "figure.titlesize": 16,
})

# result_database.pkl vzniká v galactic_scale/evaluation_run.py
DATABASE_PATH = next(path for path in ("../result_database.pkl", "result_database.pkl",
                                       "galactic_scale/result_database.pkl") if os.path.exists(path))
with open(DATABASE_PATH, "rb") as database_file:
    database = pickle.load(database_file)

interaction_computing = database["densities"]


def NFW_density(r_kpc, rho0_kpc3, rs_kpc):
    return rho0_kpc3 / ((r_kpc/rs_kpc)*(1+r_kpc/rs_kpc)**2)

rho0_kpc3 = 0.566 * 1.78266192e-27 * 2.938e55 * 1e9   # kg/kpc³
rs_kpc = 14.46
Rvir_kpc = 263.3



mpl.rcParams["font.family"] = "serif"
mpl.rcParams["font.serif"] = ["CMU Serif"]
mpl.rcParams["mathtext.fontset"] = "cm"
mpl.rcParams["font.size"] = 12
mpl.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{upgreek}\usepackage{siunitx}\usepackage{amsmath}\usepackage{amsfonts} \usepackage{amssymb}"
})


import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator


def add_named_major_tick(ax, label, axis="x", where="end"):
    """Popíská major tick dané osy.

    `where` je buď "end"/"start" (vezme se aktuální horní/dolní mez z get_xlim()/get_ylim()),
    nebo přímo číselná hodnota, na kterou se má tick s `label` umístit.
    """
    if axis not in ("x", "y"):
        raise ValueError("axis must be 'x' or 'y'")

    axis_obj = ax.xaxis if axis == "x" else ax.yaxis
    lo, hi = ax.get_xlim() if axis == "x" else ax.get_ylim()

    if isinstance(where, str):
        if where not in ("start", "end"):
            raise ValueError("where must be 'start', 'end', or a numeric value")
        value = hi if where == "end" else lo
    else:
        value = where

    base_fmt = LogFormatterSciNotation(base=10)

    def fmt(val, pos):
        if np.isclose(val, value, rtol=1e-3):
            return label
        return base_fmt(val, pos)

    base_ticks = [t for t in LogLocator(base=10).tick_values(lo, hi) if lo <= t <= hi]
    all_ticks = sorted(set(base_ticks) | {value})

    axis_obj.set_major_locator(FixedLocator(all_ticks))
    axis_obj.set_major_formatter(FuncFormatter(fmt))


fig, ax = plt.subplots()
axt = ax.twinx()
print(interaction_computing.keys())

stellar_color = "tab:blue"
nfw_color = "tab:orange"

ax.plot(interaction_computing["radius_grid"], 4*np.pi*interaction_computing["stellar_density"]*interaction_computing["radius_grid"]**2, color="#9400d3")
axt.plot(interaction_computing["radius_grid"], 5.02899e-31*NFW_density(interaction_computing["radius_grid"], rho0_kpc3,rs_kpc), color="#009e73")


#ax.set_yscale("log")
ax.set_xscale("log")
axt.set_yscale("log")
ax.set_xlim(interaction_computing["radius_grid"].min(), Rvir_kpc)
ax.set_ylim(1e-9, 1)

ax.set_xlabel(r"$r\ \mathrm{[kpc]}$")
ax.set_ylabel(r"$4\pi r^2 n_*(r)\ \mathrm{[kpc^{-1}]}$", color="#9400d3")
axt.set_ylabel(r"$\rho_{\mathrm{NFW}}\ \mathrm{[M_\odot\cdot kpc^{-3}]}$", color="#009e73")

ax.yaxis.set_minor_locator(AutoMinorLocator())
ax.tick_params(axis="y", which="both", colors="#9400d3", width=1)

ax.spines["left"].set_color("#9400d3")
axt.spines["left"].set_visible(False)

axt.tick_params(axis="y", which="both", colors="#009e73")
axt.spines["right"].set_color("#009e73")
ax.spines["right"].set_visible(False)
ax.set_ylim(0, 3e-1)
# R_vir jako major tick na konci x osy (je to doslova poslední hodnota v ose)
add_named_major_tick(ax, r"$R_{\mathrm{vir}}$", axis="x", where="end")

ax.spines["left"].set_linewidth(1.5)
axt.spines["right"].set_linewidth(1.5)


plot_options.save_figure("density")

plot_options.show()