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

import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from PIL import Image, ImageColor, ImageEnhance


import glob
import os
import matplotlib as mpl
import matplotlib.font_manager as fm

for _f in glob.glob(os.path.expanduser("~/Library/Fonts/cmun*.ttf")):
    fm.fontManager.addfont(_f)

mpl.rcParams["font.family"] = "serif"
mpl.rcParams["font.serif"] = ["CMU Serif"]
mpl.rcParams["mathtext.fontset"] = "cm"
mpl.rcParams["font.size"] = 12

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

stellar_evolution = database["stellar_evolution"]
Nunitbump = stellar_evolution["stellar_count_database"]      # per type: time_evolution, t_centers, mean_count, mass_range
Nunit = stellar_evolution["mean_counts"]                     # <N_1> per type
N_counts = stellar_evolution["stellar_observation"]["stellar_observation"]   # number of stars of each type today

mpl.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{upgreek}\usepackage{siunitx}\usepackage{amsmath}\usepackage{amsfonts} \usepackage{amssymb}"
})

from matplotlib.ticker import (AutoMinorLocator)

def adjust_saturation_with_pillow(hex_color: str, factor: float) -> str:
    """
    Increase (or decrease) the saturation of a hex colour using Pillow.

    :param hex_color: A string like "#6699CC" or "6699CC"
    :param factor:     Saturation multiplier (e.g. 1.2 to +20%, 0.8 to –20%)
    :return:           New hex colour string, e.g. "#7ABFFF"
    """
    # Ensure leading '#'
    if not hex_color.startswith('#'):
        hex_color = f'#{hex_color}'
    # Parse hex → RGB tuple
    rgb = ImageColor.getrgb(hex_color)

    # Make a 1×1 image of that colour
    img = Image.new('RGB', (1, 1), rgb)
    # Enhance its “color” (saturation)
    enhancer = ImageEnhance.Color(img)
    img_vibrant = enhancer.enhance(factor)

    # Pull back out the single pixel, format as hex
    r, g, b = img_vibrant.getpixel((0, 0))
    return "#{:02X}{:02X}{:02X}".format(r, g, b)


# Example
original = "#6699CC"
more_vibrant = adjust_saturation_with_pillow(original, 1.5)  # +50% saturation
print(f"{original} → {more_vibrant}")




fig, ax = plt.subplots(figsize=(6.75, 4))


colors = {
          'K': '#ffd5ab',
          'G': '#ffe1c7',
          'F': '#eeeadd',
          'A': '#9ab0ff',
          'B': '#7895ff',
          'O': '#5c7cff',
          }

for key in ['G', 'K', 'F']:
    colors[key] = adjust_saturation_with_pillow(colors[key], 8)
for key in ['A', 'B', 'O']:
    colors[key] = adjust_saturation_with_pillow(colors[key], 2)


rem_colors = {'NS': '#7dffbe',
          'WD': '#dddddd',
          'BH': '#666666',
          'BD': '#964B00',
          'M': '#ff6813'}



colors = rem_colors | colors

labels = list(colors.keys())




#cmap = cm.get_cmap('viridis')
#colors = [cmap(i / (len(y_values) - 1)) for i in range(len(y_values))]

print(Nunitbump[key]["time_evolution"].shape)

def every_nth(string, nth):
    list = string.split()
    nths = []
    for i in range(nth):
        nths = nths + list[i::nth]
        print(nths)
    return nths




for key in every_nth("O B A F G K M BD WD NS BH",6):
    ax.plot(Nunitbump[key]["t_centers"], Nunitbump[key]["time_evolution"]*N_counts[key], color=colors[key], linewidth=2, label=key)


plt.grid(True, linestyle=(0, (5, 10)), alpha=0.5,color='lightgray', dash_capstyle='round', linewidth=0.5)
ax.xaxis.set_minor_locator(AutoMinorLocator())
ax.yaxis.set_minor_locator(AutoMinorLocator())
ax.set_xlabel(r"$t$ [Gyr]", fontsize=12)
ax.set_ylabel(r"$N(t)$", fontsize=12)
ax.set_yscale('log')
ax.set_xscale('log')
ax.set_xlim(1e-1, Nunitbump[key]["t_centers"].max())

leg = ax.legend(
    loc="lower center",  # Spodní střed legendy se ukotví na pozici bbox_to_anchor
    bbox_to_anchor=(0.5, 1.0),  # x=0.5 (uprostřed šířky), y=1.02 (těsně nad horní okraj)
    ncols=6,  # Počet sloupců
    frameon=False,  # Volitelně: odstraní rámeček kolem legendy
    handlelength=1.5
)

for line in leg.get_lines():
    line.set_linewidth(2)

add_named_major_tick(ax, r"$T^\circledast$", "x", "end")

plot_options.save_figure("stellar_number_history", dpi=300)

plot_options.show()
