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


import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

fig, axs = plt.subplots(3,1, sharex=True, gridspec_kw={'height_ratios': [1.5, 2, 2]}, figsize=(6, 6))
axt = axs[1]
ax = axs[0]
axd = axs[2]
plt.subplots_adjust(wspace=0, hspace=0)
def f(x):
    return x


import numpy as np
import matplotlib.pyplot as plt

v0 = 220
vmax = 540

#ax.set_ylabel(r"$4\pi r^2 n_*(r)\ \mathrm{[kpc^{-1}]}$", color="#9400d3")
#axt.set_ylabel(r"$\rho_{\mathrm{NFW}}\ \mathrm{[M_\odot\cdot kpc^{-3}]}$", color="#009e73")

mpl.rcParams["font.size"] = 12          # základní velikost (výchozí pro vše)
mpl.rcParams["axes.titlesize"] = 14     # název grafu (plt.title)
mpl.rcParams["axes.labelsize"] = 10     # popisky os (xlabel, ylabel)
mpl.rcParams["xtick.labelsize"] = 10    # čísla na ose x
mpl.rcParams["ytick.labelsize"] = 10    # čísla na ose y
mpl.rcParams["legend.fontsize"] = 10    # legenda
mpl.rcParams["figure.titlesize"] = 16   # suptitle


# hladká křivka rozdělení rychlostí (stejné rozdělení jako histogram) je hotová v databázi
curve = database["velocity_distribution"]["curve"]
x_v, tmb = curve["v"], curve["f"]

# ——— data from the database ———
original = np.asarray(database["velocity_distribution"]["short"])
N_short = len(original)
edges_short = np.array(database["integrity"]["edges"][:N_short + 1], dtype=float)   # 0, 20, ..., 540
centers = 0.5 * (edges_short[:-1] + edges_short[1:])
# change_in_vdf je změna hustoty (gain - loss), tedy ve stejných jednotkách jako f(v)
change_density = np.asarray(database["change_in_vdf"]["total"])[:N_short]
relative_change = change_density / original

ax.stairs(original*1e3,edges_short, color="#009e73", lw=1)
ax.plot(x_v, tmb*1e3, lw = 0.75, color="#9400d3", dash_capstyle="round", ls=(5, (10,6)))

ax.set_ylabel("$f(v)\cdot 10^{3}\ [\mathrm{km^{-1}\cdot s}]$ ")


axt.stairs(change_density*1e11, edges_short, color="#009e73", lw=1)
axt.set_ylabel("$\Delta f(v)\cdot 10^{11}\ [\mathrm{km^{-1}\cdot s}]$ ")

axd.stairs(relative_change, edges_short, color="#9400d3", lw=1)
axd.set_ylabel("$\delta f(v)$ ")



#ax.scatter(centers, f(change_density))
axt_tresh = 5e-12
axd_tresh = 10 ** np.floor(np.log10(np.abs(relative_change).max() / 10))   # linear region of the symlog axis


axd.set_yscale("symlog", linthresh = axd_tresh, linscale=2)

if False:
    low1, up1 = axt.get_ylim()
    mask = change_density > 0
    indexes = np.arange(27)[mask]
    vector = np.abs(change_density)
    vector = edges_short[:-1]

    print(vector[mask])

    axt.axvline(60, color="gray", ls="dotted")
    axd.axvline(60, color="gray", ls="dotted")

    axt.axvline(200, color="gray", ls="dotted")
    axd.axvline(200, color="gray", ls="dotted")

    axt.axvline(520, color="gray", ls="dotted")
    axd.axvline(520, color="gray", ls="dotted")


axt.axhline(0, ls=(5, (15,10)), c="lightgray", lw=0.5)

axd.axhline(0, ls=(5, (15,10)), c="lightgray", lw=0.5)
axd.axhline(axd_tresh, ls=(5, (10,6)), c="lightgray", lw=0.5)
axd.axhline(-axd_tresh, ls=(5, (10,6)), c="lightgray", lw=0.5)



ax.set_xlim(0,540)
axt.set_xlim(0,540)
axd.set_xlim(0,540)

axd.set_ylim(1.3 * relative_change.min(), 1.3 * relative_change.max())

axt.set_ylim(1.3 * change_density.min() * 1e11, 1.3 * change_density.max() * 1e11)

# ——— Minor ticks ———

# y osy pro lineární škály (ax, axt).
ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
axt.yaxis.set_minor_locator(ticker.AutoMinorLocator())

# x osa po 20 - u sdílené (sharex) osy locator neputuje automaticky mezi
# subploty, takže se musí nastavit na každém zvlášť.
for a in (ax, axt, axd):
    a.xaxis.set_minor_locator(ticker.MultipleLocator(20))


class SymlogMinorLocator(ticker.SymmetricalLogLocator):
    """Minor ticks pro symlog osu: nad linthresh standardní logaritmické
       dílky (zděděné od SymmetricalLogLocator - subs 2-9 mezi dekádami),
       uvnitř linthresh (lineární pásmo kolem nuly) místo toho rovnoměrně
       rozmístěné lineární dílky (SymmetricalLogLocator samo o sobě v
       lineárním pásmu žádné minor ticky negeneruje)."""
    def __init__(self, transform, linthresh, subs=None):
        super().__init__(transform, subs=subs if subs is not None else np.arange(2, 10))
        self.linthresh = linthresh

    def tick_values(self, vmin, vmax):
        log_ticks = super().tick_values(vmin, vmax)
        # 0 až linthresh rozdělené na 1/10 až 9/10 - stejný vzor "1-9
        # dílků" jako log oblast používá uvnitř každé dekády, jen lineárně.
        subs = np.arange(1, 10)
        lin_ticks = np.concatenate([subs, -subs]) * (self.linthresh / 10)
        lin_ticks = lin_ticks[(lin_ticks >= vmin) & (lin_ticks <= vmax)]
        return np.unique(np.concatenate([log_ticks, lin_ticks]))

axd.yaxis.set_minor_locator(SymlogMinorLocator(axd.yaxis.get_transform(), linthresh=axd_tresh))

# Styl minor/major ticků - musí přijít AŽ PO nastavení locatorů výše,
# protože minorticks_on() by jinak vlastní SymlogMinorLocator na axd
# přepsal zpátky na výchozí (prázdný) minor locator.
for a in (ax, axt, axd):
    a.tick_params(which='minor', direction='in', length=3, width=0.5)
    a.tick_params(which='major', direction='inout', length=5, width=1)

#axd.set_yscale("asinh")
axd.set_xlabel("$v\ \mathrm{[km\cdot s^{-1}]}$")

plot_options.save_figure("distribution")

plot_options.show()
