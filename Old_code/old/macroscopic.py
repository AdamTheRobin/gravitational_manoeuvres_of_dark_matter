import numpy as np
from unit_convert import UnitConvert
import matplotlib as mpl

font_size = 16
mpl.rcParams.update({'font.size': font_size})
inch_to_centimetre = 1/2.54
inch_to_pt = 72
document_size_width = 363 # pt
width_to_height_ratio = 4/3
fig_height_pt = document_size_width/width_to_height_ratio
fig_width_pt = document_size_width

fig_width = fig_width_pt/inch_to_pt
fig_height = fig_height_pt/inch_to_pt
# fig, ax = plt.subplots(figsize=(fig_width,fig_height))

variables = {
    "star_density": 1e3, # pc^-3
    "star_radius": 200, # pc

    "galaxy_radius": 8.1e3, # pc

    "dm_density0": 0.51, # GeV/cm^3
    "dm_scale_parameter" : 8.1e3, # pc

    "bin_number": 10000,
    "virial_radius": 261.3e3 # pc
}


def NFW(r, rho0, rs):
    return rho0 / (r/rs * (1.0 + r/rs)**2)
def bin_volume(r1, r2):
    return 4./3. * np.pi * (r2**3 - r1**3)
def bin_mid(r1, r2):
    return (r1 + r2) / 2.
def bin_star_distrib(variables, r1, r2):
    return variables["star_density"] * np.exp(-bin_mid(r1, r2)/variables["star_radius"])
def bin_star_number(variables, r1, r2):
    return bin_star_distrib(variables, r1, r2) * bin_volume(r1, r2)
def sum_previous_bins(r):
    return r[:-1] + r[1:]

import matplotlib as mpl
import matplotlib.pyplot as plt
import locale
import matplotlib.font_manager as font_manager

locale.setlocale(locale.LC_ALL, '')
plt.rcParams['axes.formatter.use_locale'] = True
mpl.rcParams['text.usetex'] = True
plt.rc('text', usetex=True)
plt.rc('text.latex', preamble=r'\usepackage{amsmath} \usepackage{amssymb}')

font_dir = r"fonts"
for font in font_manager.findSystemFonts(font_dir):
    font_manager.fontManager.addfont(font)
#problem vyřešen conda install -f matplotlib

mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.serif'] = 'CMU Serif, Times New Roman'
mpl.rcParams.update({'font.size': 16})
mpl.rcParams["axes.formatter.use_mathtext"] = True


r = np.linspace(0, variables["virial_radius"], variables["bin_number"],endpoint=True)
np.diff(r)
mid_r = sum_previous_bins(r)/2.
NFW_column = NFW(mid_r, variables["dm_density0"], variables["dm_scale_parameter"])
stars = bin_star_number(variables, r[:-1], r[1:])
NFWstar = NFW_column*stars

I = np.sum(NFWstar)
print(I)

import scipy.integrate as integrate
def GALAXY(variables):
    def integrand(r, rho0, rs, star_density, star_radius):
        return NFW(r, rho0, rs) * star_density * np.exp(-r / star_radius) * 4 * np.pi * r**2

    I = integrate.quad(integrand, 0.01, variables["virial_radius"], args=(
    variables["dm_density0"], variables["dm_scale_parameter"], variables["star_density"], variables["star_radius"]))

    print(I)
    i0, i1 = I

    def DM_mass_integrand(r, rho0, rs):
        return NFW(r, rho0, rs)

    import math


    R_s = variables["dm_scale_parameter"]
    R_max = variables["virial_radius"]
    dark_matter_mass = 4*math.pi*variables["dm_density0"]*R_s**3*(np.log((R_s+R_max)/R_s) -(R_max/(R_max+R_s)))

    return i0, (i0/dark_matter_mass), dark_matter_mass

I, Normed, dm_mass = GALAXY(variables)

print(I, Normed, dm_mass)

axt_color = "blue"
ax_color = "red"
import matplotlib.pyplot as plt
fig, ax = plt.subplots()
axt = ax.twinx()
#ax.bar(mid_r, NFWstar, width=dr, color='b', align='center')
#ax.bar(mid_r, NFWstar*NFW_column/(stars+NFW_column), width=dr, color='r', align='center')
#ax.plot(mid_r, NFWstar*NFW_column/(stars+NFW_column))
#ax.plot(mid_r, NFWstar*stars/(stars+NFW_column))
#ax.plot(mid_r, NFWstar)
ax.plot(mid_r, stars, label = "Početní hustota hvězd",c=ax_color)
axt.plot(mid_r, NFW_column, label = "Hustota $\chi$, NFW model",c=axt_color)
plt.axvline(x = variables["virial_radius"], color = 'b', label = r'Poloměr Galaxie $R^{\circledast}$',c="green")

lines, labels = ax.get_legend_handles_labels()
lines2, labels2 = axt.get_legend_handles_labels()
ax.legend(lines + lines2, labels + labels2, loc="lower left", frameon=False,handlelength=1)
ax.set_xlabel("$r$ [pc]")
ax.set_ylabel("$n_*$ [pc$^{-3}$]", color=ax_color)
axt.set_ylabel(r"$\rho_\chi$ [GeV/pc$^3$]", color=axt_color, rotation=270, labelpad=15)

ax.set_ylim(1e-4, 1e10)
axt.set_ylim(1e50, 1e58)

from matplotlib.ticker import (MultipleLocator, AutoMinorLocator, LogLocator)
ax.xaxis.set_minor_locator(AutoMinorLocator())
ax.yaxis.set_minor_locator(AutoMinorLocator())
axt.yaxis.set_minor_locator(AutoMinorLocator())





# logaritmická osa
from matplotlib import ticker as mticker





plt.yscale("log")
plt.xscale("log")
ax.set_yscale("log")
axt.set_yscale("log")


axt.spines["right"].set_edgecolor(axt_color)
axt.tick_params(axis='y', colors=axt_color,  which='both')
axt.yaxis.label.set_color(axt_color)

axt.spines["left"].set_edgecolor(ax_color)
ax.spines["left"].set_edgecolor(ax_color)
ax.tick_params(axis='y', colors=ax_color,  which='both')
ax.yaxis.label.set_color(ax_color)
# axt.set_xticks([20, 300, 500])
axt.yaxis.set_major_locator(LogLocator(base=10.0, numticks=5))

ax.xaxis.set_minor_locator(mticker.LogLocator(numticks=999, subs="auto"))
ax.yaxis.set_minor_locator(mticker.LogLocator(subs="auto"))
axt.yaxis.set_minor_locator(mticker.LogLocator(numticks=999, subs="auto"))
plt.rcParams["errorbar.capsize"] = 3
# plt.rcParams["figure.figsize"] = [5,4]
fig.tight_layout(rect=[-0.03, -0.05, 1.03, 1.0])
plt.savefig("macroscopic.pdf", dpi=600)
plt.show()