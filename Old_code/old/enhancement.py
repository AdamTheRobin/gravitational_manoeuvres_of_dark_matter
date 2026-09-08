import numpy as np

import macroscopic
import macroscopic as mc
import load_data
import data_evaluation
import matplotlib
from matplotlib import pyplot as plt
from unit_convert import UnitConvert
import matplotlib.pyplot as plt
from matplotlib import colormaps as cm
from colors import parula_map
from colors import my_map
import matplotlib as mpl
import matplotlib.pyplot as plt
import locale
import matplotlib.font_manager as font_manager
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

print(fig_width, fig_height)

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
mpl.rcParams["axes.formatter.use_mathtext"] = True




loc_variables = {
    "galaxy_lifetime" : 1.361e10 # years
}

from macroscopic import Normed as unit_enhancement
import matplotlib as mpl

params, particles = load_data.load_all()
velocity_distribution = data_evaluation.count_particles(particles=particles, params=params)

values_C = np.append(np.append(velocity_distribution[0], velocity_distribution[1]), velocity_distribution[2])
w_Captured = len(velocity_distribution[2])/len(values_C)
print(w_Captured*100, "% is captured")


l, w, h = params["box_size"]
meters_to_parsec = 3.24078e-17

l = l*meters_to_parsec
w = w*meters_to_parsec
h = h*meters_to_parsec

relative_counts = unit_enhancement*loc_variables["galaxy_lifetime"] / UnitConvert(seconds=params["run_length"])["years"] / params["particle_size"] * l*w*h
values = np.append(velocity_distribution[0], velocity_distribution[1])

print(np.mean(values), np.std(values)/np.sqrt(len(values)))
print("Tohle je hmotnotst temné hmoty: ", macroscopic.dm_mass)

enhanced_values = [v for v in values if v > 0.0]
deaccelerated_values = [v for v in values if v < 0.0]
w_De = len(deaccelerated_values)/len(values_C)
w_En = len(enhanced_values)/len(values_C)
print(w_De * 100, "% is deaccelerated")
print(w_En * 100, "% is enhanced")

print(len(enhanced_values), ", ", len(enhanced_values)/len(values)*100)

fig, ax = plt.subplots()
binwidth = 12.5
bins = np.arange(0,200,binwidth)
n, bins, patches = ax.hist(np.array(enhanced_values)/1000, label="Particles", bins=bins, weights=np.ones_like(enhanced_values) * relative_counts * 100, histtype='bar', cumulative=False) # histtype=u'step'

cm = my_map #cm.get_cmap('viridis')
bin_centers = 0.5 * (bins[:-1] + bins[1:])

# scale values to interval [0,1]
col = bin_centers - min(bin_centers)
col /= max(col)

for c, p in zip(col, patches):
    plt.setp(p, 'facecolor', cm(c))

from matplotlib.ticker import (MultipleLocator, AutoMinorLocator)
plt.xlim([0, 2e2])
ax.xaxis.set_minor_locator(AutoMinorLocator())

#plt.ylim([3e-7, 1e-4])

#plt.yscale("log")
plt.xscale("linear")
plt.yscale("log")
# ax.ticklabel_format(style='sci', axis='x', scilimits=(3,3))

plt.xlabel(r"$\Delta\tilde{v}$ [km/s]")
plt.ylabel(r"$\varepsilon^\circledast(\Delta\tilde{v})$ [\%]")
# extraticks = [3e-7]
# ax.set_yticks(list(ax.get_yticks()) + extraticks)
plt.ylim([1e-8, 1e-5])

mpl.rcParams.update({'font.size': 16})

plt.rcParams["errorbar.capsize"] = 3
mpl.rcParams['figure.dpi'] = 600
fig.tight_layout(rect=[-0.03, -0.05, 1.03, 1.0])
plt.savefig("enhancement.pdf", dpi=600)
plt.show()

print("Celkové obohacení", np.sum(n))
