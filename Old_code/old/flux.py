import enhancement as enh
from matplotlib import pyplot as plt
import numpy as np
from colors import my_map as cm
import matplotlib as mpl

font_size = 15
binwidth = 12.5
bin_numbers = 30

values = enh.values/100+100
histogram_edges = np.histogram_bin_edges(values,range=(0,300),bins=bin_numbers)

inch_to_centimetre = 1/2.54
inch_to_pt = 72
document_size_width = 363 # pt
width_to_height_ratio = 4/3
fig_height_pt = document_size_width/width_to_height_ratio
fig_width_pt = document_size_width

fig_width = fig_width_pt/inch_to_pt
fig_height = fig_height_pt/inch_to_pt

weights = []
data_length = len(values)
for i in range(len(histogram_edges)-1):
    values_in_interval = []
    left = histogram_edges[i]
    right = histogram_edges[i+1]
    for v in values:
        if (left < v < right):
            values_in_interval.append(v)
    weights.append(np.mean(values_in_interval))

print(weights)

data, edges = np.histogram(values, bins=bin_numbers,range=(0.,300.)) #weights=(enh.values/100+100)/300)

print(len(data))
print(data)
print(edges)
print(len(edges))
mid_bin = np.diff(edges)/2

color_list = []
for i in np.array(range(len(data)))/len(data):
    color_list.append(cm(i))

fig, ax = plt.subplots()
plottt = ax.bar(edges[:-1],
                data*weights*enh.relative_counts/100*100, # děleno za relativní krát za procenta
                width=edges[1]-edges[0],
                align='edge',
                color=color_list)

from matplotlib.ticker import (MultipleLocator, AutoMinorLocator)
plt.xlim([0, 3e2])
ax.xaxis.set_minor_locator(AutoMinorLocator())

#plt.ylim([3e-7, 1e-4])
#plt.yscale("log")
plt.xscale("linear")
plt.yscale("log")
# ax.ticklabel_format(style='sci', axis='x', scilimits=(3,3))

plt.xlabel(r"$\tilde{v}$ [km/s]")
plt.ylabel(r"$\Phi^\circledast(\tilde{v})$ [\%]")
mpl.rcParams.update({'font.size': font_size})
# extraticks = [3e-7]


# ax.set_yticks(list(ax.get_yticks()) + extraticks)
plt.ylim([1e-8, 1e-5])
#plt.ticklabel_format(axis='both', style='sci')
plt.rcParams["errorbar.capsize"] = 3
# mpl.rcParams['figure.dpi'] = 300
mpl.rcParams.update({'font.size': 16})
fig.tight_layout(rect=[-0.03, -0.05, 1.03, 1.0])
plt.savefig("flux_all.pdf", dpi=600)
plt.show()

plt.clf()
fig, ax = plt.subplots(figsize=(fig_width,fig_height))
plt.yscale("linear")
plt.ticklabel_format(axis='y', style='sci', scilimits=(0,0))


import matplotlib.ticker as mticker



plotttt = ax.bar(edges[:-1],
                data*weights*enh.relative_counts/100*100, # děleno za relativní krát za procenta
                width=edges[1]-edges[0],
                align='edge',
                color=color_list)# print("Celkové obohacení", np.sum(n))
ax.set_ylim([0.5e-6,0.9e-6])
#plt.yscale("log")
ax.set_xlim([100, 3e2])
plt.xlabel(r"$\tilde{v}$ [km/s]")
plt.ylabel(r"$\Phi^\circledast(\tilde{v})$ [\%]")

from matplotlib.ticker import FuncFormatter

# Povolení LaTeX formátování
plt.rcParams['text.usetex'] = True

# Funkce pro formátování vědeckého zápisu
"""
def scientific_formatter(x, pos):
    # Rozdělení čísla na mantisu a exponent
    mantissa, exp = f'{x:.1e}'.split('e')
    # Vytvoření řetězce s · místo x
    return r'${} \cdot 10^{{{}}}$'.format(mantissa, int(exp))

ax.yaxis.set_major_formatter(FuncFormatter(scientific_formatter))
"""

from matplotlib.ticker import ScalarFormatter
class MyScalarFormatter(ScalarFormatter):
    def get_offset(self):
        if len(self.locs) == 0:
            return ''
        if self.orderOfMagnitude or self.offset:
            offsetStr = ''
            sciNotStr = ''
            if self.offset:
                offsetStr = self.format_data(self.offset)
                if self.offset > 0:
                    offsetStr = '+' + offsetStr
            if self.orderOfMagnitude:
                if self._usetex or self._useMathText:
                    sciNotStr = self.format_data(10 ** self.orderOfMagnitude)
                else:
                    sciNotStr = '1e%d' % self.orderOfMagnitude
            if self._useMathText or self._usetex:
                if sciNotStr != '':
                    # only relevant change
                    sciNotStr = r'\cdot\mathdefault{%s}' % sciNotStr
                s = fr'${sciNotStr}\mathdefault{{{offsetStr}}}$'
            else:
                s = ''.join((sciNotStr, offsetStr))
            return self.fix_minus(s)
        return ''

ax.yaxis.set_major_formatter(MyScalarFormatter())
mpl.rcParams.update({'font.size': 16})
fig.tight_layout(rect=[-0.03, -0.05, 1.03, 1.0])
plt.savefig("flux_acc.pdf", dpi=600)
plt.show()
