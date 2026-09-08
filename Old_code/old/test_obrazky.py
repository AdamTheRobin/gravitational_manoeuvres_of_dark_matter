import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, ScalarFormatter

# Generování náhodných dat
x = np.linspace(1e6, 1e7, 100)
y = np.exp(x / 1e6)

# Vytvoření grafu
fig, ax = plt.subplots()
ax.plot(x, y)

# Povolit použití LaTeX pro formátování
plt.rcParams['text.usetex'] = True

# Definování formátovací funkce
def scientific_formatter(x, pos):
    if x == 0:
        return "0"
    exponent = int(np.floor(np.log10(np.abs(x))))
    coefficient = x / 10**exponent
    return r'${:.1f} \cdot 10^{{{}}}$'.format(coefficient, exponent)

# Použití vlastní funkce formátování pro osy
ax.xaxis.set_major_formatter(FuncFormatter(scientific_formatter))
ax.yaxis.set_major_formatter(FuncFormatter(scientific_formatter))

# Přidání offset textu na obě osy
ax.xaxis.get_offset_text().set_visible(False)
ax.yaxis.get_offset_text().set_visible(False)

# Přidání gridu pro lepší čitelnost
ax.grid(True)

plt.show()
