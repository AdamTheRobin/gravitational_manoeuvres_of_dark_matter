import matplotlib.pyplot as plt
import windrose
import numpy as np

ws0 = np.random.random(500) * 6
ws1 = np.random.random(500) * 9
wd = np.random.random(500) * 360
bins = [0, 2, 4, 6, 8]

fig, (wa0, wa1) = plt.subplots(ncols=2, figsize=(9, 5),
                               subplot_kw={'projection': 'windrose'})

wa0.bar(wd, ws0, normed=True, opening=0.8, edgecolor='white', bins=bins)
wa1.bar(wd, ws1, normed=True, opening=0.8, edgecolor='white', bins=bins)
wa0.legend()
wa1.legend()

plt.tight_layout()
plt.show()