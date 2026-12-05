import numpy as np

total_of_stellar = 400.e9   # upper end of 100-400 bn (Schrimpf 2025, Encyclopedia of Astrophysics, arXiv:2410.11455)

target_density = {
    # fractions of main-sequence stars in the solar neighbourhood, applied to the whole Galaxy
    # E. Mamajek, memo_star_dens (https://www.pas.rochester.edu/~emamajek/memo_star_dens.html), archived 2026-10-06
    'O': 5e-7,
    'B': 3.9e-4,
    'A': 6.0e-3,
    'F': 0.031,
    'G': 0.059,
    'K': 0.129,
    'M': 0.725,
}

target_count = {
    'BH': 1.2e8,   # isolated BHs; Olejak et al. (2020), A&A 638, A94
    'NS': 1e9,     # Sartore et al. (2010), A&A 510, A23 (1e8-1e9)
    'WD': 11.5e9,  # Napiwotzki (2009), JPCS 172, 012004, Tab. 2: 2.0 + 3.9 + 5.6 bn
    'BD': 1e11,    # Muzic et al. (2017), MNRAS 471, 3699: 25-100 bn (upper end); Perryman (2011): BD ~2x MS stars
}


target_norm = np.sum(list(target_density.values()))

if target_norm > 1:
    raise ValueError('Target density must be < 1')

N_counts = np.sum(list(target_count.values()))
N_density = total_of_stellar - N_counts

if N_density < 0:
    raise ValueError('Number of stellar objects must be > 0')

stellar_observation = {k : N_density * v / target_norm for k, v in target_density.items()}
stellar_observation.update(target_count)
