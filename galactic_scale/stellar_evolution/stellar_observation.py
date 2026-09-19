import numpy as np

total_of_stellar = 400.e9

target_density = {
    # https://www.aanda.org/articles/aa/pdf/2023/06/aa43919-22.pdf
    'O': 5e-7,
    'B': 3.9e-4,
    'A': 6.0e-3,
    'F': 0.031,
    'G': 0.059,
    'K': 0.129,
    'M': 0.725,
}

target_count = {
    'BH': 1e8, # https://www.aanda.org/articles/aa/pdf/2020/06/aa36557-19.pdf
    'NS': 1e9, # https://www.aanda.org/articles/aa/pdf/2010/02/aa12222-09.pdf
    'WD': 11.5e9, # https://iopscience.iop.org/article/10.1088/1742-6596/172/1/012004/pdf
    'BD': 1e11}




target_norm = np.sum(list(target_density.values()))

if target_norm > 1:
    raise ValueError('Target density must be < 1')

N_counts = np.sum(list(target_count.values()))
N_density = total_of_stellar - N_counts

if N_density < 0:
    raise ValueError('Number of stellar objects must be > 0')

stellar_observation = {k : N_density * v / target_norm for k, v in target_density.items()}
stellar_observation.update(target_count)
