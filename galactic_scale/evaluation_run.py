import evaluation_toolbox as et
from evaluation_toolbox.evaluation_functions import *
from evaluation_toolbox.evaluation_preparation import prep, work_histograms, delta, integrity_dict, vdf_long, vdf_short, N_bins_short, N_bins_long, densities
from galactic_densities.density_model import compute_interaction_term

### Normalisation
divide_by_short(work_histograms, prep, "size")  # to normalise to 1
divide_by_scalar(work_histograms, delta)                  # to make a density
print("Normalisation done")

### Flux
multiply_by_short(work_histograms, prep, "flow")
print("Flux done")

### Velocity distribution
multiply_by_short(work_histograms, vdf_short)
print("Distribution done")

### Stellar densities
multiply_by_scalar(work_histograms, densities["interaction"])
print("Denstities done")