import evaluation_mode
import evaluation_toolbox as et
import stellar_evolution
from evaluation_toolbox.evaluation_functions import *
from evaluation_toolbox.evaluation_preparation import prep, work_histograms, delta, integrity_dict, vdf_long, vdf_short, N_bins_short, N_bins_long, densities
from galactic_densities.density_model import compute_interaction_term
from stellar_evolution import mean_stellar_count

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

print(mean_stellar_count.mean_stellar_count["stellar_observation"]["stellar_observation"].keys())

### Stellar numbers
multiply_by_scalar(work_histograms, mean_stellar_count.mean_stellar_count["mean_counts"])
multiply_by_scalar(work_histograms, mean_stellar_count.mean_stellar_count["stellar_observation"]["stellar_observation"])
print("Mean stellar count done")

### Put to the correct units
multiply_by_scalar(work_histograms, 3.40368e-41)
print("Correct units applied")

### Effect over galactic time
multiply_by_scalar(work_histograms, evaluation_mode.galactic_time)
multiply_by_scalar(work_histograms, 365.25 * 24 * 3600)
print("Galactic time done")

### Transport matrices are prepaired
sum_axes = sum_over_both_axes(work_histograms)
