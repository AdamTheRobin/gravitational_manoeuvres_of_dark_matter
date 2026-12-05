"""Construct the Galactic transition matrix from the single-star simulations.

    cd galactic_scale && python evaluation_run.py

Writes result_database.pkl next to this file (see evaluation_mode.result_path).
"""
import os
import pickle

import numpy as np

import evaluation_mode
from stellar_evolution.stellar_lifetime import turnoff_mass
from evaluation_toolbox.evaluation_functions import (
    multiply_by_short, divide_by_short, multiply_by_scalar, divide_by_scalar, sum_over_both_axes,
    remove_equal_indeces, make_equal_size, compute_difference_between, compute_dict_sum)
from evaluation_toolbox.evaluation_preparation import (
    prep, work_histograms, delta, integrity_dict, vdf_long, vdf_short, N_bins_short, densities)
from stellar_evolution import mean_stellar_count
from velocity_distributions import distributions_library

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
print("Densities done")


### Stellar numbers
multiply_by_scalar(work_histograms, mean_stellar_count.mean_stellar_count["mean_counts"])
multiply_by_scalar(work_histograms, mean_stellar_count.mean_stellar_count["stellar_observation"]["stellar_observation"])
print("Mean stellar count done")

### Put to the correct units
multiply_by_scalar(work_histograms, 3.40368e-41)   # pc^-3 -> km^-3 (1 pc = 3.0857e13 km)
print("Correct units applied")

### Effect over galactic time
multiply_by_scalar(work_histograms, evaluation_mode.galactic_time)
multiply_by_scalar(work_histograms, 365.25 * 24 * 3600) # Julian year, IAU Style Manual (Wilkins 1989), Sect. 5.15
multiply_by_scalar(work_histograms, 1.e9)        # billions of years
print("Galactic time done")

### Transport matrices are prepared
remove_equal_indeces(work_histograms)
multiply_by_scalar(work_histograms, delta)
sum_axes = sum_over_both_axes(work_histograms)
make_equal_size(sum_axes)
total_transport_matrix = compute_dict_sum(work_histograms)

# by convention short is for incoming and long for outcoming
individual_changes_in_vdf = compute_difference_between(sum_axes, "long", "short")
change_in_vdf = compute_dict_sum(individual_changes_in_vdf)

# prepare percentages
individual_percentage = {}
total_change = np.linalg.norm(change_in_vdf, ord=1)/2
for key in individual_changes_in_vdf.keys():
    individual_percentage[key] = np.linalg.norm(individual_changes_in_vdf[key], ord=1) / total_change

transition_full = total_transport_matrix / vdf_short[:, None]   # (short, long)

# --- full: all bins (short + long); rows of the bins above v_max are zero (f = 0 there)
n_full = transition_full.shape[1]
transition = np.zeros((n_full, n_full), dtype=float)
transition[:N_bins_short, :] = transition_full
change_operator_full = transition.T - np.diag(transition.sum(axis=1))     # transport matrix - diag(row sums)
operator_full = np.identity(n_full) + change_operator_full                # id + transport matrix - diag(row sums)
change_from_operator_full = change_operator_full @ vdf_long   # operator on the density f -> change of the density

new_distribution = operator_full @ vdf_long

print(np.linalg.norm(new_distribution*delta, ord=1))

# --- reduced: everything is summed in the full format first, then trimmed to the short bins
change_operator_reduced = change_operator_full[:N_bins_short, :N_bins_short]
operator_reduced = np.identity(N_bins_short) + change_operator_reduced
change_from_operator_reduced = change_operator_reduced @ vdf_short

print(operator_full.shape, operator_reduced.shape)
# change_in_vdf is the change of the DENSITY f; T is dimensionless, so T @ f is directly comparable
print("full    vs change_in_vdf, max abs diff:", np.abs(change_from_operator_full - change_in_vdf).max())
print("reduced vs change_in_vdf, max abs diff:", np.abs(change_from_operator_reduced - change_in_vdf[:N_bins_short]).max())

curve_v, curve_f = distributions_library.get_histogram(
    evaluation_mode.velocity_distribution, evaluation_mode.v_max / 1000, v_esc=evaluation_mode.v_max)

result_database = {
    "stellar_evolution" : mean_stellar_count.mean_stellar_count,   # the dict, not the module (modules cannot be pickled)
    "velocity_distribution" : {
        "name" : evaluation_mode.velocity_distribution,
        "long" : vdf_long,
        "short" : vdf_short,
        # smooth curve of the same distribution for plots (fine bins -> density per km/s)
        "curve" : {"v" : curve_v, "f" : curve_f},
    },
    "total_transport_matrix" : total_transport_matrix,
    "sum_in_direction": sum_axes,
    "densities" : densities,
    "integrity" : integrity_dict,
    "transport_matrix" : work_histograms,
    "change_in_vdf" : {
        "total" : change_in_vdf,
        "individual" : individual_changes_in_vdf,
        "percentual" : {
            "total" : individual_percentage,
            "individual_percentage" : {key: np.abs(change) / np.abs(change_in_vdf) for key, change in individual_changes_in_vdf.items()},
        }
    },
    "operator" : {
        "full": operator_full,
        "reduced": operator_reduced
    },
    "pertubation" : {
        "full": change_operator_full,
        "reduced": change_operator_reduced
    },
    "additional" : {
        "turnoff_mass" : turnoff_mass,
        "density_cut_error_mass" : densities["outer_stellar_mass"],
        "density_cut_error_fraction" : densities["outer_stellar_fraction"]
    }
}

result_path = evaluation_mode.result_path
with open(result_path, "wb") as result_file:
    pickle.dump(result_database, result_file)
print(f"Results saved to {result_path}")
