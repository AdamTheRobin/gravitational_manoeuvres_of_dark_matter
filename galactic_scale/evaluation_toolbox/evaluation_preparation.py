# common packages
import numpy as np

# custom packages
from function_caching.caching import cache_function
from manoeuvre_data_loader.newDataLoader import load_full_directory
from manoeuvre_data_loader.data_integrity import check_data_integrity
from evaluation_mode import path_to_data, v_max, CACHE
from evaluation_toolbox.fluxPressure import flux_pressure
from velocity_distributions import distributions_library
from galactic_densities.density_model import compute_interaction_term


def prepare_data_from_parameters(allSystems, parameter_key):
    return {key: [allSystems[key]["parameters"][k][parameter_key] for k in allSystems[key]["parameters"].keys()] for key
            in allSystems.keys()}

def prepare_more_data_from_parameters(allSystems, parameter_keys):
    data = {}
    for key in parameter_keys:
        data[key] = prepare_data_from_parameters(allSystems, key)
    return data

integrity_dict = check_data_integrity(path_to_data)
if not integrity_dict["ok"]:
    raise Exception("Data integrity check failed")
delta = integrity_dict["v_step"]
N_bins_short = integrity_dict["files_per_star"]
if isinstance(N_bins_short, dict):
    raise Exception(f"Number of files for each star is not correct: {N_bins_short}")
N_bins_long = integrity_dict["n_edge_pairs"]
frameVelocity = integrity_dict["frameVelocity"]
velocity_edges = np.array(integrity_dict["edges"][:-1]) # the last element is infinity
velocity_centers = np.array(integrity_dict["edges"][:-1]) + delta/2

testing = True
if testing:
    cached_load_full_directory = cache_function(enabled=lambda: CACHE["evaluation_toolbox"]["load_full_directory"])(load_full_directory)
    all_stellar_systems = cached_load_full_directory(path_to_data, v_max, delta, N_bins_short, N_bins_long)
else:
    all_stellar_systems = load_full_directory(path_to_data)

keys_to_load = ["boxSize", "size", "escapers", "crossing_fraction", "straight_line_fraction"]

prep = prepare_more_data_from_parameters(all_stellar_systems, keys_to_load)

unit_flux = flux_pressure(V=velocity_centers[:N_bins_short], U=frameVelocity)
prep["flow"] = {key : unit_flux*4*(np.array(prep["boxSize"][key], dtype=np.float64)**2)
                    for key in prep["size"].keys()}

work_histograms = {}
for key in all_stellar_systems.keys():
    work_histograms[key] = all_stellar_systems[key]["histograms"]

import velocity_distributions.distributions_library  as dl
import evaluation_mode
vdf_short = dl.get_histogram(evaluation_mode.velocity_distribution, delta, v_esc=v_max)[1]
vdf_long = np.append(vdf_short, np.zeros(N_bins_long-N_bins_short))

if len(vdf_long) == len(velocity_centers):
    print(f"Velocity distribution is ready and of type {evaluation_mode.velocity_distribution}")

densities = compute_interaction_term()
print("Densities ready")

print("Evaluation preparation is complete")