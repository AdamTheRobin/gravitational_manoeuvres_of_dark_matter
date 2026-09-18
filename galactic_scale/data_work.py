# common packages
import numpy as np

# custom packages
from function_caching.caching import cache_function
from manoeuvre_data_loader.newDataLoader import load_full_directory
from manoeuvre_data_loader.data_integrity import check_data_integrity
from evalutation_mode import path_to_data, v_max
from fluxPressure import flux_pressure

def prepare_data_from_parameters(allSystems, parameter_key):
    return {key: [allSystems[key]["parameters"][k][parameter_key] for k in allSystems[key]["parameters"].keys()] for key
            in allSystems.keys()}

def prepare_more_data_from_parameters(allSystems, parameter_keys):
    data = {}
    for key in parameter_keys:
        data[key] = prepare_data_from_parameters(allSystems, key)
    return data

def multiply_by_short(histogram_dict: dict, parameters, param_key):
    for key in all_stellar_systems.keys():
        # histogram_dict[key] is (N_bins_short, N_bins_long); parameters[param_key][key] is
        # one value per input-velocity row (N_bins_short,) -- reshape to a column vector
        # so it broadcasts against axis 0 (rows), not the last axis (columns).
        per_row = np.asarray(parameters[param_key][key], dtype=np.float64)[:, None]
        histogram_dict[key] = histogram_dict[key] * per_row

def divide_by_short(histogram_dict: dict, parameters, param_key):
    for key in all_stellar_systems.keys():
        per_row = np.asarray(parameters[param_key][key], dtype=np.float64)[:, None]
        histogram_dict[key] = histogram_dict[key] / per_row

def multiply_by_scalar(histogram_dict: dict, scalar):
    for key in all_stellar_systems.keys():
        histogram_dict[key] = histogram_dict[key] * scalar

def divide_by_scalar(histogram_dict: dict, scalar):
    for key in all_stellar_systems.keys():
        histogram_dict[key] = histogram_dict[key] / scalar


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
    cached_load_full_directory = cache_function()(load_full_directory)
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

### Normalisation
divide_by_short(work_histograms, prep, "size")  # to normalise to 1
divide_by_scalar(work_histograms, delta)                  # to make a density

### Flux
multiply_by_short(work_histograms, prep, "flow")




