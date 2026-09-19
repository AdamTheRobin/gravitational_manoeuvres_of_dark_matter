import numpy as np

def multiply_by_short(histogram_dict: dict, parameters, param_key = False):
    if param_key:
        for key in histogram_dict.keys():
            # histogram_dict[key] is (N_bins_short, N_bins_long); parameters[param_key][key] is
            # one value per input-velocity row (N_bins_short,) -- reshape to a column vector
            # so it broadcasts against axis 0 (rows), not the last axis (columns).
            per_row = np.asarray(parameters[param_key][key], dtype=np.float64)[:, None]
            histogram_dict[key] = histogram_dict[key] * per_row
    else:
        for key in histogram_dict.keys():
            # histogram_dict[key] is (N_bins_short, N_bins_long); parameters[param_key][key] is
            # one value per input-velocity row (N_bins_short,) -- reshape to a column vector
            # so it broadcasts against axis 0 (rows), not the last axis (columns).
            per_row = parameters[:, None]
            histogram_dict[key] = histogram_dict[key] * per_row

def divide_by_short(histogram_dict: dict, parameters, param_key):
    for key in histogram_dict.keys():
        per_row = np.asarray(parameters[param_key][key], dtype=np.float64)[:, None]
        histogram_dict[key] = histogram_dict[key] / per_row

def multiply_by_scalar(histogram_dict: dict, scalar):
    if not isinstance(scalar, dict):
        for key in histogram_dict.keys():
            histogram_dict[key] = histogram_dict[key] * scalar
    else:
        for key in histogram_dict.keys():
            histogram_dict[key] = histogram_dict[key] * scalar[key]

def divide_by_scalar(histogram_dict: dict, scalar):
    for key in histogram_dict.keys():
        histogram_dict[key] = histogram_dict[key] / scalar

def sum_over_both_axes(histogram_dict):
    sum_dictionary = {}
    for key in histogram_dict.keys():
        sum_dictionary[key] = {}
        for axis in [0,1]:
            sum_dictionary[key][axis] = np.sum(histogram_dict[key], axis=axis)
    return sum_dictionary
