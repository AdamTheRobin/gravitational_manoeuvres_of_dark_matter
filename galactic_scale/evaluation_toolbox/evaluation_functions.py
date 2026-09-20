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
            if not isinstance(histogram_dict[key], dict):
                histogram_dict[key] = histogram_dict[key] * scalar
            else:
                multiply_by_scalar(histogram_dict[key], scalar)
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
        for axis, sub_key in zip([0,1], ["long", "short"]):
            sum_dictionary[key][sub_key] = np.sum(histogram_dict[key], axis=axis)
    return sum_dictionary

def remove_equal_indeces(histogram_dict):
    for key in histogram_dict.keys():
        np.fill_diagonal(histogram_dict[key], 0)

def make_equal_size(vector_dict):
    for key in vector_dict.keys():
        all_keys = vector_dict[key].keys()
        longest_key = 0
        for sub_key in all_keys:
            if len(vector_dict[key][sub_key]) > longest_key:
                longest_key = len(vector_dict[key][sub_key])
        for sub_key in all_keys:
            if len(vector_dict[key][sub_key]) < longest_key:
                vector_dict[key][sub_key] = np.append(vector_dict[key][sub_key], np.zeros(longest_key - len(vector_dict[key][sub_key])))

def compute_difference_between(vector_dict, key_minuend, key_subtrahend):
    difference_vector = {}
    for key in vector_dict.keys():
        difference_vector[key] = vector_dict[key][key_minuend] - vector_dict[key][key_subtrahend]
    return difference_vector

def compute_dict_sum(vector_dict):
    keys = list(vector_dict.keys())
    if len(keys) == 0:
        raise Exception("No keys found")
    sum_vector = np.zeros_like(vector_dict[keys[0]])
    for key in keys:
        sum_vector += vector_dict[key]
    return sum_vector

def make_square(matrix):
    n, m = matrix.shape
    k = min(n, m)
    square_matrix = np.zeros((k, k), dtype=matrix.dtype)
    square_matrix = matrix[:k,:k]
    return square_matrix