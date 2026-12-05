"""Load the single-star histograms and parameters of every stellar class."""
import os
import json

import numpy as np
import pandas as pd

def get_bin_centers(v_max, step):
    halfstep = step / 2
    return np.arange(halfstep, v_max + 1, step, dtype=int)

def list_immediate_folders(path):
    if not os.path.exists(path):
        raise ValueError(f"The path '{path}' does not exist.")
    entries = os.listdir(path)
    folders = [entry for entry in entries if os.path.isdir(os.path.join(path, entry))]
    return folders

def load_one_folder(path, vmax, delta, N_bins_short, N_bins_long):
    list_velocities = get_bin_centers(vmax, delta)
    if len(list_velocities) != N_bins_short:
        raise Exception("The number of velocities is not equal to the number of bins")
    histogram = np.zeros((N_bins_short, N_bins_long), dtype=np.float64)
    velocity_histograms = {}
    velocity_parameters = {}
    for i, GFV in enumerate(list_velocities):
        path_hist  = os.path.join(path, "histograms", f"histogram_GFV{GFV}.txt")
        path_param = os.path.join(path, "outputs", f"parameters_GFV{GFV}.json")
        velocity_histograms[f"i{GFV}"] = pd.read_csv(path_hist, sep="\t")
        with open(path_param, "r", encoding="utf-8") as f:
            velocity_parameters[f"i{GFV}"] = json.load(f)
        # the last output bin [940, inf) counts particles above the highest edge
        velocity_parameters[f"i{GFV}"]["escapers"] = velocity_histograms[f"i{GFV}"]["values"].iloc[-1]
        histogram[i, :] = velocity_histograms[f"i{GFV}"]["values"]

    return {"histograms"  : histogram,
            "parameters" : velocity_parameters}

def load_full_directory(path, vmax, delta, N_bins_short, N_bins_long):
    folders = list_immediate_folders(path)
    data = {}
    for folder in folders:
        data[folder] = load_one_folder(os.path.join(path, folder), vmax, delta, N_bins_short, N_bins_long)
    return data

if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from evaluation_mode import path_to_data
    from manoeuvre_data_loader.data_integrity import check_data_integrity

    integrity = check_data_integrity(path_to_data)
    if not integrity["ok"]:
        raise SystemExit("\n".join(integrity["errors"]))
    v_step = integrity["v_step"]
    N_bins_short = len(get_bin_centers(540, v_step))
    data = load_full_directory(path_to_data, 540, v_step, N_bins_short, integrity["n_edge_pairs"])
    for star, d in data.items():
        print(star, d["histograms"].shape)
