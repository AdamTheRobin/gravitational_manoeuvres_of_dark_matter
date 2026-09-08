from defaultPath import to_data as main_path
import defaultPath
import os
import numpy as np
import json
import pandas as pd

Mmax = 47 # 27/47

def get_bin_centers(v_max, step):
    halfstep = step / 2
    return np.arange(halfstep, v_max + 1, step, dtype=int)

def list_immediate_folders(path):
    if not os.path.exists(path):
        raise ValueError(f"The path '{path}' does not exist.")
    entries = os.listdir(path)
    folders = [entry for entry in entries if os.path.isdir(os.path.join(path, entry))]
    return folders

def load_one_folder(path):
    list_velocities = get_bin_centers(defaultPath.vmax, defaultPath.delta)
    N = len(list_velocities)
    histogram = np.zeros((N,Mmax+1), dtype=np.float64)
    velocity_histograms = {}
    velocity_parameters = {}
    import pandas as pd
    for i, GFV in enumerate(list_velocities):
        path_hist  = os.path.join(path, "histograms", f"histogram_GFV{GFV}.txt")
        path_param = os.path.join(path, "outputs", f"parameters_GFV{GFV}.json")
        velocity_histograms[f"i{GFV}"] = pd.read_csv(path_hist, sep="\t")
        with open(path_param, "r", encoding="utf-8") as f:
            velocity_parameters[f"i{GFV}"] = json.load(f)
        velocity_parameters[f"i{GFV}"]["escapers"] = velocity_histograms[f"i{GFV}"]["values"].iloc[-1]
        histogram[i, :] = velocity_histograms[f"i{GFV}"]["values"]#.iloc[:-1]

    return {"histograms"  : histogram,
            "parameters" : velocity_parameters}

def load_full_directory(path):
    folders = list_immediate_folders(path)
    data = {}
    for folder in folders:
        data[folder] = load_one_folder(os.path.join(path, folder))
    return data

if __name__ == "__main__":
    folders = list_immediate_folders(main_path)
    # df = load_one_folder(os.path.join(main_path, "G"))
    df = load_full_directory(main_path)
    print(df)