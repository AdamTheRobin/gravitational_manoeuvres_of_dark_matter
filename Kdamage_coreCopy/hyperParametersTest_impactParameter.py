import multiprocessing
import psutil
import time
import numpy as np
import copy
from simulation import Simulation
import sys
import constants
from starDictionary import stars

def define_kepler_arguments(starType, velocity, name_suffix=""):
    M = stars[starType]["mass"]
    R = stars[starType]["radius"]
    if velocity > 200:
        a = 2e7 * (540. ** 2) / velocity ** 2
    else:
        a = 2.7 * (540/(velocity-400))**2

    args = {
        "values": {
            "step": [None, "s"],
            "size": [100, "-"],
            "activeSize": [10000, "-"],
            "boxSize": [a, "km"],
            "frameVelocity": [200, "km s^-1"],
            "mass": [M, "kg"],
            "radius": [R, "km"],
            "distributionVelocity": [velocity, "km/s"]
        },
        "saveOptions": {
            "defaultDirectory": rf"../simulation_results/hyperparameters/do_not_care/",
            "subDirectory": "",
            "saveSimulationHere": True
        },
        "test": True,
        "test_type": "impact_parameter",
        "test_dict": {"impact_parameter": {
            "slice": "bottom",
            "params": [  # "plot_creation",
                # "plot_2D_in_trajectories",
                # "plot_3D_trajectories",
            ]
        }
        }
    }
    return args

def get_bin_centers(v_max, step):
    halfstep = step / 2
    return np.arange(halfstep, v_max + 1, step, dtype=int)

my_step = 20
v_max = 540

#a_factors = np.logspace(0, 11, 12, endpoint=True, base=10)
velocity_centers = np.arange(v_max//my_step)*my_step+10

if __name__ == "__main__":
    star_key = "G"
    print("All systems are loading...")
    print(20 * "–")

    print("Step is set to: ", my_step)
    print("Velocity is set to: ", v_max)
    print("All simulation bins are:", get_bin_centers(v_max, my_step))
    # velocity_centers = get_bin_centers(v_max, my_step)
    print(20*"–")
    for v_center in velocity_centers:
        for slice in ["bottom", "on_down", "diagonal"]:
            for type, scale in zip(["plot_3D_trajectories", "distribution"], ["linear", "log"]):
                my_args = define_kepler_arguments(star_key, velocity=v_center)
                if type == "plot_3D_trajectories":
                    my_args["values"]["size"][0] = 20
                my_args["test_dict"]["impact_parameter"]["slice"] = slice
                my_args["test_dict"]["impact_parameter"]["params"] = type
                my_args["test_dict"]["impact_parameter"]["scale"] = scale
                simulation = Simulation(args=my_args, stellarType=stars[star_key], v_max=v_max, v_step=my_step)
                simulation.runSimulation()
                del simulation
        print(f"Completed {star_key}, v = {v_center} km/s ✅")
    print(" ")
    print(f"System {star_key} completed.")
    print(20 * "–")
    print("All simulations completed.")

