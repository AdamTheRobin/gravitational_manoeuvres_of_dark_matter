import multiprocessing
import psutil
import time
import numpy as np
import copy
from simulation import Simulation
import sys
import constants
from starDictionary import stars

def define_kepler_arguments(starType, velocity, a_factor, name_suffix=""):
    M = stars[starType]["mass"]
    R = stars[starType]["radius"]
    a = 7e10 * a_factor

    args = {
        "values": {
            "step": [None, "s"],
            "size": [2_000_000_000, "-"],
            "activeSize": [10000, "-"],
            "boxSize": [a, "km"],
            "frameVelocity": [200, "km s^-1"],
            "mass": [M, "kg"],
            "radius": [R, "km"],
            "distributionVelocity": [velocity, "km/s"]
        },
        "saveOptions": {
            "defaultDirectory": rf"/home/adamcervenka/results/{}",
            "subDirectory": "",
            "saveSimulationHere": True
        },
    }
    return args

def get_bin_centers(v_max, step):
    halfstep = step / 2
    return np.arange(halfstep, v_max + 1, step, dtype=int)

my_step = 20
v_max = 540

#a_factors = np.logspace(0, 11, 12, endpoint=True, base=10)
a_factors =np.array([-4, -3, -3, -1, 0, 1, 2, 3, 4]) #, 3.2, 6.4, 12# .8, 25.6, 51.2, 102.4]
a_factors = 2**a_factors
print(a_factors)

if __name__ == "__main__":
    star_key = "G"
    print("All systems are loading...")
    print(20 * "–")

    print("Step is set to: ", my_step)
    print("Velocity is set to: ", v_max)
    print("All simulation bins are:", get_bin_centers(v_max, my_step))
    # velocity_centers = get_bin_centers(v_max, my_step)
    velocity_centers = [200]
    print(20*"–")
    for a_factor_for in a_factors:
        print(f"Starting simulations for factor: {a_factor_for}")
        import os

        os.makedirs(r"home/adamcervenka/results", exist_ok=True)
        folders = [
            r"/home/adamcervenka/results/in_parameters",
            r"/home/adamcervenka/results/out_parameters",
            r"/home/adamcervenka/results/histograms"
        ]

        for folder in folders:
            os.makedirs(folder, exist_ok=True)

        for v_center in velocity_centers:
            print(f"Working on {a_factor_for}, v = {v_center} km/s", end="\r", flush=True)
            suffix = f"_a7e{a_factor_for:.2e}+10km"
            my_args = define_kepler_arguments(star_key, velocity=v_center, a_factor=a_factor_for, name_suffix=suffix)
            simulation = Simulation(args=my_args, stellarType=stars[star_key], v_max=v_max, v_step=my_step)
            simulation.runSimulation()
            del simulation
            print(f"Completed {star_key}, v = {v_center} km/s ✅")
        print(" ")
        print(f"System {star_key} completed.")
        print(20 * "–")
    print("All simulations completed.")

