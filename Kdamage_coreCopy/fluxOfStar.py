import multiprocessing
import psutil
import time
import numpy as np
import copy
from simulation import Simulation
import sys
import constants
from starDictionary import stars

def define_kepler_arguments(starType, velocity):
    M = stars[starType]["mass"]
    R = stars[starType]["radius"]
    a = 5e6 * np.sqrt(M / stars['G']["mass"])

    args = {
        "values": {
            "step": [None, "s"],
            "size": [int(1e5), "-"],
            "activeSize": [1000, "-"],
            "boxSize": [a, "km"],
            "frameVelocity": [200, "km s^-1"],
            "mass": [M, "kg"],
            "radius": [R, "km"],
            "distributionVelocity": [velocity, "km/s"]
        },
        "saveOptions": {
            "defaultDirectory": rf"../simulation_results/kepler_vs_integrator_densely/kepler/bin{int(velocity)}/",
            "subDirectory": "",
            "saveSimulationHere": True
        },
    }
    return args

def get_bin_centers(v_max, step):
    halfstep = step / 2
    return np.arange(halfstep, v_max + 1, step, dtype=int)

my_step = 20
v_max = constants.const["DM"]["v_esc"]["km s^-1"]


if __name__ == "__main__":
    starKey = "G"
    print("All systems are loading...")
    print(20 * "–")
    print("Dictionary of parameters of star")
    print(stars)
    print(20 * "–")
    print("Step is set to: ", my_step)
    print("Velocity is set to: ", v_max)
    print("All simulation bins are:", get_bin_centers(v_max, my_step))
    velocity_centers = get_bin_centers(v_max, my_step)
    print(20*"–")
    print(f"Starting simulations for star type: {starKey}")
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
        print(f"Working on {starKey}, v = {v_center} km/s", end="\r", flush=True)
        my_args = define_kepler_arguments(starKey, velocity=v_center)
        simulation = Simulation(args=my_args, stellarType=stars[starKey], v_max=v_max, v_step=my_step)
        simulation.runSimulation()
        del simulation
        print(f"Completed {starKey}, v = {v_center} km/s ✅")
    print(" ")
    print(f"System {starKey} completed.")
    print(20 * "–")

