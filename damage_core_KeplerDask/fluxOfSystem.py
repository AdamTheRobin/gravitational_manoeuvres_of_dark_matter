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
    M_ref = stars["G"]["mass"]
    M = stars[starType]["mass"]
    R = stars[starType]["radius"]
    L_ref = 4e7
    u_perp_ref = 540
    U = 200

    # Samotný výpočet pomocí rovnice
    a = L_ref * ((u_perp_ref / (np.abs(velocity - U) + U)) ** 2) * (M / M_ref)

    args = {
        "values": {
            "step": [None, "s"],
            "size": [int(1e9), "-"],
            "activeSize": [1000, "-"],
            "boxSize": [a, "km"],
            "frameVelocity": [200, "km s^-1"],
            "mass": [M, "kg"],
            "radius": [R, "km"],
            "distributionVelocity": [velocity, "km/s"]
        },
        "save_directory": rf"/results/full_run/{starType}/",
    }
    return args

def get_bin_centers(v_max, step):
    halfstep = step / 2
    return np.arange(halfstep, v_max + 1, step, dtype=int)

my_step = 20
v_max = 540
    # constants.const["DM"]["v_esc"]["km s^-1"]


if __name__ == "__main__":
    starKeys = list(stars.keys())
    print("All systems are loading...")
    print(20 * "–")
    print("List of stars to simulate: ", starKeys)
    print(20 * "–")
    print("Dictionary of parameters of stars")
    print(stars)
    print(20 * "–")
    print("Step is set to: ", my_step)
    print("Velocity is set to: ", v_max)
    print("All simulation bins are:", get_bin_centers(v_max, my_step))
    velocity_centers = get_bin_centers(v_max, my_step)
    print(20*"–")
    for starKey in starKeys:
        print(f"Starting simulations for star type: {starKey}")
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
    print("All simulations completed.")


