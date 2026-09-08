import multiprocessing
import psutil
import time
import numpy as np
import copy
from simulation import Simulation
import sys
import constants
from starDictionary import stars

def define_kepler_arguments(starType, velocity, factor):
    M = stars[starType]["mass"]
    R = stars[starType]["radius"]
    if velocity > 200:
        a = (2**factor)*2e7 * (540/velocity)**2
    else:
        a = (2**factor)*2e7 *(540/(velocity-200))**2

    args = {
        "values": {
            "step": [None, "s"],
            "size": [int(1e6), "-"],
            "activeSize": [1000, "-"],
            "boxSize": [a, "km"],
            "frameVelocity": [200, "km s^-1"],
            "mass": [M, "kg"],
            "radius": [R, "km"],
            "distributionVelocity": [velocity, "km/s"]
        },
        "save_directory": rf"/results/box_size_test/factor_{int(factor)}/",
    }
    return args

def get_bin_centers(v_max, step):
    halfstep = step / 2
    return np.arange(halfstep, v_max + 1, step, dtype=int)

my_step = 20
v_max = 540
factors = np.array([-4,-3,-2,-1,0,1,2,3,4])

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
    for factor in factors:
        for v_center in velocity_centers:
            print(f"Working on {starKey}, v = {v_center} km/s", end="\r", flush=True)
            my_args = define_kepler_arguments(starKey, velocity=v_center, factor=factor)
            simulation = Simulation(args=my_args, stellarType=stars[starKey], v_max=v_max, v_step=my_step)
            simulation.runSimulation()
            del simulation
            print(f"Completed {starKey}, v = {v_center} km/s ✅")
    print(" ")
    print(f"System {starKey} completed.")
    print(20 * "–")

