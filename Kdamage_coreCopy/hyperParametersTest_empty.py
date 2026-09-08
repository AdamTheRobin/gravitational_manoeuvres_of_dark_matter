import multiprocessing
import psutil
import time
import numpy as np
import copy
from simulation import Simulation
import sys
import constants
from starDictionary import stars

def define_kepler_arguments(starType, velocity, frameVelocity, name_suffix=""):
    M = stars[starType]["mass"]
    R = stars[starType]["radius"]
    a = 5e6 * np.sqrt(M / stars['G']["mass"])

    args = {
        "values": {
            "step": [None, "s"],
            "size": [int(1e6), "-"],
            "activeSize": [1000, "-"],
            "boxSize": [a, "km"],
            "frameVelocity": [frameVelocity, "km s^-1"],
            "mass": [1e-12, "kg"],
            "radius": [1e-12, "km"],
            "distributionVelocity": [velocity, "km/s"]
        },
        "saveOptions": {
            "defaultDirectory": rf"../simulation_results/hyperparameters/boxVelocity_test/{starType}{name_suffix}/bin{int(velocity)}/",
            "subDirectory": "",
            "saveSimulationHere": True
        },
    }
    return args

def get_bin_centers(v_max, step):
    halfstep = step / 2
    return np.arange(halfstep,
                     v_max + 1,
                     step,
                     dtype=int)

my_step = 4
v_max = constants.const["DM"]["v_esc"]["km s^-1"]

velocity_factors = [0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200]


if __name__ == "__main__":
    star_key = "G"
    print("All systems are loading...")
    print(20 * "–")

    print("Step is set to: ", my_step)
    print("Velocity is set to: ", v_max)
    print("All simulation bins are:", get_bin_centers(v_max, my_step))
    velocity_centers = get_bin_centers(v_max, my_step)
    print(20*"–")
    for velocity_factor_for in velocity_factors:
        for v_center in velocity_centers:
            print(f"Working on {velocity_factor_for}, v = {v_center} km/s",
                  end="\r",
                  flush=True)
            suffix = f"_V{int(velocity_factor_for)}pct"
            my_args = define_kepler_arguments(star_key,
                                              velocity=v_center,
                                              frameVelocity=velocity_factor_for,
                                              name_suffix=suffix)
            simulation = Simulation(args=my_args,
                                    stellarType=stars[star_key],
                                    v_max=v_max,
                                    v_step=my_step)
            simulation.runSimulation()
            del simulation
            print(f"Completed {star_key}, v = {v_center} km/s ✅")
        print(" ")
        print(f"System {star_key} completed.")
        print(20 * "–")
    print("All simulations completed.")

