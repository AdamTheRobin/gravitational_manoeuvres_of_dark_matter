import multiprocessing
import psutil
import time
import numpy as np
import copy
from simulation import Simulation
import sys
import constants
from starDictionary import stars

def define_kepler_arguments(starType, velocity, rho_factor, name_suffix=""):
    M = stars[starType]["mass"]
    R = stars[starType]["radius"]
    a = 5e6 * np.sqrt(M / stars['G']["mass"])

    args = {
        "values": {
            "step": [None, "s"],
            "size": [int(1e6), "-"],
            "activeSize": [int(1000*rho_factor), "-"],
            "boxSize": [a, "km"],
            "frameVelocity": [200, "km s^-1"],
            "mass": [M, "kg"],
            "radius": [R, "km"],
            "distributionVelocity": [velocity, "km/s"]
        },
        "saveOptions": {
            "defaultDirectory": rf"../simulation_results/hyperparameters/density_test/{starType}{name_suffix}/bin{int(velocity)}/",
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

rho_factors = [0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 5, 10.0]


if __name__ == "__main__":
    star_key = "G"
    print("All systems are loading...")
    print(20 * "–")

    print("Step is set to: ", my_step)
    print("Velocity is set to: ", v_max)
    print("All simulation bins are:", get_bin_centers(v_max, my_step))
    velocity_centers = get_bin_centers(v_max, my_step)
    print(20*"–")
    for rho_factor_for in rho_factors:
        print(f"Starting simulations for factor: {rho_factor_for}")
        for v_center in velocity_centers:
            print(f"Working on {rho_factor_for}, v = {v_center} km/s",
                  end="\r",
                  flush=True)
            suffix = f"_n{int(rho_factor_for*100)}pct"
            my_args = define_kepler_arguments(star_key,
                                              velocity=v_center,
                                              rho_factor=rho_factor_for,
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

