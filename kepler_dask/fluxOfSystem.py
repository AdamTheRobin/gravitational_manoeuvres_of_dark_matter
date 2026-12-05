"""Production run: all stellar classes and input-velocity bins.

    python kepler_dask/fluxOfSystem.py [output_dir]

Output goes to <repo>/manoeuvring_results/<star>/, which is where galactic_scale reads it.
Bins whose output already exists are skipped, so an interrupted run can be restarted.
"""
import os
import sys

import numpy as np

from simulation import Simulation
from starDictionary import stars

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_ROOT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(REPO_ROOT, "manoeuvring_results")


def define_kepler_arguments(starType, velocity):
    M_ref = stars["G"]["mass"]
    M = stars[starType]["mass"]
    R = stars[starType]["radius"]
    L_ref = 4e7
    u_perp_ref = 540
    U = 200

    # half-length of the box, L = L_ref (u_ref / (|v - U| + U))^2 (M / M_ref)
    a = L_ref * ((u_perp_ref / (np.abs(velocity - U) + U)) ** 2) * (M / M_ref)

    args = {
        "values": {
            "size": [int(1e9), "-"],
            "boxSize": [a, "km"],
            "frameVelocity": [U, "km s^-1"],
            "mass": [M, "kg"],
            "radius": [R, "km"],
            "distributionVelocity": [velocity, "km/s"]
        },
        "save_directory": os.path.join(OUTPUT_ROOT, starType),
    }
    return args


def get_bin_centers(v_max, step):
    halfstep = step / 2
    return np.arange(halfstep, v_max + 1, step, dtype=int)


my_step = 20
v_max = 540     # input bins up to the Galactic escape speed, v_esc ~ 544 km/s (Smith et al. 2007)


if __name__ == "__main__":
    starKeys = list(stars.keys())
    print("Stars to simulate: ", starKeys)
    print("Output directory: ", OUTPUT_ROOT)
    print("Bin width: ", my_step, "km/s, bins up to", v_max, "km/s")
    velocity_centers = get_bin_centers(v_max, my_step)
    print("Bin centres:", velocity_centers)
    print(20 * "–")
    for starKey in starKeys:
        print(f"Starting simulations for star type: {starKey}")
        for v_center in velocity_centers:
            done = os.path.join(OUTPUT_ROOT, starKey, "histograms", f"histogram_GFV{int(v_center)}.txt")
            if os.path.exists(done):
                print(f"Skipping {starKey}, v = {v_center} km/s (output exists)")
                continue
            print(f"Working on {starKey}, v = {v_center} km/s", end="\r", flush=True)
            my_args = define_kepler_arguments(starKey, velocity=v_center)
            simulation = Simulation(args=my_args, stellarType=stars[starKey], v_max=v_max, v_step=my_step)
            simulation.runSimulation()
            del simulation
            print(f"Completed {starKey}, v = {v_center} km/s")
        print(f"System {starKey} completed.")
        print(20 * "–")
    print("All simulations completed.")
