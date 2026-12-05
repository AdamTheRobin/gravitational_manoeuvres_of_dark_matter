import os
import sys
import numpy as np
from simulation import Simulation
from starDictionary import stars

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(REPO_ROOT, "simulation_results")

# Two modes:
#   python kepler/fluxOfSystem.py                  all stellar classes, 20 km/s bins up to 540 km/s
#   python kepler/fluxOfSystem.py validation [G]   one class, same setup as step/fluxOfSystem.py
#                                                  (4 km/s bins up to 544 km/s, same box and sample size),
#                                                  for the comparison with the Yoshida integrator
MODE = sys.argv[1] if len(sys.argv) > 1 else "full"
VALIDATION_STAR = sys.argv[2] if len(sys.argv) > 2 else "G"


def define_kepler_arguments(starType, velocity):
    M = stars[starType]["mass"]
    R = stars[starType]["radius"]
    a = 2e7 * (530. ** 2) / velocity ** 2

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
        "saveOptions": {
            "defaultDirectory": os.path.join(RESULTS, "different_sizes", starType, f"bin{int(velocity)}") + os.sep,
            "subDirectory": "",
            "saveSimulationHere": True
        },
    }
    return args


def define_validation_arguments(starType, velocity):
    """Same box, sample size and binning as the integrator run in step/fluxOfSystem.py."""
    args = define_kepler_arguments(starType, velocity)
    M = stars[starType]["mass"]
    args["values"]["boxSize"] = [5e6 * np.sqrt(M / stars["G"]["mass"]), "km"]
    args["values"]["size"] = [int(1e5), "-"]
    args["saveOptions"]["defaultDirectory"] = os.path.join(
        RESULTS, "kepler_vs_integrator_densely", "kepler", f"bin{int(velocity)}") + os.sep
    return args


def get_bin_centers(v_max, step):
    halfstep = step / 2
    return np.arange(halfstep, v_max + 1, step, dtype=int)


def run(star_keys, step, v_max, make_args):
    velocity_centers = get_bin_centers(v_max, step)
    print("Stars:", star_keys)
    print("Bin width:", step, "km/s, bins up to", v_max, "km/s")
    print("Bin centres:", velocity_centers)
    print(20 * "–")
    for starKey in star_keys:
        print(f"Starting simulations for star type: {starKey}")
        for v_center in velocity_centers:
            print(f"Working on {starKey}, v = {v_center} km/s", end="\r", flush=True)
            simulation = Simulation(args=make_args(starKey, v_center), stellarType=stars[starKey],
                                    v_max=v_max, v_step=step)
            simulation.runSimulation()
            del simulation
            print(f"Completed {starKey}, v = {v_center} km/s ✅")
        print(f"System {starKey} completed.")
        print(20 * "–")
    print("All simulations completed.")


if __name__ == "__main__":
    if MODE == "validation":
        run([VALIDATION_STAR], step=4, v_max=544, make_args=define_validation_arguments)
    elif MODE == "full":
        run(list(stars.keys()), step=20, v_max=540, make_args=define_kepler_arguments)
    else:
        raise SystemExit(f"Unknown mode '{MODE}'. Use 'full' or 'validation'.")
