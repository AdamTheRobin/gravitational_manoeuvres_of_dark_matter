"""Yoshida-integrator runs for the validation of the analytic solver.

    python step/fluxOfSystem.py [star class, default G]

Input bins of 4 km/s up to 544 km/s; one process per bin, at most one per CPU core.
Output: <repo>/simulation_results/kepler_vs_integrator_densely/integratorvelocity<v>/
"""
import copy
import multiprocessing
import os
import platform
import sys
import time

import numpy as np
import psutil

from simulation import Simulation
from starDictionary import stars

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VALIDATION_DIR = os.path.join(REPO_ROOT, "simulation_results", "kepler_vs_integrator_densely")

starType = sys.argv[1] if len(sys.argv) > 1 else 'G'
M = stars[starType]["mass"]
R = stars[starType]["radius"]
a = 5e6 * np.sqrt(M / stars['G']["mass"])     # half-length of the box [km]

args = {
    "values": {
        "step": [10, "s"],
        "size": [1e5, "-"],
        "activeSize": [1000, "-"],
        "boxSize": [a, "km"],
        "frameVelocity": [200, "km s^-1"],
        "mass": [M, "kg"],
        "radius": [R, "km"],
        "distributionVelocity": [None, "km/s"]
    },
    "saveOptions": {
        # default + sub-directory are concatenated -> ".../integratorvelocity<v>"
        "defaultDirectory": os.path.join(VALIDATION_DIR, "integrator"),
        "subDirectory": "",
    },
    "id": None
}

step = 4
v_max = 544
p_space = np.arange(step / 2, v_max + 1, step, dtype=int)

arg_list = []
for j, v in enumerate(p_space):
    new = copy.deepcopy(args)
    new["values"]["distributionVelocity"][0] = float(v)
    new["saveOptions"]["subDirectory"] = f"velocity{int(v)}"
    new["id"] = j
    arg_list.append(new)


def safe_set_cpu_affinity(cpu_id):
    """Pin the process to one CPU where the platform supports it."""
    proc = psutil.Process()
    if hasattr(proc, "cpu_affinity"):
        try:
            proc.cpu_affinity([cpu_id])
            print(f"Process {proc.pid} runs on CPU {cpu_id}")
        except Exception as e:
            print(f"Could not set CPU affinity: {e}")
    else:
        print(f"{platform.system()} does not support CPU affinity; process {proc.pid} is scheduled by the OS.")


def run_on_cpu(sim, cpu_id, progress_queue):
    safe_set_cpu_affinity(cpu_id)
    sim.runSimulation()
    progress_queue.put(sim.id)


if __name__ == "__main__":
    manager = multiprocessing.Manager()
    progress_queue = manager.Queue()

    sims = [Simulation(args=arg_list[i]) for i in range(len(arg_list))]
    for i, sim in enumerate(sims):
        sim.id = i

    max_cores = multiprocessing.cpu_count()
    print(f"{max_cores} CPU cores available, running at most {max_cores} processes at once.\n")

    running = []
    cpu_id = 0
    finished = set()

    for sim in sims:
        while len(running) >= max_cores:
            for proc in list(running):
                if not proc.is_alive():
                    running.remove(proc)
            if len(running) >= max_cores:
                time.sleep(0.1)

        proc = multiprocessing.Process(target=run_on_cpu, args=(sim, cpu_id, progress_queue))
        proc.start()
        running.append(proc)
        cpu_id = (cpu_id + 1) % max_cores

    total = len(sims)
    while any(proc.is_alive() for proc in running):
        while not progress_queue.empty():
            sim_id = progress_queue.get()
            finished.add(sim_id)
            print(f"Simulation {sim_id} finished ({len(finished)}/{total})")
        time.sleep(0.2)

    for proc in running:
        proc.join()

    print("\nAll simulations finished.")
