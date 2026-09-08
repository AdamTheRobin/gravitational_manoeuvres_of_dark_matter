# main.py

import multiprocessing
import copy
import numpy as np
import time
import sys
import os
# Import your star dictionary and simulation class
from starDictionary import stars
from simulation import Simulation

# Handle an optional command-line argument specifying the star type
if len(sys.argv) > 1:
    received_variable = sys.argv[1]
    print("Received variable:", received_variable)
else:
    received_variable = 'G'

starType = received_variable
M = stars[starType]["mass"]
R = stars[starType]["radius"]
a = 5e6 * np.sqrt(M / stars['G']["mass"])

def spust_runSimulation_na_cpu(instance, cpu_id):
    """
    Child process function: runs the simulation and prints start/end messages.
    """
    print(f"[Child start] Simulation {instance.id} on CPU {cpu_id}")
    try:
        instance.runSimulation()
    except Exception as e:
        print(f"[Child error] Simulation {instance.id} exception: {e}")
    print(f"[Child done] Simulation {instance.id}")

def main():
    """
    Main function that:
      1) Builds multiple Simulation objects for a range of velocities
      2) Spawns them up to 'max_concurrent' at once,
      3) Whenever one finishes, starts a new one (rolling concurrency),
      4) Joins any leftover running processes at the end.
    """

    # Base args dictionary
    args = {
        "values": {
            "step": [1, "s"],
            "size": [1e6, "-"],
            "activeSize": [10000, "-"],
            "boxSize": [a, "km"],
            "frameVelocity": [200, "km s^-1"],
            "mass": [M, "M⊙"],
            "radius": [R, "km"],
            # We'll override distributionVelocity[0] with a float below
            "distributionVelocity": [None, "km/s"]
        },
        "tracker": False,
        "saveOptions": {
            "defaultDirectory": fr"C:/Users/adamc/DaMaGE/simulation_results/systems/{starType}/",
            "subDirectory": "",
            "saveSimulationHere": True
        },
        "statusBar": {
            "enabled": True,
            "bar": None,
        },
        "id": None
    }

    if received_variable in ['BH', 'NS', 'WD', 'O']:
        args["values"]["step"] = [0.5, "s"]

    # Create a list of velocities using half-step increments
    step = 20
    v_max = 500  # can be large - we will avoid memory issues by limiting concurrency
    halfstep = step / 2
    velocities = np.arange(halfstep, v_max + 1, step, dtype=int)
    print(f"Will create simulations for velocities: {velocities}")

    # Build Simulation objects
    sims = []
    for i, vel in enumerate(velocities):
        new_args = copy.deepcopy(args)
        new_args["values"]["distributionVelocity"][0] = float(vel)
        new_args["id"] = i
        new_args["saveOptions"]["subDirectory"] = f"velocity_{vel}"

        sim = Simulation(new_args)
        sims.append(sim)

    total_sims = len(sims)
    print(f"\nCelkem {total_sims} simulací bude spuštěno.\n")

    # Limit concurrency to avoid MemoryError
    max_concurrent = os.cpu_count()  # Adjust based on your system's capacity

    # Keep track of active processes
    running_processes = []
    # Next simulation index to spawn
    next_index_to_spawn = 0

    # While there are sims to spawn OR processes still running
    while next_index_to_spawn < total_sims or len(running_processes) > 0:
        # Remove any finished processes from the running list
        for p in running_processes[:]:
            if not p.is_alive():
                running_processes.remove(p)

        # If we still have capacity, start more simulations
        while next_index_to_spawn < total_sims and len(running_processes) < max_concurrent:
            sim = sims[next_index_to_spawn]
            cpu_id = len(running_processes)  # or any strategy to pick CPU ID
            p = multiprocessing.Process(
                target=spust_runSimulation_na_cpu,
                args=(sim, cpu_id)
            )
            p.start()
            running_processes.append(p)
            print(f"Spawned Simulation {sim.id}; Running total: {len(  running_processes)}")
            next_index_to_spawn += 1

        # If we have started all sims and none are running, we're done
        if next_index_to_spawn >= total_sims and len(running_processes) == 0:
            break

        # Sleep briefly to avoid busy-wait
        time.sleep(0.1)

    print("\nVše hotovo - všechny Simulation dokončeny.")

if __name__ == "__main__":
    # Required on Windows to avoid spawn issues
    multiprocessing.freeze_support()
    main()
