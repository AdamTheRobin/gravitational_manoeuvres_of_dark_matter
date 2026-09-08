import multiprocessing
import psutil
import time
import numpy as np
import copy
from damage_core.simulation import Simulation

# Define your lambda outside of any class or method to make it picklable
some_lambda = lambda x: x * 2  # Example of a lambda that can be used globally

# Set up argument list and initialize progress tracking
args = {
    "values": {
        "step": [10, "s"],
        "size": [1e5, "-"],
        "activeSize": [1000, "-"],
        "boxSize": [5e6, "km"],
        "frameVelocity": [200, "km s^-1"],
        "mass": [1.9891e30, "M⊙"],
        "radius": [7e5, "km"],
        "distributionVelocity": [None, "km/s"]
    },
    "tracker": False,
    "saveOptions": {
        "defaultDirectory": r"C:/Users/adamc/DaMaGE/simulation_results/second_try/",
        "subDirectory": "",
        "saveSimulationHere": True
    },
    "statusBar": {
        "enabled": True,
        "bar": None,
    },
    "id": None
}

arg_list = []
step = 10
v_max = 350
halfstep = step / 2
p_space = np.arange(halfstep, v_max + 1, step, dtype=int)

progresses = []

# Creating simulation argument list with progress tracking
for j,i in enumerate(p_space):
    new = copy.deepcopy(args)
    new["values"]["distributionVelocity"][0] = float(i)
    new["saveOptions"]["subDirectory"] = fr"velocity{int(i)}"
    new["statusBar"]["enabled"] = True
    progresses.append([0])  # Initialize progress tracking
    new["statusBar"]["bar"] = progresses[-1]
    new["id"] = j
    arg_list.append(new)

# Use multiprocessing.Manager to avoid pickling issues
manager = multiprocessing.Manager()
progress_dict = manager.dict()

# Function to run simulation on specific CPU core
def spust_runSimulation_na_cpu(instance, cpu_id, progress_queue):
    psutil.Process().cpu_affinity([cpu_id])  # Set CPU affinity
    # Assign the queue to the instance so it can update progress
    instance.progress_queue = progress_queue

    # Run the simulation
    instance.runSimulation()


# Main function
if __name__ == "__main__":
    # Initialize simulation instances
    sims = [Simulation(args=arg_list[i]) for i in range(len(arg_list))]
    for i in range(len(arg_list)):
        sims[i].id = i

    # Get the number of CPU cores
    max_jader = multiprocessing.cpu_count()
    print(f"Mám {max_jader} CPU jader. Budu tedy spouštět max {max_jader} procesů naráz.\n")

    # List to keep track of running processes
    bezici_procesy = []

    # Initialize CPU ID (round robin)
    cpu_id = 0

    # Create a Queue for tracking progress updates from child processes
    progress_queue = multiprocessing.Queue()

    for sim in sims:
        # Wait until there are fewer than `max_jader` running processes
        while len(bezici_procesy) >= max_jader:
            # Remove dead processes from the list
            for p in list(bezici_procesy):
                if not p.is_alive():
                    bezici_procesy.remove(p)
            # If there are still too many processes, sleep for a while
            if len(bezici_procesy) >= max_jader:
                time.sleep(0.1)

        # Start a new process for the simulation
        p = multiprocessing.Process(
            target=spust_runSimulation_na_cpu,
            args=(sim, cpu_id, progress_queue)
        )
        p.start()
        bezici_procesy.append(p)

        # Rotate CPU ID (round robin)
        cpu_id = (cpu_id + 1) % max_jader

    # Continuously print progress from the Queue while processes are running
    while any(p.is_alive() for p in bezici_procesy):  # While any process is alive
        if not progress_queue.empty():
            progress = progress_queue.get()
            print(f"Simulation progress: {progress}%")  # Debugging line
        time.sleep(0.1)  # Sleep to avoid busy-waiting

    # Wait for all processes to finish
    for p in bezici_procesy:
        p.join()

    # Final progress report
    print("\nVše hotovo - všechny Simulation dokončeny.")
