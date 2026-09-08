import multiprocessing
import psutil
import time
import numpy as np
import copy
from simulation import Simulation

def spust_runSimulation_na_cpu(instance, cpu_id, progress_queue):
    psutil.Process().cpu_affinity([cpu_id])  # Set CPU affinity
    # Run the simulation
    instance.progress_queue = progress_queue
    instance.runSimulation()



def main():
    args = {
        "values": {
            "step": [1000, "s"],
            "size": [1e3, "-"],
            "activeSize": [1000, "-"],
            "boxSize": [5e6, "km"],
            "frameVelocity": [200, "km s^-1"],
            "mass": [1.9891e30, "M⊙"],
            "radius": [7e5, "km"],
            "distributionVelocity": [None, "km/s"]
        },
        "tracker": False,
        "saveOptions": {
            "defaultDirectory": r"C:/Users/adamc/DaMaGE/simulation_results/super/",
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

    for j, i in enumerate(p_space):
        new = copy.deepcopy(args)
        new["values"]["distributionVelocity"][0] = float(i)
        new["saveOptions"]["subDirectory"] = fr"velocity{int(i)}"
        new["statusBar"]["enabled"] = True
        progresses.append([0])  # Initialize progress tracking
        new["statusBar"]["bar"] = progresses[-1]
        new["id"] = j
        arg_list.append(new)

    manager = multiprocessing.Manager()
    progress_dict = manager.dict()

    sims = [Simulation(args=arg_list[i]) for i in range(len(arg_list))]
    for i in range(len(arg_list)):
        sims[i].id = i

    max_jader = multiprocessing.cpu_count()
    print(f"Mám {max_jader} CPU jader. Budu tedy spouštět max {max_jader} procesů naráz.\n")

    bezici_procesy = []
    cpu_id = 0
    progress_queue = multiprocessing.Queue()

    for sim in sims:
        # Wait until there are fewer than `max_jader` running processes
        while len(bezici_procesy) >= max_jader:
            # Remove dead processes from the list
            for p in list(bezici_procesy):
                if not p.is_alive():
                    bezici_procesy.remove(p)

            if len(bezici_procesy) >= max_jader:
                # Sleep briefly to avoid busy waiting
                time.sleep(0.1)

        p = multiprocessing.Process(
            target=spust_runSimulation_na_cpu,
            args=(sim, cpu_id, progress_queue)
        )
        p.start()
        bezici_procesy.append(p)
        cpu_id = (cpu_id + 1) % max_jader

    for p in bezici_procesy:
        p.join()

    print("\nVše hotovo - všechny Simulation dokončeny.")

if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    main()
