import multiprocessing
import psutil
import time
import numpy as np
import copy
from simulation import Simulation
import sys
from starDictionary import stars


if len(sys.argv) > 1:
        received_variable = sys.argv[1]
        print("Received variable:", received_variable)
else:
    received_variable = 'G'

starType = received_variable
M = stars[starType]["mass"]
R = stars[starType]["radius"]
a = 5e6*np.sqrt(M/stars['G']["mass"])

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
    "tracker": False,
    "saveOptions": {
        "defaultDirectory": rf"../simulation_results/kepler_vs_integrator_densely/integrator",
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
step = 4
v_max = 544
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



import multiprocessing
import platform
import psutil
import time
import random


# --- Bezpečné nastavení affinity ---
def safe_set_cpu_affinity(cpu_id):
    """Nastaví CPU affinity pouze na Linuxu/Windows, jinak přeskočí."""
    system = platform.system()
    proc = psutil.Process()
    if hasattr(proc, "cpu_affinity"):
        try:
            proc.cpu_affinity([cpu_id])
            print(f"✅ Proces {proc.pid} běží na CPU {cpu_id}")
        except Exception as e:
            print(f"⚠️ Nelze nastavit CPU affinity: {e}")
    else:
        print(f"ℹ️ {system} nepodporuje CPU affinity — proces {proc.pid} běží podle plánovače.")


# --- Funkce, kterou spouští každý proces ---
def spust_runSimulation_na_cpu(sim, cpu_id, progress_queue):
    safe_set_cpu_affinity(cpu_id)
    sim.runSimulation()  # <-- žádné argumenty!
    progress_queue.put(sim.id)  # po dokončení nahlásíme, že simulace skončila


# --- Hlavní běh ---
if __name__ == "__main__":
    # Příklad argumentů (nahraď svými)
    manager = multiprocessing.Manager()
    progress_queue = manager.Queue()

    # Načtení všech simulací
    sims = [Simulation(args=arg_list[i]) for i in range(len(arg_list))]
    for i, sim in enumerate(sims):
        sim.id = i

    max_jader = multiprocessing.cpu_count()
    print(f"Mám {max_jader} CPU jader. Budu tedy spouštět max {max_jader} procesů naráz.\n")

    bezici_procesy = []
    cpu_id = 0
    dokoncene = set()

    # --- Spouštění všech simulací ---
    for sim in sims:
        # Omez počet současných procesů
        while len(bezici_procesy) >= max_jader:
            for p in list(bezici_procesy):
                if not p.is_alive():
                    bezici_procesy.remove(p)
            if len(bezici_procesy) >= max_jader:
                time.sleep(0.1)

        # Spuštění nového procesu
        p = multiprocessing.Process(
            target=spust_runSimulation_na_cpu,
            args=(sim, cpu_id, progress_queue)
        )
        p.start()
        bezici_procesy.append(p)

        cpu_id = (cpu_id + 1) % max_jader

    # --- Hlavní smyčka sledující průběh ---
    total = len(sims)
    while any(p.is_alive() for p in bezici_procesy):
        while not progress_queue.empty():
            sim_id = progress_queue.get()
            dokoncene.add(sim_id)
            print(f"✅ Simulation {sim_id} dokončena ({len(dokoncene)}/{total})")
        time.sleep(0.2)

    # --- Ukončení všech procesů ---
    for p in bezici_procesy:
        p.join()

    print("\n✅ Vše hotovo – všechny Simulation dokončeny.")
