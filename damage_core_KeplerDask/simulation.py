import numpy as np
import sys
import os
import psutil
import time
import gc
import tracemalloc
from datetime import datetime
import dask
from dask.distributed import Client
import dask.bag as db
from tqdm.dask import TqdmCallback

# --- ABSOLUTNÍ OPRAVA CEST ---
# Získáme cestu ke složce Tools, která je o úroveň výš než damage_core_KeplerDask
script_path = os.path.abspath(__file__)
project_root = os.path.dirname(os.path.dirname(script_path))
tools_path = os.path.join(project_root, 'Tools')

# Přidáme obě cesty do sys.path
if project_root not in sys.path: sys.path.insert(0, project_root)
if tools_path not in sys.path: sys.path.insert(0, tools_path)


class Simulation:
    def __init__(self, args, **kwargs):
        tracemalloc.start()
        self.size = int(args["values"]["size"][0])
        self.boxSize = float(args["values"]["boxSize"][0])
        self.frameVelocity = float(args["values"]["frameVelocity"][0])
        self.mass = float(args["values"]["mass"][0])
        self.radius = float(args["values"]["radius"][0])
        self.distributionVelocity = float(args["values"]["distributionVelocity"][0])

        self.CHUNK_SIZE = 100_000  # Startovní hodnota
        self.dictionary = kwargs
        self.startTime = datetime.now()

        # v_max = kwargs.get("v_max", 540)
        v_max = 540
        self.v_step = kwargs.get("v_step", 20)
        self.v_bins = np.append(np.arange(0, 940 + self.v_step, self.v_step), np.inf)
        self.save_directory = args.get("save_directory")
        self.distribution = None
        self.startTime = datetime.now()
        self.endTime = None
        self.out_dictionary = dict(kwargs)
        self.out_dictionary["v_max"] = 1000
        self.final_hist = None
        self.crossing_fraction = None
        self.straight_line_fraction = None

    def chunk_run(self, current_chunk_size):
        # FIX: Importy musí být přímo zde, aby k nim Dask worker měl přístup
        import Tools.Distributions as Dist
        import constants
        import Ksolver
        import scaling
        import numpy as np

        grav_param = constants.G * self.mass

        # Inicializace distribuce lokálně ve workeru
        dist_worker = Dist.diracCM(self.distributionVelocity, self.frameVelocity)

        # 1. Generování částic
        res_far = Dist.FullAcceptReject(dist_worker.generateFluxPDF, int(current_chunk_size))
        velocity_crest = np.ascontiguousarray(res_far[0], dtype=np.float64)
        del res_far

        # 2. Pozice
        position_crest, _ = dist_worker.assignPositionOnEdge(velocity_crest, self.boxSize)
        position_crest = np.ascontiguousarray(position_crest, dtype=np.float64)

        # 3. Akcelerace do potenciálu
        distance = np.sqrt(position_crest[:, 0] ** 2 + position_crest[:, 1] ** 2 + position_crest[:, 2] ** 2)
        pot = 2 * grav_param / distance
        velocity_sq = velocity_crest[:, 0] ** 2 + velocity_crest[:, 1] ** 2 + velocity_crest[:, 2] ** 2

        scaling_factor = np.sqrt(1 + np.divide(pot, velocity_sq, out=np.zeros_like(pot), where=velocity_sq != 0))
        velocity = velocity_crest * scaling_factor[:, np.newaxis]
        position = position_crest.copy()

        del velocity_crest, position_crest, distance, pot, velocity_sq, scaling_factor

        # 4. Kolize a Keplerův solver
        p_hit = Ksolver.will_hit_star_vec(position, velocity, grav_param, self.radius)

        # Definice masek
        mask_straight = p_hit["straight_line"]
        mask_will_hit = p_hit["willhit"]
        mask_influenced_crossers = mask_will_hit & ~mask_straight
        mask_passers = ~mask_straight  # Všichni, co nejsou straight (včetně těch, co prošli hvězdou)

        crossing_fraction = np.sum(p_hit["willhit"]) / len(p_hit["willhit"])
        straight_fraction = np.sum(p_hit["straight_line"]) / len(p_hit["straight_line"])
        # --- ČÁST A: Zpracování objektů, které narazí na povrch (Crossers) ---
        if np.any(mask_influenced_crossers):
            # Škálování crosserů pro solver
            crossers_position_scaled, crossers_velocity_scaled, _ = scaling.scaleState(position[mask_influenced_crossers],
                                               velocity[mask_influenced_crossers],
                                               problem="Kepler", mode="to", mu=grav_param, L=self.boxSize)

            # Nalezení bodu vstupu na hvězdu
            R_scaled = self.radius / self.boxSize
            time_on_star, position_on_star, velocity_on_star = Ksolver.find_star_crossing(position=crossers_position_scaled, velocity=crossers_velocity_scaled, R=R_scaled, grav_param=1)

            # Škálování zpět pro iho_next_hit
            position_on_star_unscaled, velocity_on_star_unscaled, _ = scaling.scaleState(position_on_star, velocity_on_star, t=time_on_star, problem="Kepler", mode="from", mu=grav_param,
                                                   L=self.boxSize)

            # Výpočet výstupu z hvězdy
            time_from_star, position_from_star, velocity_from_star = Ksolver.iho_next_hit(position_on_star_unscaled, velocity_on_star_unscaled, grav_param=grav_param, R=self.radius)

            # Aktualizace pozic a rychlostí pro ty, co prošli hvězdou
            position[mask_influenced_crossers] = position_from_star
            velocity[mask_influenced_crossers] = velocity_from_star

            del crossers_position_scaled, crossers_velocity_scaled, position_on_star, velocity_on_star, position_on_star_unscaled, velocity_on_star_unscaled, position_from_star, velocity_from_star

        # --- ČÁST B: Finální propagace všech zakřivených drah (Passers) ---
        if np.any(mask_passers):
            passers_position_scaled, passers_velocity_scaled, _ = scaling.scaleState(position[mask_passers], velocity[mask_passers],
                                           problem="Kepler", mode="to", mu=grav_param, L=self.boxSize)

            # pickTheSolution dořeší trajektorii na konec (např. k hranici boxu)
            passers_position_result, passers_velocity_result, _ = Ksolver.pickTheSolution(passers_position_scaled, passers_velocity_scaled, grav_param=1, box_half_length=1, passers=mask_passers[mask_passers])

            passers_position_final, passers_velocity_final, _ = scaling.scaleState(passers_position_result, passers_velocity_result, problem="Kepler", mode="from", mu=grav_param, L=self.boxSize)

            position[mask_passers] = passers_position_final
            velocity[mask_passers] = passers_velocity_final
            del passers_position_scaled, passers_velocity_scaled, passers_position_result, passers_velocity_result, passers_position_final, passers_velocity_final

        # 5. Výstup z potenciálu
        distance_out = np.sqrt(position[:, 0] ** 2 + position[:, 1] ** 2 + position[:, 2] ** 2)
        pot_out = 2 * grav_param / distance_out
        velocity_sq_out = velocity[:, 0] ** 2 + velocity[:, 1] ** 2 + velocity[:, 2] ** 2

        scaling_factor_out = np.sqrt(
            np.clip(1 - np.divide(pot_out, velocity_sq_out, out=np.zeros_like(pot_out), where=velocity_sq_out != 0), 0, 1))
        velocity_final = velocity * scaling_factor_out[:, np.newaxis]
        velocity_final[:, 0] += self.frameVelocity

        # 6. Histogram
        speed_final = np.sqrt(velocity_final[:, 0] ** 2 + velocity_final[:, 1] ** 2 + velocity_final[:, 2] ** 2)
        hist_part, _ = np.histogram(speed_final, bins=self.v_bins, density=False)

        del velocity_final, speed_final, position, velocity, p_hit
        return {"hist": hist_part, "cf": crossing_fraction, "sf" : straight_fraction}

    def runSimulation(self):
        # Importy uvnitř metody pro maximální robustnost
        import psutil
        import gc
        import subprocess
        import platform
        import numpy as np
        from datetime import datetime
        import logging
        import time
        import tracemalloc

        from dask.distributed import Client, get_client
        import dask.bag as db
        from tqdm.dask import TqdmCallback

        print(f"--- Startuji optimalizovaný běh (Hardware: {platform.system()}) ---")

        # 1. DYNAMICKÁ DETEKCE HARDWARU
        system = platform.system()
        try:
            if system == "Linux":
                # Specifické pro Karolina HPC (AMD EPYC)
                numa_cmd = "lscpu | grep 'NUMA node(s):' | awk '{print $3}'"
                num_workers = int(subprocess.check_output(numa_cmd, shell=True).decode().strip())
                import os
                total_cores = int(os.environ.get('SLURM_CPUS_ON_NODE', psutil.cpu_count(logical=False)))
                threads_per_worker = total_cores // num_workers
            else:
                # Pro macOS (tvůj Mac)
                num_workers = 1
                threads_per_worker = psutil.cpu_count(logical=False) or 4
        except Exception:
            num_workers, threads_per_worker = 1, 4

        total_ram = psutil.virtual_memory().total
        ram_per_worker = (total_ram * 0.8) / num_workers

        # 2. RYCHLÝ BENCHMARK PRO CHUNK_SIZE
        tracemalloc.start()
        test_n = min(self.size, 100_000)
        _ = self.chunk_run(test_n)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        mem_per_p = peak / test_n

        # Výpočet CHUNK_SIZE: Bezpečné rozdělení RAM mezi vlákna
        self.CHUNK_SIZE = int((ram_per_worker / threads_per_worker) / (mem_per_p*1.05))
        self.CHUNK_SIZE = min(max(self.CHUNK_SIZE, 5_000), 500_000)

        # 3. SPUŠTĚNÍ DASKU A VÝPOČET
        client = Client(n_workers=num_workers,
                        threads_per_worker=threads_per_worker,
                        memory_limit=f"{int(ram_per_worker)}B")

        print(f"\n" + "=" * 60)
        print(f"DASK DASHBOARD:  {client.dashboard_link}")
        print(f"=" * 60 + "\n")

        try:
            # Wrapper pro výpočet
            def chunk_run_wrapper(n):
                return self.chunk_run(n)

            # Příprava chunků
            num_chunks = max(1, self.size // self.CHUNK_SIZE)
            chunk_list = [self.CHUNK_SIZE] * num_chunks
            if self.size % self.CHUNK_SIZE > 0:
                chunk_list.append(int(self.size % self.CHUNK_SIZE))

            b = db.from_sequence(chunk_list, npartitions=len(chunk_list))

            # Samotný výpočet
            with TqdmCallback(desc="Simulace"):
                results = b.map(chunk_run_wrapper).compute()

            final_hist = np.sum([r["hist"] for r in results], axis=0)

            # 2. Agregace crossing_fraction (vážený průměr)
            # Pokud jsou chunky stejně velké, stačí prostý průměr:
            self.crossing_fraction = np.mean([r["cf"] for r in results])
            self.straight_line_fraction = np.mean([r["sf"] for r in results])

        finally:
            # --- OPRAVENÉ UKONČENÍ ---
            print("\nUkončuji Dask (uvolňuji porty)...")
            # Shutdown musí být první, protože potřebuje běžící smyčku (IOLoop)
            try:
                client.shutdown()
            except:
                pass
            client.close()
            print("Dask byl úspěšně ukončen.")

        print(f"Simulace hotova: {datetime.now() - self.startTime}")
        self.partVsavingSimulation(final_hist, self.v_bins)

        return final_hist

    def exportParameters(self):
        d = {
             "size": self.size,
             "boxSize": self.boxSize,
             "frameVelocity": self.frameVelocity,
             "mass": self.mass,
             "radius": self.radius,
             "startTime": str(self.startTime),
             "endTime": str(self.endTime),
             "distributionVelocity": int(self.distributionVelocity),
             "crossing_fraction" : self.crossing_fraction,
             "straight_line_fraction" : self.straight_line_fraction,
             }
        self.out_dictionary = d | self.out_dictionary

    def partVsavingSimulation(self, hist, v_bins):
        self.endTime = datetime.now()
        self.endTime = datetime.now()
        self.exportParameters()

        from pathlib import Path
        home_dir = Path.home()
        save_directory = self.save_directory.lstrip("/")

        out_dir = home_dir / save_directory / "outputs"
        hist_dir = home_dir / save_directory / "histograms"
        print(f"Saving histogram to: {hist_dir}")
        # Vytvoření složek na disku
        out_dir.mkdir(parents=True, exist_ok=True)
        hist_dir.mkdir(parents=True, exist_ok=True)

        if True or (self.dictionary.get("v_max", False) and self.dictionary.get("v_step", False)):
            result_dict = {
                "lower_edge": v_bins[:-1],
                "upper_edge": v_bins[1:],
                "values": hist
            }
            import pandas as pd
            df = pd.DataFrame(result_dict)
            df.to_csv(os.path.join(hist_dir, f"histogram_GFV{int(self.distributionVelocity)}.txt"), sep="\t", index=False)

            import json
            with open(os.path.join(out_dir, f"parameters_GFV{int(self.distributionVelocity)}.json"), 'w', encoding='utf-8') as f:
                json.dump(self.out_dictionary, f, ensure_ascii=False, indent=4)

if __name__ == "__main__":
    from starDictionary import M, R

    args = {
        "values": {
            "size": [1e6, ""],
            "boxSize": [R * 1e3, "km"],
            "frameVelocity": [200, ""],
            "mass": [M, ""],
            "radius": [R, ""],
            "distributionVelocity": [10, ""]
        },
        "save_directory": rf"./results/test/",
        "saveOptions": {"saveSimulationHere": True}
    }
    sim = Simulation(args, v_max=540, v_step=20)
    sim.runSimulation()