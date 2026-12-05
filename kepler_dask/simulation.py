import os
import sys
import json
import platform
import subprocess
import tracemalloc
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import dask.bag as db
from dask.distributed import Client
from tqdm.dask import TqdmCallback

# --- make Tools/ importable: it lives one level above this folder ---
script_path = os.path.abspath(__file__)
project_root = os.path.dirname(os.path.dirname(script_path))
tools_path = os.path.join(project_root, 'Tools')
if project_root not in sys.path:
    sys.path.insert(0, project_root)
if tools_path not in sys.path:
    sys.path.insert(0, tools_path)


class Simulation:
    """Analytic (Kepler + harmonic interior) scattering of dark matter on one star,
    for one input-velocity bin, parallelised over chunks of particles with Dask."""

    def __init__(self, args, **kwargs):
        self.size = int(args["values"]["size"][0])
        self.boxSize = float(args["values"]["boxSize"][0])          # half-length of the box [km]
        self.frameVelocity = float(args["values"]["frameVelocity"][0])
        self.mass = float(args["values"]["mass"][0])
        self.radius = float(args["values"]["radius"][0])
        self.distributionVelocity = float(args["values"]["distributionVelocity"][0])

        self.CHUNK_SIZE = 100_000       # initial value, re-tuned in runSimulation()
        self.dictionary = kwargs
        self.startTime = datetime.now()

        self.v_step = kwargs.get("v_step", 20)
        # output bins: 0 ... 940 km/s in steps of v_step, plus [940, inf)
        self.v_bins = np.append(np.arange(0, 940 + self.v_step, self.v_step), np.inf)
        self.save_directory = args.get("save_directory")
        self.endTime = None
        self.out_dictionary = dict(kwargs)
        self.out_dictionary["v_max"] = 1000
        self.crossing_fraction = None
        self.straight_line_fraction = None

    def chunk_run(self, current_chunk_size):
        # imports live here so that every Dask worker can resolve them
        import Tools.Distributions as Dist
        import constants
        import Ksolver
        import scaling
        import numpy as np

        grav_param = constants.G * self.mass

        # monoenergetic, isotropic source for this velocity bin
        dist_worker = Dist.diracCM(self.distributionVelocity, self.frameVelocity)

        # 1. sample stellar-frame velocities from the flux through the box faces
        res_far = Dist.FullAcceptReject(dist_worker.generateFluxPDF, int(current_chunk_size))
        velocity_crest = np.ascontiguousarray(res_far[0], dtype=np.float64)
        del res_far

        # 2. position on the entry face
        position_crest, _ = dist_worker.assignPositionOnEdge(velocity_crest, self.boxSize)
        position_crest = np.ascontiguousarray(position_crest, dtype=np.float64)

        # 3. energy conservation from infinity to the box face
        distance = np.sqrt(position_crest[:, 0] ** 2 + position_crest[:, 1] ** 2 + position_crest[:, 2] ** 2)
        pot = 2 * grav_param / distance
        velocity_sq = velocity_crest[:, 0] ** 2 + velocity_crest[:, 1] ** 2 + velocity_crest[:, 2] ** 2

        scaling_factor = np.sqrt(1 + np.divide(pot, velocity_sq, out=np.zeros_like(pot), where=velocity_sq != 0))
        velocity = velocity_crest * scaling_factor[:, np.newaxis]
        position = position_crest.copy()

        del velocity_crest, position_crest, distance, pot, velocity_sq, scaling_factor

        # 4. star crossing test
        p_hit = Ksolver.will_hit_star_vec(position, velocity, grav_param, self.radius)

        mask_straight = p_hit["straight_line"]
        mask_will_hit = p_hit["willhit"]
        mask_influenced_crossers = mask_will_hit & ~mask_straight
        mask_passers = ~mask_straight  # every non-radial orbit, including those that crossed the star

        crossing_fraction = np.sum(p_hit["willhit"]) / len(p_hit["willhit"])
        straight_fraction = np.sum(p_hit["straight_line"]) / len(p_hit["straight_line"])

        # --- A: orbits that enter the star ---
        if np.any(mask_influenced_crossers):
            # scale to the unit box for the Kepler solver
            crossers_position_scaled, crossers_velocity_scaled, _ = scaling.scaleState(
                position[mask_influenced_crossers], velocity[mask_influenced_crossers],
                mode="to", mu=grav_param, L=self.boxSize)

            # entry point on the stellar surface
            R_scaled = self.radius / self.boxSize
            time_on_star, position_on_star, velocity_on_star = Ksolver.find_star_crossing(
                position=crossers_position_scaled, velocity=crossers_velocity_scaled, R=R_scaled, grav_param=1)

            # back to physical units for iho_next_hit
            position_on_star_unscaled, velocity_on_star_unscaled, _ = scaling.scaleState(
                position_on_star, velocity_on_star, t=time_on_star, mode="from", mu=grav_param, L=self.boxSize)

            # harmonic motion inside the star up to the exit point
            _, position_from_star, velocity_from_star = Ksolver.iho_next_hit(
                position_on_star_unscaled, velocity_on_star_unscaled, grav_param=grav_param, R=self.radius)

            # replace the state of the star crossers by their exit state
            position[mask_influenced_crossers] = position_from_star
            velocity[mask_influenced_crossers] = velocity_from_star

            del crossers_position_scaled, crossers_velocity_scaled, position_on_star, velocity_on_star, \
                position_on_star_unscaled, velocity_on_star_unscaled, position_from_star, velocity_from_star

        # --- B: propagate all non-radial orbits to the box boundary ---
        if np.any(mask_passers):
            passers_position_scaled, passers_velocity_scaled, _ = scaling.scaleState(
                position[mask_passers], velocity[mask_passers], mode="to", mu=grav_param, L=self.boxSize)

            # first crossing with a box face in the future
            passers_position_result, passers_velocity_result, _ = Ksolver.pickTheSolution(
                passers_position_scaled, passers_velocity_scaled)

            passers_position_final, passers_velocity_final, _ = scaling.scaleState(
                passers_position_result, passers_velocity_result, mode="from", mu=grav_param, L=self.boxSize)

            position[mask_passers] = passers_position_final
            velocity[mask_passers] = passers_velocity_final
            del passers_position_scaled, passers_velocity_scaled, passers_position_result, \
                passers_velocity_result, passers_position_final, passers_velocity_final

        # 5. energy conservation from the box face to infinity, then to the Galactic frame
        distance_out = np.sqrt(position[:, 0] ** 2 + position[:, 1] ** 2 + position[:, 2] ** 2)
        pot_out = 2 * grav_param / distance_out
        velocity_sq_out = velocity[:, 0] ** 2 + velocity[:, 1] ** 2 + velocity[:, 2] ** 2

        scaling_factor_out = np.sqrt(
            np.clip(1 - np.divide(pot_out, velocity_sq_out, out=np.zeros_like(pot_out), where=velocity_sq_out != 0), 0, 1))
        velocity_final = velocity * scaling_factor_out[:, np.newaxis]
        velocity_final[:, 0] += self.frameVelocity

        # 6. histogram of the outgoing Galactic speeds
        speed_final = np.sqrt(velocity_final[:, 0] ** 2 + velocity_final[:, 1] ** 2 + velocity_final[:, 2] ** 2)
        hist_part, _ = np.histogram(speed_final, bins=self.v_bins, density=False)

        del velocity_final, speed_final, position, velocity, p_hit
        return {"hist": hist_part, "cf": crossing_fraction, "sf": straight_fraction}

    def runSimulation(self):
        print(f"--- Starting run (platform: {platform.system()}) ---")

        # 1. hardware detection
        system = platform.system()
        try:
            if system == "Linux":
                # NUMA-aware layout for a Linux/SLURM node (tested on Karolina, IT4I): one worker per NUMA node
                numa_cmd = "lscpu | grep 'NUMA node(s):' | awk '{print $3}'"
                num_workers = int(subprocess.check_output(numa_cmd, shell=True).decode().strip())
                total_cores = int(os.environ.get('SLURM_CPUS_ON_NODE', psutil.cpu_count(logical=False)))
                threads_per_worker = total_cores // num_workers
            else:
                # single worker on macOS / other platforms
                num_workers = 1
                threads_per_worker = psutil.cpu_count(logical=False) or 4
        except Exception:
            num_workers, threads_per_worker = 1, 4

        total_ram = psutil.virtual_memory().total
        ram_per_worker = (total_ram * 0.8) / num_workers

        # 2. memory benchmark to choose CHUNK_SIZE
        tracemalloc.start()
        test_n = min(self.size, 100_000)
        _ = self.chunk_run(test_n)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        mem_per_p = peak / test_n

        # CHUNK_SIZE from the available RAM per thread
        self.CHUNK_SIZE = int((ram_per_worker / threads_per_worker) / (mem_per_p * 1.05))
        self.CHUNK_SIZE = min(max(self.CHUNK_SIZE, 5_000), 500_000)

        # 3. start Dask and run the chunks
        client = Client(n_workers=num_workers,
                        threads_per_worker=threads_per_worker,
                        memory_limit=f"{int(ram_per_worker)}B")

        print("\n" + "=" * 60)
        print(f"DASK DASHBOARD:  {client.dashboard_link}")
        print("=" * 60 + "\n")

        try:
            # split self.size into chunks of CHUNK_SIZE plus the remainder
            chunk_list = [self.CHUNK_SIZE] * (self.size // self.CHUNK_SIZE)
            if self.size % self.CHUNK_SIZE > 0:
                chunk_list.append(int(self.size % self.CHUNK_SIZE))

            b = db.from_sequence(chunk_list, npartitions=len(chunk_list))

            with TqdmCallback(desc="Simulation"):
                results = b.map(self.chunk_run).compute()

            final_hist = np.sum([r["hist"] for r in results], axis=0)

            # fractions averaged over chunks, weighted by chunk size (the last chunk is usually smaller)
            self.crossing_fraction = float(np.average([r["cf"] for r in results], weights=chunk_list))
            self.straight_line_fraction = float(np.average([r["sf"] for r in results], weights=chunk_list))

        finally:
            # --- shut Dask down ---
            print("\nShutting down Dask...")
            # shutdown() needs the running IOLoop, so it must precede close()
            try:
                client.shutdown()
            except Exception:
                pass
            client.close()
            print("Dask shut down.")

        print(f"Simulation finished: {datetime.now() - self.startTime}")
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
             "crossing_fraction": self.crossing_fraction,
             "straight_line_fraction": self.straight_line_fraction,
             }
        self.out_dictionary = d | self.out_dictionary

    def partVsavingSimulation(self, hist, v_bins):
        self.endTime = datetime.now()
        self.exportParameters()

        save_directory = Path(self.save_directory)
        out_dir = save_directory / "outputs"
        hist_dir = save_directory / "histograms"
        print(f"Saving histogram to: {hist_dir}")
        out_dir.mkdir(parents=True, exist_ok=True)
        hist_dir.mkdir(parents=True, exist_ok=True)

        result_dict = {
            "lower_edge": v_bins[:-1],
            "upper_edge": v_bins[1:],
            "values": hist
        }
        df = pd.DataFrame(result_dict)
        df.to_csv(os.path.join(hist_dir, f"histogram_GFV{int(self.distributionVelocity)}.txt"), sep="\t", index=False)

        with open(os.path.join(out_dir, f"parameters_GFV{int(self.distributionVelocity)}.json"), 'w', encoding='utf-8') as f:
            json.dump(self.out_dictionary, f, ensure_ascii=False, indent=4)
