import os
import sys

# Repo root (one level above this folder) and Tools/ on sys.path,
# so the package runs from any working directory.
_script_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_script_dir)
_tools_path = os.path.join(_project_root, 'Tools')
for _p in (_script_dir, _project_root, _tools_path):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import json
import time
import tracemalloc
from datetime import datetime

import numpy as np
import pandas as pd

import particles as p
import potential as U
import Tools.Distributions as Dist
import constants
import directories
import Ksolver
import scaling


class Simulation:
    """Analytic (Kepler + harmonic interior) scattering of dark matter on one star,
    for one input-velocity bin, in a single process (chunks of CHUNK_SIZE particles)."""

    def __init__(self, args, **kwargs):
        tracemalloc.start()
        self.step = args["values"]["step"][0]                # not used by the analytic solver, recorded only
        self.size = args["values"]["size"][0]
        self.activeSize = args["values"]["activeSize"][0]    # recorded only
        self.boxSize = args["values"]["boxSize"][0]          # half-length of the box [km]
        self.frameVelocity = args["values"]["frameVelocity"][0]
        self.mass = args["values"]["mass"][0]                # [kg]
        self.radius = args["values"]["radius"][0]            # [km]
        self.totalParticles = 0
        self.parametersDictionary = {}
        self.distributionVelocity = args["values"]["distributionVelocity"][0]
        self.dictionary = {}
        self.CHUNK_SIZE = 100_000_000
        self.masks = {}

        if kwargs.get("stellarType", False):
            self.dictionary["stellarType"] = kwargs["stellarType"]

        if kwargs.get("v_max", False) and kwargs.get("v_step", False):
            self.dictionary["v_max"] = kwargs["v_max"]
            self.dictionary["v_step"] = kwargs["v_step"]

        self.defaultDirectory = args["saveOptions"]["defaultDirectory"]
        self.subDirectory = args["saveOptions"]["subDirectory"]
        self.startTime = datetime.now()
        self.endTime = None

    def makeIntsIntsAgain(self):
        self.size = int(self.size)
        self.activeSize = int(self.activeSize)
        self.boxSize = int(self.boxSize)

    def partIpreparation(self, current_size):
        self.makeIntsIntsAgain()

        self.distribution = Dist.diracCM(self.distributionVelocity, self.frameVelocity)
        self.potential = U.oneUniformStarSystem(self.mass, self.radius)

        self.graveyard = p.ParticleGraveyardClass(size=current_size)
        self.crest = p.ParticleCrestClass(size=int(current_size), distribution=self.distribution)
        self.crest.boxSize = self.boxSize

        self.crest.generateParticles()

        # from infinity into the potential of the star
        self.crest.velocity = self.potential.scaleVelocityUp(self.crest.position, self.crest.velocity)

    def partIIIrun(self):
        mu = constants.G * self.mass

        position, velocity = self.crest.position.copy(), self.crest.velocity.copy()

        p = Ksolver.will_hit_star_vec(position, velocity, mu, self.radius)

        # orbits that enter the star: Kepler to the surface, harmonic motion inside, out again
        mask = p["willhit"] & ~p["straight_line"]
        self.masks["influenced_crossers"] = mask
        crossersPosition, crossersVelocity, _ = scaling.scaleState(position[mask], velocity[mask],
                                                                   mode="to", mu=mu, L=self.boxSize)
        R = self.radius / self.boxSize
        onStarTime, onStarPosition, onStarVelocity = Ksolver.find_star_crossing(position=crossersPosition,
                                                                                velocity=crossersVelocity,
                                                                                R=R,
                                                                                grav_param=1)
        onStarPosition, onStarVelocity, onStarTime = scaling.scaleState(onStarPosition, onStarVelocity,
                                                                        t=onStarTime, mode="from",
                                                                        mu=mu, L=self.boxSize)
        _, fromStarPosition, fromStarVelocity = Ksolver.iho_next_hit(onStarPosition,
                                                                     onStarVelocity,
                                                                     grav_param=mu,
                                                                     R=self.radius)
        position[mask], velocity[mask] = fromStarPosition, fromStarVelocity
        self.dictionary["crossing_fraction"] = np.sum(p["willhit"]) / len(p["willhit"])

        # all non-radial orbits: first crossing with a box face
        passers = ~p["straight_line"]
        position_scaled, velocity_scaled, _ = scaling.scaleState(position[passers], velocity[passers],
                                                                 mode="to", mu=mu, L=self.boxSize)
        position[passers], velocity[passers], _ = Ksolver.pickTheSolution(position_scaled, velocity_scaled)
        position[passers], velocity[passers], _ = scaling.scaleState(position[passers], velocity[passers],
                                                                     mode="from", mu=mu, L=self.boxSize)

        self.graveyard.position = position
        self.graveyard.velocity = velocity

    def partIVclosing(self, v_bins):
        # out of the potential of the star
        self.crest.velocity = self.potential.scaleVelocityDown(self.crest.position, self.crest.velocity)
        self.graveyard.velocity = self.potential.scaleVelocityDown(self.graveyard.position, self.graveyard.velocity)

        # to the Galactic rest frame
        v = np.array([self.frameVelocity, 0, 0])
        self.crest.velocity = self.crest.velocity + v
        self.graveyard.velocity = self.graveyard.velocity + v

        curr_hist, _ = np.histogram(np.linalg.norm(self.graveyard.velocity, axis=-1),
                                    bins=v_bins,
                                    density=False)
        return curr_hist

    def exportParameters(self):
        d = {"step": self.step,
             "size": self.size,
             "activeSize": self.activeSize,
             "boxSize": self.boxSize,
             "frameVelocity": self.frameVelocity,
             "mass": self.mass,
             "radius": self.radius,
             "totalParticles": self.totalParticles,
             "totalTime": self.time,
             "startTime": str(self.startTime),
             "endTime": str(self.endTime),
             "distributionVelocity": int(self.distributionVelocity)
             }
        self.parametersDictionary = d | self.dictionary

    def partVsavingSimulation(self, hist, v_bins):
        self.time = "NOT SOLVED"        # times of flight are not computed by the analytic solver
        self.endTime = datetime.now()
        self.exportParameters()

        new_dir = directories.make_directory(self.subDirectory, self.defaultDirectory)

        result_dict = {
            "lower_edge": v_bins[:-1],
            "upper_edge": v_bins[1:],
            "values": hist
        }
        df = pd.DataFrame(result_dict)
        df.to_csv(new_dir + "/histogram.txt", sep="\t", index=False)

        with open(new_dir + '/parameters.json', 'w', encoding='utf-8') as f:
            json.dump(self.parametersDictionary, f, ensure_ascii=False, indent=4)
        current, peak = tracemalloc.get_traced_memory()
        print(f"Current memory use: {current / 1024 / 1024:.2f} MB")
        print(f"Peak memory use: {peak / 1024 / 1024:.2f} MB")
        tracemalloc.stop()

    def runSimulation(self):
        # output bins 0, step, ..., v_max, plus [v_max, inf)
        v_bins = np.append(np.arange(0, self.dictionary["v_max"] + self.dictionary["v_step"],
                                     self.dictionary["v_step"]), np.inf)
        centers = np.array(v_bins[:-1] + self.dictionary["v_step"] // 2)
        bin_arg = np.argwhere(centers == self.distributionVelocity)
        hist = np.zeros(len(centers))
        not_same_bins = np.delete(np.array(range(len(centers))), bin_arg)

        chunk_number = int(np.ceil(self.size / self.CHUNK_SIZE))
        chunks_done = 0
        left = self.size
        while left > 0:
            tracemalloc.reset_peak()
            start = time.time()
            current = min(self.CHUNK_SIZE, left)
            left -= current
            self.partIpreparation(current)
            self.partIIIrun()
            new_hist = self.partIVclosing(v_bins)
            print("Fraction leaving the input bin (this chunk):", np.sum(new_hist[not_same_bins]) / np.sum(new_hist))
            hist += new_hist
            print("Fraction leaving the input bin (total):", np.sum(hist[not_same_bins]) / np.sum(hist))

            chunks_done += 1
            print(chunks_done, "/", chunk_number, "chunks done")

            current_mem, peak = tracemalloc.get_traced_memory()
            print(f"Current memory use: {current_mem / 1024 / 1024:.2f} MB")
            print(f"Peak memory use: {peak / 1024 / 1024:.2f} MB")

            end = time.time()
            print("Estimated time left:", time.strftime("%H:%M:%S", time.gmtime(
                ((int(end) - int(start)) * (chunk_number - chunks_done + 1)) % 86400)))

        self.partVsavingSimulation(hist, v_bins)
        return self.parametersDictionary, hist
