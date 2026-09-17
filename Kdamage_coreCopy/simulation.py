from unittest import case

# import h5py

import particles as p
import numpy as np
import stepMethod
import potential as U
import sys
import time

from Kdamage_coreCopy.Ksolver import will_hit_star_vec, pickTheSolution

sys.path.append('../')
import Tools
import Tools.Distributions as Dist
from datetime import datetime
import constants
import Ksolver
import tracemalloc

from test_checks import tc

def oneStep():
    pass

def argumentLoader(*args) -> dict:
    type = args[0]
    match type:
        case "file":
            pass
        case "parser":
            pass
        case "main":
            pass
        case "asCall":
            pass
        case _:
            pass
    arguments = {"i": 0}
    return arguments

class Simulation:
    def __init__(self, args, **kwargs):
        tracemalloc.start()
        self.tof = None
        self.id = args.get("id", None)
        self.distrib    = None
        self.step       = args["values"]["step"][0] # None
        self.potential          = None
        self.startingPosition   = None
        self.size       = args["values"]["size"][0]
        self.activeSize = args["values"]["activeSize"][0]
        self.boxSize    = args["values"]["boxSize"][0] # ! Boxsize is its halflength
        self.frameVelocity  = args["values"]["frameVelocity"][0]
        self.mass       = args["values"]["mass"][0]  # kg
        self.radius     = args["values"]["radius"][0]      # in km https://science.nasa.gov/sun/facts/
        self.lastTime   = 0
        self.progress   = 0
        self.totalParticles = 0
        self.parametersDictionary = {}
        self.distributionVelocity = args["values"]["distributionVelocity"][0]
        self.dictionary = {}
        self.CHUNK_SIZE = 100_000_000
        self.SOLVE_TOF = False
        self.test = args.get("test", False)
        self.test_type = args.get("test_type", False)
        self.test_dict = args.get("test_dict", None)
        self.masks = {}


        if kwargs.get("loadCrest", False):
            # from tkinter import filedialog
            # self.dictionary["pathCrest"] = filedialog.askdirectory()
            self.dictionary["loadCrest"] = kwargs["loadCrest"]

        if kwargs.get("stellarType", False):
            # from tkinter import filedialog
            # self.dictionary["pathCrest"] = filedialog.askdirectory()
            self.dictionary["stellarType"] = kwargs["stellarType"]

        if kwargs.get("v_max", False) and kwargs.get("v_step", False):
            self.dictionary["v_max"] = kwargs["v_max"]
            self.dictionary["v_step"] = kwargs["v_step"]

        keys = list(args["saveOptions"].keys())
        if "defaultDirectory" in keys:
            self.defaultDirectory = args["saveOptions"]["defaultDirectory"]
            self.subDirectory = args["saveOptions"]["subDirectory"]
        self.saveSimulationHere = args["saveOptions"]["saveSimulationHere"]
        self.progress = 0
        self.startTime = datetime.now()
        self.endTime = None

    def makeIntsIntsAgain(self):
        self.size       = int(self.size)
        self.activeSize = int(self.activeSize)
        self.boxSize    = int(self.boxSize)

    def endConditioner(self) :
        return self.graveyard.currentSize <= self.size

    def partIpreparation(self, current_size):
        self.makeIntsIntsAgain()

        self.distribution = Dist.diracCM(self.distributionVelocity, self.frameVelocity)
        self.potential    = U.oneUniformStarSystem(self.mass, self.radius)

        self.activeParticles    = p.ActiveParticlesClass(size=self.activeSize)
        if self.SOLVE_TOF:
            self.graveyard          = p.ParticleGraveyardClass(size=self.activeSize+current_size)
            self.crest = p.ParticleCrestClass(size=int(current_size+self.activeSize), distribution=self.distribution)
        else:
            self.graveyard = p.ParticleGraveyardClass(size=current_size)
            self.crest = p.ParticleCrestClass(size=int(current_size), distribution=self.distribution)
        self.crest.boxSize = self.boxSize

        if self.test:
            import test_package
            test_package.tester(self, "creation")
        else:
            self.crest.generateParticles()

        self.crest.velocity = self.potential.scaleVelocityUp(self.crest.position,self.crest.velocity)

    def partIIIrun(self):
        mu = constants.G * self.mass

        position, velocity = self.crest.position.copy(), self.crest.velocity.copy()

        p = will_hit_star_vec(position, velocity, mu, self.radius)

        import scaling
        mask = p["willhit"] & ~p["straight_line"]
        self.masks["influenced_crossers"] = mask
        crossersPosition, crossersVelocity, _ = scaling.scaleState(position[mask],
                                                                   velocity[mask],
                                                                   problem="Kepler",
                                                                   mode="to",
                                                                   mu=mu,
                                                                   L=self.boxSize)
        R = self.radius/self.boxSize
        onStarTime, onStarPosition, onStarVelocity = Ksolver.find_star_crossing(r=crossersPosition,
                                                                                v=crossersVelocity,
                                                                                R=R,
                                                                                mu=1)
        onStarPosition, onStarVelocity, onStarTime = scaling.scaleState(onStarPosition,
                                                                        onStarVelocity,
                                                                        t=onStarTime,
                                                                        problem="Kepler",
                                                                        mode="from",
                                                                        mu=mu,
                                                                        L=self.boxSize)
        fromStarTime, fromStarPosition, fromStarVelocity = Ksolver.iho_next_hit(onStarPosition,
                                                                                onStarVelocity,
                                                                                mu=mu,
                                                                                R=self.radius)
        # rCheck = np.linalg.norm(fromStarPosition, axis=1)
        # pCheck = will_hit_star_vec(fromStarPosition, fromStarVelocity, mu, self.radius)
        position[mask], velocity[mask] = fromStarPosition, fromStarVelocity
        self.dictionary["crossing_fraction"] = np.sum(p["willhit"]) / len(p["willhit"])
        position_scaled, velocity_scaled, _ = scaling.scaleState(position[~p["straight_line"]],
                                                                 velocity[~p["straight_line"]],
                                                                 problem="Kepler",
                                                                 mode="to",
                                                                 mu=mu,
                                                                 L=self.boxSize)

        position[~p["straight_line"]], velocity[~p["straight_line"]], _ = Ksolver.pickTheSolution(position_scaled,
                                                                                                  velocity_scaled,
                                                                                                  mu=1,
                                                                                                  L=1,
                                                                                                  passers = ~p["straight_line"])
        position[~p["straight_line"]], velocity[~p["straight_line"]], _ = scaling.scaleState(position[~p["straight_line"]],
                                                                                             velocity[~p["straight_line"]],
                                                                                             problem="Kepler",
                                                                                             mode="from",
                                                                                             mu=mu,
                                                                                             L=self.boxSize)

        self.graveyard.position = position
        self.graveyard.velocity = velocity

        if self.test:
            self.test_dict["data"] = {"on_star" :
                                          {
                                              "position" : onStarPosition,
                                              "velocity" : onStarVelocity
                                          },
                                      "from_star" :
                                          {
                                              "position" : fromStarPosition,
                                              "velocity" : fromStarVelocity
                                          },
                                      }

            import test_package
            test_package.tester(self, "in_frame")

    def partIVclosing(self, v_bins):
        # to frame without potential
        self.crest.velocity = self.potential.scaleVelocityDown(self.crest.position, self.crest.velocity)
        self.graveyard.velocity = self.potential.scaleVelocityDown(self.graveyard.position, self.graveyard.velocity)

        # to galactic rest frame
        v = np.array([self.frameVelocity, 0, 0])
        self.crest.velocity = self.crest.velocity + v
        self.graveyard.velocity = self.graveyard.velocity + v

        if self.test:
            if "distribution" in self.test_dict["impact_parameter"]["params"]:
                import test_package
                test_package.tester(self, "distribution")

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
        import directories

        if not self.SOLVE_TOF:
            self.time = "NOT SOLVED"

        self.endTime = datetime.now()
        self.exportParameters()

        new_dir = directories.make_directory(self.subDirectory, self.defaultDirectory)

        if True or (self.dictionary.get("v_max", False) and self.dictionary.get("v_step", False)):
            result_dict = {
                "lower_edge": v_bins[:-1],
                "upper_edge": v_bins[1:],
                "values": hist
            }
            import pandas as pd
            df = pd.DataFrame(result_dict)
            df.to_csv(new_dir + "/histogram.txt", sep="\t", index=False)

            import json
            with open(new_dir + '/parameters.json', 'w', encoding='utf-8') as f:
                json.dump(self.parametersDictionary, f, ensure_ascii=False, indent=4)
            current, peak = tracemalloc.get_traced_memory()
            print(f"Aktuální využití paměti: {current / 1024 / 1024:.2f} MB")
            print(f"PEAK (maximální) využití: {peak / 1024 / 1024:.2f} MB")
            tracemalloc.stop()

    def runSimulation(self):
        def get_bin_centers(v_max, step):
            bins = np.arange(0, v_max + step, step)  # vytvoří [0, 4, 8, ..., 540]
            bins = np.append(bins, np.inf)
            centers = np.array(bins[:-1] + step // 2)  # střední hodnoty mezi hranami
            return bins, centers

        v_bins, centers = get_bin_centers(self.dictionary["v_max"], self.dictionary["v_step"])
        bin_arg = np.argwhere(centers == self.distributionVelocity)
        hist = np.zeros(len(centers))
        not_same_bins = np.array(range(len(centers)))
        not_same_bins = np.delete(not_same_bins, bin_arg)

        SIZES = {"CHUNK": self.CHUNK_SIZE,
                 "CURRENT": 0,
                 "DONE": 0,
                 "LEFT": self.size,
                 "CHUNK_NUMBER": int(np.ceil(self.size / self.CHUNK_SIZE)),
                 "CHUNKS_DONE": 0}
        import time

        times = {}
        while SIZES["LEFT"] > 0:
            tracemalloc.reset_peak()
            times["start"] = time.time()
            SIZES["CURRENT"] = min(SIZES["CHUNK"], SIZES["LEFT"])
            SIZES["LEFT"] -= SIZES["CURRENT"]
            self.partIpreparation(SIZES["CURRENT"])
            self.partIIIrun()
            new_hist = self.partIVclosing(v_bins)
            print("Úspěšnost:", np.sum(new_hist[not_same_bins]) / np.sum(new_hist))
            hist += new_hist
            print("Total efficiency:", np.sum(hist[not_same_bins]) / np.sum(hist))

            SIZES["CHUNKS_DONE"] += 1
            print(SIZES["CHUNKS_DONE"], "/", SIZES["CHUNK_NUMBER"], "chunks done")

            current, peak = tracemalloc.get_traced_memory()
            print(f"Aktuální využití paměti: {current / 1024 / 1024:.2f} MB")
            print(f"PEAK (maximální) využití: {peak / 1024 / 1024:.2f} MB")

            times["end"] = time.time()
            print(time.strftime("%H:%M:%S", time.gmtime(((int(times["end"]) - int(times["start"])) * (
                        SIZES["CHUNK_NUMBER"] - SIZES["CHUNKS_DONE"] + 1)) % 86400)))

        self.partVsavingSimulation(hist, v_bins)
        return self.parametersDictionary, hist

    # 3 parts: I. preparation, II. equilibrium search, III. run, IV. closing

    # Part I.: Preparation
    # import simulationSettings


if __name__ == "__main__":
    import directories
    direc = directories.get_datefile()
    from starDictionary import M, R
    args = {
        "values": {
            "step": [1, "s"],
            "size": [int(1e6), "-"],
            "activeSize": [1, "-"],
            "boxSize": [R*1e5, "km"],
            "frameVelocity": [200, "km s^-1"],
            "mass": [M, "kg"],
            "radius": [R, "km"],
            "distributionVelocity": [400 , "km/s"]
        },
        "tracker": False,
        "saveOptions": {
            "defaultDirectory": rf"../simulation_results/_test_/",
            "subDirectory": "",
            "saveSimulationHere": True
        },
        "statusBar": {
            "enabled": True,
            "bar": None,
        },
        "id": None,
        "test": False,
        "test_type" : "init_velocity_distribution",
        "test_dict" : { "impact_parameter" : {
                            "scale" : "linear",
                            "slice" : "on_down",
                            "params" : [#"plot_creation",
                                        "distribution",
                                        #"plot_2D_in_trajectories",
                                        "plot_3D_trajectories",
                                        ]
                        }
        }
    }

    simulation = Simulation(args, stellarType= "G", v_max=540, v_step=20)
    # simulation.setArgs = argumentLoader()
    simulation.runSimulation()
    print("Done")

