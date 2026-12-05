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
from datetime import datetime

import numpy as np

import particles as p
import stepMethod
import potential as U
import Tools.Distributions as Dist
import box
import directories


class Simulation:
    """Time-stepping simulation of dark matter particles crossing a box around one star
    (fourth-order symplectic Yoshida integrator)."""

    def __init__(self, args):
        self.id = args.get("id", None)
        print("Initializing simulation")
        self.step = args["values"]["step"][0]
        self.potential = None
        self.size = args["values"]["size"][0]
        self.activeSize = args["values"]["activeSize"][0]
        self.boxSize = args["values"]["boxSize"][0]          # half-length of the box [km]
        self.frameVelocity = args["values"]["frameVelocity"][0]
        self.mass = args["values"]["mass"][0]                # [kg]
        self.radius = args["values"]["radius"][0]            # [km]
        self.lastTime = 0
        self.totalParticles = 0
        self.parametersDictionary = {}
        self.distributionVelocity = args["values"]["distributionVelocity"][0]

        self.defaultDirectory = args["saveOptions"]["defaultDirectory"]
        self.subDirectory = args["saveOptions"]["subDirectory"]
        self.startTime = datetime.now()
        self.endTime = None

    def makeIntsIntsAgain(self):
        self.size = int(self.size)
        self.activeSize = int(self.activeSize)
        self.boxSize = int(self.boxSize)

    def endConditioner(self):
        return self.graveyard.currentSize <= self.size

    def partIpreparation(self):
        self.makeIntsIntsAgain()

        self.distribution = Dist.diracCM(self.distributionVelocity, self.frameVelocity)
        self.potential = U.oneUniformStarSystem(self.mass, self.radius)
        self.makeStep = stepMethod.Yoshida4(self.step, self.potential)

        self.activeParticles = p.ActiveParticlesClass(size=self.activeSize)
        self.graveyard = p.ParticleGraveyardClass(size=self.activeSize + self.size)

        self.crest = p.ParticleCrestClass(size=int(self.size + self.activeSize), distribution=self.distribution)
        self.crest.boxSize = self.boxSize

        self.crest.generateParticles()

        # from infinity into the potential of the star
        self.crest.velocity = self.potential.scaleVelocityUp(self.crest.position, self.crest.velocity)
        self.activeParticles << self.crest

    def partIIIrun(self):
        self.time = 0
        counter = int(0)
        smallCounter = int(0)
        self.progresBar(counter)
        while self.endConditioner():
            self.time += self.step
            self.crest.time = self.time
            self.graveyard.time = self.time
            self.activeParticles << self.crest
            self.makeStep.step(p=self.activeParticles)
            self.progresBar(counter)
            smallCounter += 1
            if smallCounter % 1000 == 0:
                self.progresBar(counter)
                counter += 1
            box.validate(self.activeParticles, self.boxSize)
            self.activeParticles >> self.graveyard

        self.time = smallCounter * self.step
        print("\nEnd of simulation")

    def partIVclosing(self):
        self.totalParticles = int(self.graveyard.currentSize) + int(self.activeSize)

        # out of the potential of the star
        self.crest.velocity = self.potential.scaleVelocityDown(self.crest.position, self.crest.velocity)
        self.graveyard.velocity = self.potential.scaleVelocityDown(self.graveyard.position, self.graveyard.velocity)

        # to the Galactic rest frame
        v = np.array([self.frameVelocity, 0, 0])
        self.crest.velocity = self.crest.velocity + v
        self.graveyard.velocity = self.graveyard.velocity + v

        self.endTime = datetime.now()
        self.exportParameters()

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
             "distributionVelocity": self.distributionVelocity,
             }
        self.parametersDictionary = d

    def partVsavingSimulation(self):
        new_dir = directories.make_directory(self.subDirectory, self.defaultDirectory)

        np.savetxt(new_dir + "/velocityIn.txt", self.crest.velocity)
        np.savetxt(new_dir + "/velocityOut.txt", self.graveyard.velocity)
        np.savetxt(new_dir + "/positionIn.txt", self.crest.position)
        np.savetxt(new_dir + "/positionOut.txt", self.graveyard.position)
        np.savetxt(new_dir + "/indexIn.txt", self.crest.index)
        np.savetxt(new_dir + "/indexOut.txt", self.graveyard.index)
        np.savetxt(new_dir + "/TOF.txt", self.graveyard.timeMatrix - self.crest.timeMatrix)

        with open(new_dir + '/parameters.json', 'w', encoding='utf-8') as f:
            json.dump(self.parametersDictionary, f, ensure_ascii=False, indent=4)

    def runSimulation(self):
        print(f"[Simulation {self.id}] runSimulation START")
        self.partIpreparation()
        self.partIIIrun()
        self.partIVclosing()
        self.partVsavingSimulation()
        print(f"[Simulation {self.id}] runSimulation END")
        return (self.crest.velocity, self.graveyard.velocity), self.parametersDictionary, \
            (self.crest.position, self.graveyard.position)

    def progresBar(self, counter):
        x = ['⣻', '⣽', '⣾', '⣷', '⣯', '⣟', '⡿', '⢿']

        currTime = time.time()
        deltaTime = currTime - self.lastTime
        progress = int((self.graveyard.currentSize / self.size * 100) // 10)

        bar = f" [ {progress * '█'}{(10 - progress) * ' '} ], {self.graveyard.currentSize / self.size:.2%}, " \
              f"{self.graveyard.currentSize} out of {self.size}, "
        if int(self.time) == 0:
            deltaTime = 1
        self.lastTime = currTime
        speed = "%0.2f/s" % (100 / deltaTime) if deltaTime > 0 else "inf"

        print('\r' + x[counter % 8] + bar + speed, end="", flush=True)
