
from unittest import case

# import h5py
from matplotlib import pyplot as plt

import particles as p
import numpy as np
import stepMethod
import potential as U
import sys
import time
sys.path.append('../')
import Tools
import Tools.Distributions as Dist
import equilibrium
import box
from datetime import datetime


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
    def __init__(self, args):
        self.id = args.get("id", None)
        print("Initializing simulation")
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
        self.isTracker = args["tracker"]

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
    def partIpreparation(self):
        self.makeIntsIntsAgain()

        if self.isTracker == True:
            self.tracker = p.ParticleTracker(self.activeSize)

        self.distribution = Dist.diracCM(self.distributionVelocity, self.frameVelocity)
        self.potential    = U.oneUniformStarSystem(self.mass, self.radius)
        self.makeStep     = stepMethod.Yoshida4(self.step, self.potential)

        self.activeParticles    = p.ActiveParticlesClass(size=self.activeSize)
        self.graveyard          = p.ParticleGraveyardClass(size=self.activeSize+self.size)

        self.crest = p.ParticleCrestClass(size=int(self.size+self.activeSize), distribution=self.distribution)
        self.crest.boxSize = self.boxSize

        self.crest.generateParticles()

        self.crest.velocity = self.potential.scaleVelocityUp(self.crest.position,self.crest.velocity)
        self.startingPosition = equilibrium.randomPositionEquilibriumClass(self.activeSize, self.distribution)
        self.activeParticles << self.crest
        # this has tp be commented out if equilibrium is turned off

    def partIIequilibrium(self):
        self.startingPosition.reachEquilibrium(self.makeStep, boxHalfsize=self.boxSize)
        # self.startingPosition >> self.crest
        self.crest.position = np.append(self.startingPosition.position, self.crest.position, axis=0)
        self.crest.velocity = np.append(self.startingPosition.velocity, self.crest.velocity, axis=0)
        # self.crest.index = np.append(self.startingPosition.index, self.crest.index)
        self.crest.index = np.append(np.arange(0,self.activeSize), self.crest.index+self.activeSize)
        self.crest.maxSize = self.crest.maxSize + self.activeSize
        box.validate(self.crest, self.boxSize)

        self.activeParticles << self.crest

        # oprava pro další práci
        self.crest.position[:self.activeSize] = self.startingPosition.startPosition
        self.crest.velocity[:self.activeSize] = self.startingPosition.startVelocity

        # seřadit podle indexů před sloučením indexů i když na tom asi nezáleží :D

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
            self.progress = int(self.graveyard.currentSize/self.size)
            if hasattr(self, 'progress_queue'):
                self.progress_queue.put(self.progress)
            box.validate(self.activeParticles, self.boxSize)
            self.activeParticles >> self.graveyard

        self.time = smallCounter*self.step

        if self.isTracker:
            self.h5_file.close()
        print("\nEnd of simulation")

    def partIVclosing(self):
        # delete unused particles from crest
        if True:
            self.totalParticles = int(self.graveyard.currentSize) + int(self.activeSize)
        else:
            self.totalParticles = int(self.graveyard.currentSize)
            crestIndexes = set(self.crest.index)
            graveyardIndexExists = np.isnan(self.graveyard.index)
            graveyardIndexExists = np.logical_not(graveyardIndexExists)
            graveyardIndexes = self.graveyard.index[graveyardIndexExists]
            gIndexesSet = set(graveyardIndexes)
            indexDifferece = np.array(list(crestIndexes - gIndexesSet))

            # using that crest have to be sorted and have all indexes
            # TODO to ale není pravda, protože jsem je před simulací neseřadil :)
            # ! WARNING už ano :D
            # Link from comment is done by using wikilink format [[documentation.md#Damage Core]]

            self.crest.index    = np.delete(self.crest.index    , indexDifferece, axis=0)
            self.crest.position = np.delete(self.crest.position , indexDifferece, axis=0)
            self.crest.velocity = np.delete(self.crest.velocity , indexDifferece, axis=0)
            self.crest.timeMatrix = np.delete(self.crest.timeMatrix, indexDifferece, axis=0)

            self.graveyard.index = np.delete(self.graveyard.index, indexDifferece, axis=0)
            self.graveyard.position = np.delete(self.graveyard.position, indexDifferece, axis=0)
            self.graveyard.velocity = np.delete(self.graveyard.velocity, indexDifferece, axis=0)
            self.graveyard.timeMatrix = np.delete(self.graveyard.timeMatrix, indexDifferece, axis=0)

            # to frame without potential
        self.crest.velocity = self.potential.scaleVelocityDown(self.crest.position    , self.crest.velocity)
        self.graveyard.velocity = self.potential.scaleVelocityDown(self.graveyard.position, self.graveyard.velocity)

        # to galactic rest frame
        v = np.array([self.frameVelocity,0,0])
        self.crest.velocity     = self.crest.velocity + v
        self.graveyard.velocity = self.graveyard.velocity + v

        # sort velocities
        #crestSort       = np.argsort(self.crest.index)
        #graveyardSort   = np.argsort(self.graveyard.index)

        #self.graveyard.position = self.graveyard.position[graveyardSort]
        #self.graveyard.velocity = self.graveyard.velocity[graveyardSort]
        #self.graveyard.index    = self.graveyard.index[graveyardSort]

        #self.crest.position = self.crest.position[crestSort]
        #self.crest.velocity = self.crest.velocity[crestSort]
        #self.crest.index    = self.crest.index[crestSort]
        self.endTime = datetime.now()
        self.exportParameters()

    def exportParameters(self):
        d = {"step" : self.step,
             "size" : self.size,
             "activeSize" : self.activeSize,
             "boxSize" : self.boxSize,
             "frameVelocity" : self.frameVelocity,
             "mass" : self.mass,
             "radius" : self.radius,
             "totalParticles" : self.totalParticles,
             "totalTime" : self.time,
             "startTime" : str(self.startTime),
             "endTime" : str(self.endTime),
             "distributionVelocity" : self.distributionVelocity,
             }
        self.parametersDictionary = d

    def partVsavingSimulation(self):
        import directories
        new_dir = directories.make_directory(self.subDirectory, self.defaultDirectory)

        velocityIn, velocityOut = (self.crest.velocity, self.graveyard.velocity)
        positionIn, positionOut = (self.crest.position, self.graveyard.position)

        np.savetxt(new_dir+"/velocityIn.txt", velocityIn)
        np.savetxt(new_dir+"/velocityOut.txt", velocityOut)
        np.savetxt(new_dir+"/positionIn.txt", positionIn)
        np.savetxt(new_dir+"/positionOut.txt", positionOut)
        np.savetxt(new_dir+"/indexIn.txt", self.crest.index)
        np.savetxt(new_dir+"/indexOut.txt", self.graveyard.index)
        np.savetxt(new_dir+"/TOF.txt", self.graveyard.timeMatrix-self.crest.timeMatrix)

        import json
        with open(new_dir+'/parameters.json', 'w', encoding='utf-8') as f:
            json.dump(self.parametersDictionary, f, ensure_ascii=False, indent=4)


    def runSimulation(self):
        print("New simulations is starting!")
        print(f"[Simulation {self.id}] runSimulation START")
        self.partIpreparation()
        # self.partIIequilibrium()
        self.partIIIrun()
        self.partIVclosing()
        self.partVsavingSimulation()
        print(f"[Simulation {self.id}] runSimulation END")
        return (self.crest.velocity, self.graveyard.velocity), self.parametersDictionary, (self.crest.position, self.graveyard.position)

    def progresBar(self, counter):
        x = ['⣻', '⣽', '⣾', '⣷', '⣯', '⣟', '⡿', '⢿']

        currTime = time.time()
        deltaTime = currTime - self.lastTime
        progress = int((self.graveyard.currentSize/self.size*100) // 10)

        box = "█"
        space = " "
        self.bar = f" [ {progress * box}{(10 - progress) * space} ], {self.graveyard.currentSize/self.size:.2%} %, {self.graveyard.currentSize} out of {self.size}, "
        self.lastTime = currTime
        if int(self.time) == 0 :
            deltaTime = 1

        self.lastTime = currTime
        start = '\r'
        rotator = f"{x[counter % 8]}"
        if deltaTime > 0:
            dT = 1/(deltaTime/100)
            speed = f"%0.2f/s" % dT
        else:
            dT = "What!?"
            speed = "∞"

        print(start + rotator + self.bar + speed, end="", flush=True)

    # 3 parts: I. preparation, II. equilibrium search, III. run, IV. closing

    # Part I.: Preparation
    #import simulationSettings


if __name__ == "__main__":
    import directories
    direc = directories.get_datefile()
    from starDictionary import M, R
    args = {
        "values": {
            "step": [0.01, "s"],
            "size": [1e3, "-"],
            "activeSize": [100, "-"],
            "boxSize": [1e7, "km"],
            "frameVelocity": [200, "km s^-1"],
            "mass": [M, "kg"],
            "radius": [R, "km"],
            "distributionVelocity": [300 , "km/s"]
        },
        "tracker": False,
        "saveOptions": {
            "defaultDirectory": rf"../simulation_results/kepler_vs_integrator/integrator",
            "subDirectory": "",
            "saveSimulationHere": True
        },
        "statusBar": {
            "enabled": True,
            "bar": None,
        },
        "id": None
    }

    simulation = Simulation(args)
    # simulation.setArgs = argumentLoader()
    simulation.runSimulation()
    print("Done")

