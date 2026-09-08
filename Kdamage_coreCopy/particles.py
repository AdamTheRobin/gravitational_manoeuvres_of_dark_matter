import numpy as np
from numpy.matlib import empty
from test_checks import tc
#from Tools.Distributions_list import DummyTMBScm
from particles_body import Particles
import sys

sys.path.append('../')
from Tools import Distributions_list
from Tools import Distributions

class ParticleCrestClass(Particles):
    def __init__(self,size,**kwargs):
        super().__init__(size)
        self.name = 'ParticleCrest'
        self.boxSize = None
        self.weights = np.zeros_like(size, dtype=float)
        for key, value in kwargs.items():
            match key:
                case 'distribution':
                    self.assignDistribution(value)
                    if "build" in kwargs.keys():
                        if kwargs["build"]:
                            self.generateParticles()
                case _:
                    pass


    def assignDistribution(self, distribution):
        self.Distribution = distribution

    def assignPositionDistribution(self):
        self.PositionDistribution = self.Distribution.assign_edge(self.Distribution)

    def generateParticles(self):
        self.velocity, _ = Distributions.FullAcceptReject(self.Distribution.generateFluxPDF, self.maxSize)
        self.position, self.face = self.assignPosition()
        self.index = np.arange(len(self.position))
        self.maxIndex = len(self.position)
        self.currentIndex = len(self.position)

    def assignPosition(self):
        positions, face = self.Distribution.assignPositionOnEdge(self.velocity, self.boxSize)
        return positions, face

class ActiveParticlesClass(Particles):
    def __init__(self,size,**kwargs):
        self.name = 'ActiveParticles'
        super().__init__(0)
        self.maxSize = size
        self.currentMaxIndex = -1
        self.validity = np.zeros(size, dtype=bool)
        self.inactiveIndexes = np.arange(self.maxSize)
        self.range = np.arange(self.maxSize)
        self.newOnes = 0
        self.position = np.empty((size, 3), dtype=float)
        self.velocity = np.empty((size, 3), dtype=float)
        self.index = np.empty(size, dtype=np.uint)
        for key, value in kwargs.items():
            pass

    def rightCleanUp(self,indexes):
        #self.position = np.delete(self.position, indexes, axis=0)
        #self.velocity = np.delete(self.velocity, indexes, axis=0)
        #self.index = np.delete(self.index, indexes, axis=0)
        #self.validity = np.delete(self.validity, indexes, axis=0)
        self.currentSize = self.currentSize - len(indexes)
        return self

class ParticleGraveyardClass(Particles):
    def __init__(self,size,**kwargs):
        self.name = 'ParticleGraveyard'
        super().__init__(0)
        self.position = np.full((size, 3),  np.nan, dtype=float)
        self.velocity = np.full((size, 3),  np.nan, dtype=float)
        self.index = np.full(size, -1, dtype=int)
        self.currentSize = 0

class ParticleTracker(Particles):
    def __init__(self,maxSize):
        self.name = 'ParticleTracker'
        super().__init__(maxSize)
        self.indexes = np.empty((self.maxSize,1))
        self.positions = np.empty((self.maxSize,3))

    def __lshift__(self, other):
        self.positions = np.dstack((self.positions, other.position))
        # self.indexes = np.append(self.indexes, other.index, axis=-1)




if __name__ == "__main__":
    # to debug with this packages, it's neccessary to append ../
    # and add all its dependencies in given order !!!
    print("Hello, there!")
    # distribution = DummyTMBScm(200,500,100)
    crest = ParticleCrestClass(1000, distribution=distribution, build=True)
    activeParticles = ActiveParticlesClass(100)
    activeParticles << crest
    graveyard = ParticleGraveyardClass()
    activeParticles >> graveyard
    activeParticles << crest
    activeParticles >> graveyard
    tracker = ParticleTracker(100)
    tracker << activeParticles
