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

        if tc["crest"]["velocity_distribution"]:
            import matplotlib.pyplot as plt
            import matplotlib

            fig, ax = plt.subplots(1,2)
            ax[0].hist(self.velocity[:, 0] + self.Distribution.V, bins=100)
            norm = np.linalg.norm(self.velocity + np.array([self.Distribution.V, 0, 0]) ,axis=1)
            if np.allclose(norm, np.mean(norm)):
                left = np.min(norm)
                right = np.max(norm)
                if left-right < 0.01:
                    w = 1
                else:
                    w = right-left
                ax[1].bar(np.mean(norm), len(norm), width=w)
                ax[1].set_xlim(0.1*np.mean(norm), 1.9*np.mean(norm))
            else:
                ax[1].hist(norm, bins=100)
            plt.show()

        self.position = self.assignPosition()
        self.index = np.arange(len(self.position))
        self.maxIndex = len(self.position)
        self.currentIndex = len(self.position)

    def assignPosition(self):
        positions = self.Distribution.assignPositionOnEdge(self.velocity, self.boxSize)[0]
        return positions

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
        self.index = np.full(size, np.nan, dtype=int)
        self.timeMatrix = np.full(size, np.nan, dtype=float)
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
