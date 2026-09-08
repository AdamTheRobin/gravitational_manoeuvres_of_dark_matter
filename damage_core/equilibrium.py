import numpy as np
from babel.util import missing

import particles as pt

import sys
sys.path.append('../')
from Tools import Distributions


import box
import potential
import stepMethod


class EquilibriumClass(pt.ActiveParticlesClass, pt.ParticleCrestClass):
    def __init__(self, size, distribution, **kwargs):
        pt.ParticleCrestClass.__init__(self, size=size, **kwargs)
        pt.ActiveParticlesClass.__init__(self, size=size)
        self.Distribution = distribution
        self.missingIndexes = np.arange(self.maxSize)
        self.equilibriumReached = False
        self.startPosition = None
        self.startVelocity = None

    def reachEquilibrium(self, *args):
        pass

    def assignPosition(self, *args):
        pass

    def dynamicFilling(self, **kwargs):
        # nesmí operovat s validitou
        if self.maxSize > self.currentSize:
            toFill = self.maxSize - self.currentSize # to maintain constant number of particles
            new_velocity, _ = Distributions.FullAcceptReject(self.Distribution.generateFluxPDF, toFill)
            new_position = self.assignPosition(new_velocity)

            if "boxHalfsize" in kwargs.keys():
                new_position = new_position*kwargs["boxHalfsize"]
            if "potential" in kwargs.keys():
                pot = kwargs["potential"]
                new_velocity = pot.scaleVelocityUp(new_position,new_velocity)

            self.position = np.append(self.position, new_position,axis=0)
            self.velocity = np.append(self.velocity, new_velocity,axis=0)
            self.index = np.append(self.index, self.missingIndexes)
            self.missingIndexes = np.empty(0, dtype=int)
            self.currentSize = self.maxSize


    def clean(self):
        # based on __rshift__ and rightCleanUp
        m = self.maxIndex
        not_validity = np.logical_not(self.validity) # as in rshift
        if not self.equilibriumReached:
            if np.any(not_validity):
                # ty které budou chybět smažu
                toExport = self.range[np.logical_not(self.validity)]
                self.missingIndexes = self.index[toExport]
                indexes = toExport
                self.currentSize -= len(toExport)
                self.position = np.delete(self.position, indexes, axis=0)
                self.velocity = np.delete(self.velocity, indexes, axis=0)
                self.index = np.delete(self.index, indexes, axis=0)


class randomPositionEquilibriumClass(EquilibriumClass):
    def __init__(self, size, distribution, **kwargs):
        EquilibriumClass.__init__(self, size, distribution, **kwargs)

    def assignPosition(self, new_velocity):
        positions = self.Distribution.assignPositionOnEdge(new_velocity)
        return positions

    def assignStartPosition(self):
        self.position = 1-2*np.random.rand(self.maxSize, 3)

    def reachEquilibrium(self, myStepMethod: stepMethod.StepMethod, boxHalfsize):
        areGone = np.zeros(self.maxSize, dtype=bool)
        self.dynamicFilling(boxHalfsize=boxHalfsize)
        self.assignStartPosition()
        self.position = self.position * boxHalfsize
        self.startPosition = self.position
        self.startVelocity = self.velocity

        potent = myStepMethod.potential
        self.velocity = potent.scaleVelocityUp(self.position, self.velocity)
        notValid = np.logical_not(self.validity)
        bigCounter = 0
        smallCounter = 0

        while not np.all(areGone):
            if bigCounter % 100 == 0:
                smallCounter += 1
                self.progresBar(smallCounter, areGone)
            # q = len(set(self.index))
            self.dynamicFilling(potetial = stepMethod.potential, boxHalfsize=boxHalfsize)
            # p = len(set(self.index))
            self.startVelocity[notValid] = self.velocity[notValid]
            self.startPosition[notValid] = self.position[notValid]
            myStepMethod.step(self)
            box.validate(self, boxHalfsize)
            # validityIndexesAreMaybeWrong =
            notValid = np.logical_not(self.validity[self.index])
            areGone = np.logical_or(areGone, np.logical_not(self.validity[self.index])) # správné pořadí -> validity -> funkce
            bigCounter += 1
            self.clean()

        self.dynamicFilling(potetial=stepMethod.potential, boxHalfsize=boxHalfsize)
        self.startVelocity[notValid] = self.velocity[notValid]
        self.startPosition[notValid] = self.position[notValid]

        sortedIndex = np.argsort(self.index)
        self.index = self.index[sortedIndex]
        self.position = self.position[sortedIndex]
        self.velocity = self.velocity[sortedIndex]

        box.validate(self, boxHalfsize)

        print("\r Equilibrium reached!")
        return True

    def progresBar(self, counter, areGone):
        x = ['⣻', '⣽', '⣾', '⣷', '⣯', '⣟', '⡿', '⢿']
        print('\r',
             f"{x[counter % 8]} || it is {np.sum(areGone)} out of {self.maxSize}",
             end='')

if __name__ == '__main__':
    distrib = Distributions.DummyTMBScm(200,500,0)
    equilibrium = randomPositionEquilibriumClass(1000, distrib)
    pot = potential.oneUniformStarSystem(1e5,1)
    stepMethod = stepMethod.staticExplicitEuler(0.1, pot)
    reachEquilibrium = equilibrium.reachEquilibrium(stepMethod, boxHalfsize=1000)

    print("Success!")

    from matplotlib import pyplot as plt

    def plotViews(p: pt.Particles):
        fig, ax = plt.subplots(1, 3)
        ax[0].scatter(equilibrium.position[:, 0], equilibrium.position[:, 1])
        ax[1].scatter(equilibrium.position[:, 1], equilibrium.position[:, 2])
        ax[2].scatter(equilibrium.position[:, 2], equilibrium.position[:, 0])
        plt.show()

    def plot3D(p: pt.Particles):
        fig, ax = plt.subplots(subplot_kw={'projection': '3d'})
        ax.scatter(equilibrium.position[:, 0], equilibrium.position[:, 1], equilibrium.position[:, 2])
        plt.show()

    plotViews(equilibrium)
    plot3D(equilibrium)

