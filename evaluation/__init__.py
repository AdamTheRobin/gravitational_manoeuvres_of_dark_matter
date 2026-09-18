import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy
import sys

import damage_core

sys.path.append('../')
import Tools.Jacobians
import damage_core.constants as constants

import importlib
importlib.reload(damage_core.constants)

class EvaluationClass:
    def __init__(self):
        self.velocityIn = None
        self.velocityOut = None
        self.frameVelocity = None
        self.weightsIn = None
        self.weightsOut = None
        self.speedInNorm = None
        self.speedOutNorm = None

    def loadData(self):
        self.velocityIn = np.loadtxt("../damage_core/velocityIn.txt", delimiter=" ")
        self.velocityOut = np.loadtxt("../damage_core/velocityOut.txt", delimiter=" ")
        self.frameVelocity = 200
        self.weightsIn = np.linalg.norm(self.velocityIn-np.array([self.frameVelocity, 0, 0]), axis=1)
        self.weightsOut = np.linalg.norm(self.velocityIn-np.array([self.frameVelocity, 0, 0]), axis=1)
        self.speedInNorm = np.linalg.norm(self.velocityIn, axis=1)
        self.speedOutNorm = np.linalg.norm(self.velocityOut, axis=1)

    def showDistribution(self):
        fig0, ax0 = plt.subplots(2,2)

        ax0[0,0].hist(self.velocityInNorm, bins=100)
        ax0[0,0].set_title("Velocity In")

        ax0[0,1].hist(self.velocityOutNorm, bins=100)
        ax0[0,1].set_title("Velocity Out")

        ax0[1,0].hist(self.velocityIn[:,0], bins=100)
        ax0[1,0].set_title("Velocity In, x-projection")

        ax0[1,1].hist(self.velocityOut[:,0], bins=100)
        ax0[1,1].set_title("Velocity Out, x-projection")

        plt.show()

    def show2DDistribution(self):
        fig1, ax1 = plt.subplots()
        hist, _, _ = np.histogram2d(self.velocityIn[:,0], self.velocityOut[:,0], bins=100)
        plt.imshow(hist, cmap='hot', interpolation='nearest')
        plt.show()

        fig2, ax2 = plt.subplots()
        ax2.hist(hist, bins=100, stacked=True)

if __name__ == '__main__':
    evaluation = EvaluationClass()
    evaluation.loadData()

    import milkyWay
    MW = milkyWay.MilkyWay()

    def integrand(r, newFunction): # ! WARNING all variables in parsec
        """all variables in parsecs"""
        return MW.NFW(r)*MW.starDistribution(r)*Tools.Jacobians.spherical(r)*newFunction(r)


    def integrandConstant(r):  # ! WARNING all variables in parsec
        """all variables in parsecs"""
        return MW.NFW(r) * MW.starDistribution(r) * Tools.Jacobians.spherical(r)


    import json
    with open('../damage_core/parameters.json', 'r') as file:
        parameters = json.load(file)

    totalParticlesPerStar = parameters['totalParticles']  # count
    time = parameters['totalTime']  # seconds
    activeSize = parameters['activeSize']  # count

    box_length = parameters['boxSize']*constants.km_to_parsec
    print("Flux:", totalParticlesPerStar / time, "/s")
    print("Box length: ",box_length, "pc")
    print("DM weight: ", MW.DarkMatterMass(), "GeV")
    print("DM weight: ", MW.DarkMatterMass()*constants.GeV_to_kg, "kg")
    h = scipy.integrate.quad(lambda u: MW.NFW(u) * Tools.Jacobians.spherical(u), 1e-6, 261.3e3)
    print("DM weight from integration: ", h, "GeV")
    volume = box_length**3           # pc^3
    print("Volume: ", volume, "pc")

    totalStarNumber = scipy.integrate.quad(lambda u: MW.starDistribution(u)*Tools.Jacobians.spherical(u), 1e-6, MW.Rvir)
    print("Total star number:", totalStarNumber) # around 100 bilions stars
    unitPower = totalParticlesPerStar / time / (activeSize / volume) # pc^3 / per star / sec
    print("Unit power: ", unitPower, "pc^3/s/GeV")

    oneEnhancement = scipy.integrate.quad(lambda u: MW.NFW(u)*MW.starDistribution(u)*Tools.Jacobians.spherical(u),
                                            1e-6, 26.8e3)
    print("One enhancement:", oneEnhancement, "GeV/pc^3")
    totalEnhancement = np.array(oneEnhancement)
    totalEnhancement = np.array(totalEnhancement*np.array([unitPower, unitPower]))
    print("Universe age", constants.universeAge, "s")
    totalEnhancement = totalEnhancement * constants.universeAge / MW.DarkMatterMass()
    print("Total enhancement:", totalEnhancement, "[-]")