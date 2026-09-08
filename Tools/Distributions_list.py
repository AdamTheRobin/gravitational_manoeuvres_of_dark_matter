import numpy as np
from numpy.linalg import norm
# import scipy

import sys

sys.path.append('../Tools')
from Sphere import *
from Distributions_core import *


class diracCM(DistributionClass):
    def __init__(self, v, V):
        self.v = v
        self.V = V
        self.fluxMax = 1#(v_max + V)
        # print(self.Normalisation)

    def __call__(self, *args, **kwds):
    #    print(self.FluxProbabilityFunction)
        return True

    def generateVelocityVector(self, n):
        # * it should always satisfy theta function in pdfFlux
        cos_theta = np.random.uniform(-1, 1, n)
        theta = np.arccos(cos_theta)
        # x = uniformlyCoveredSphere(n, l)-np.array([self.V,0,0])
        #x = radialyCoveredSphere(n, l)
        return theta, cos_theta

    def pdfFlux(self, vel):
        return np.linalg.norm(vel, axis=1, ord=1)/(self.V + self.v * np.sqrt(3))

    def generateFluxPDF(self, n):
        theta, cos_theta = self.generateVelocityVector(n)
        phis = np.random.uniform(0, 2*np.pi, n)
        x = self.v*np.cos(theta)-self.V
        y = self.v*np.sin(theta)*np.cos(phis)
        z = self.v*np.sin(theta)*np.sin(phis)
        o = np.array([x,y,z])
        o = np.swapaxes(o, 0, 1)
        p = self.pdfFlux(o)
        return p, o

    def assignPositionOnEdge(self, velocity, boxSize=1):
        X, Y, Z = 0, 1, 2

        probabilityNormalisation = np.linalg.norm(velocity, axis=1, ord=1)
        probability = np.abs(velocity) / probabilityNormalisation[:,np.newaxis] # je ve tvaru (n) -> (n,1)
        sign = np.sign(velocity)

        #### opravt, tohle je rozhodně špatně)
        # https://stackoverflow.com/questions/40474436/how-to-apply-numpy-random-choice-to-a-matrix-of-probability-values-vectorized-s
        c = probability.cumsum(axis=1)
        u = np.random.rand(len(c), 1)
        edge_red = (u < c).argmax(axis=1)

        x_indexes = np.where(edge_red == X, True, False) # to kde jsou x
        y_indexes = np.where(edge_red == Y, True, False) # to kde jsou y
        z_indexes = np.where(edge_red == Z, True, False) # to kde jsou z

        flip = np.ones(len(sign))
        flip[x_indexes] = sign[x_indexes, X]
        flip[y_indexes] = sign[y_indexes, Y]
        flip[z_indexes] = sign[z_indexes, Z]

        # translation
        up_down = [0, 0, 1]
        #down_vector = [0, 0, -1]
        #left_right = [-1, 0, 0]
        right_left = [1, 0, 0]
        back_front = [0, 1, 0]
        #front_vector = [0, -1, 0]

        translation = np.zeros_like(velocity)
        translation[x_indexes] = right_left
        translation[y_indexes] = back_front
        translation[z_indexes] = up_down

        # lučina spread
        up_vector = [1, 1, 0]
        down_vector = up_vector
        left_vector = [0, 1, 1]
        right_vector = left_vector
        back_vector = [1, 0, 1]
        front_vector = back_vector

        spread = np.zeros_like(velocity)
        spread[x_indexes] = right_vector
        spread[y_indexes] = front_vector
        spread[z_indexes] = down_vector

        weight_sampling = False
        if weight_sampling:
            #from scipy.stats import truncnorm
            #positions = truncnorm.rvs(-boxSize, boxSize, loc=0, scale=boxSize/10, size=velocity.shape)
            #weight = truncnorm.pdf(positions, -boxSize, boxSize, loc=0, scale=boxSize/10)
            #weight = np.prod(weight, axis=1)
            #positions = -(positions*spread + translation*flip[:,np.newaxis]*boxSize)
            pass
        else:
            positions = 1-2*np.random.rand(*velocity.shape)
            positions = -(positions*spread + translation*flip[:,np.newaxis])*boxSize
            weight = np.ones_like(positions.shape[0])

        face = np.array(len(flip)*[""], dtype="<U2")
        face[x_indexes & (flip>0)] = "x+"
        face[y_indexes & (flip>0)] = "y+"
        face[z_indexes & (flip>0)] = "z+"
        face[x_indexes & (flip<0)] = "x-"
        face[y_indexes & (flip<0)] = "y-"
        face[z_indexes & (flip<0)] = "z-"

        return positions, face


    def WEIRDassignPositionOnEdge(self, velocity, boxSize=1):
        X, Y, Z = 0, 1, 2

        probabilityNormalisation = np.linalg.norm(velocity, axis=1, ord=1)
        probability = np.abs(velocity) / probabilityNormalisation[:, np.newaxis]  # je ve tvaru (n) -> (n,1)
        sign = np.sign(velocity)

        #### opravt, tohle je rozhodně špatně)
        # https://stackoverflow.com/questions/40474436/how-to-apply-numpy-random-choice-to-a-matrix-of-probability-values-vectorized-s
        c = probability.cumsum(axis=1)
        u = np.random.rand(len(c), 1)
        edge_red = (u < c).argmax(axis=1)

        x_indexes = np.where(edge_red == X, True, False)  # to kde jsou x
        y_indexes = np.where(edge_red == Y, True, False)  # to kde jsou y
        z_indexes = np.where(edge_red == Z, True, False)  # to kde jsou z

        flip = np.ones(len(sign))
        flip[x_indexes] = sign[x_indexes, X]
        flip[y_indexes] = sign[y_indexes, Y]
        flip[z_indexes] = sign[z_indexes, Z]

        face = np.empty_like(flip, dtype=str)
        xplus_mask = (x_indexes) & (flip == 1)
        xminus_mask = (x_indexes) & (flip == -1)
        yplus_mask = (y_indexes) & (flip == 1)
        yminus_mask = (y_indexes) & (flip == -1)
        zplus_mask = (z_indexes) & (flip == 1)
        zminus_mask = (z_indexes) & (flip == -1)
        face = np.where(xplus_mask,  "x+", face)
        face = np.where(xminus_mask, "x-", face)
        face = np.where(yplus_mask,  "y+", face)
        face = np.where(yminus_mask, "y-", face)
        face = np.where(zplus_mask,  "z+", face)
        face = np.where(zminus_mask, "z-", face)

        import impact_sample
        R0_result, W_result, B_result = impact_sample.process_vector_arrays_single_sample(velocity, face)

        # translation
        up_down = [0, 0, 1]
        # down_vector = [0, 0, -1]
        # left_right = [-1, 0, 0]
        right_left = [1, 0, 0]
        back_front = [0, 1, 0]
        # front_vector = [0, -1, 0]

        translation = np.zeros_like(velocity)
        translation[x_indexes] = right_left
        translation[y_indexes] = back_front
        translation[z_indexes] = up_down

        # lučina spread
        up_vector = [1, 1, 0]
        down_vector = up_vector
        left_vector = [0, 1, 1]
        right_vector = left_vector
        back_vector = [1, 0, 1]
        front_vector = back_vector

        spread = np.zeros_like(velocity)
        spread[x_indexes] = right_vector
        spread[y_indexes] = front_vector
        spread[z_indexes] = down_vector

        weight_sampling = False
        if weight_sampling:
            from scipy.stats import truncnorm
            positions = truncnorm.rvs(-boxSize, boxSize, loc=0, scale=boxSize / 10, size=velocity.shape)
            weight = truncnorm.pdf(positions, -boxSize, boxSize, loc=0, scale=boxSize / 10)
            weight = np.prod(weight, axis=1)
            positions = -(positions * spread + translation * flip[:, np.newaxis] * boxSize)
        else:
            positions = 1 - 2 * np.random.rand(*velocity.shape)
            positions = -(positions * spread + translation * flip[:, np.newaxis]) * boxSize
            weight = np.ones_like(positions.shape[0])

        return positions, weight

if __name__ == '__main__':
   pass