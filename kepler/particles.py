import numpy as np

from Tools import Distributions


class Particles:
    """Fixed-size container of positions and velocities."""

    def __init__(self, maxSize):
        self.position = np.empty((maxSize, 3), dtype=float)
        self.velocity = np.empty((maxSize, 3), dtype=float)
        self.maxSize = maxSize


class ParticleCrestClass(Particles):
    """All incoming particles, sampled at once on the box surface."""

    def __init__(self, size, distribution):
        super().__init__(size)
        self.boxSize = None
        self.Distribution = distribution

    def generateParticles(self):
        self.velocity, _ = Distributions.FullAcceptReject(self.Distribution.generateFluxPDF, self.maxSize)
        self.position, self.face = self.Distribution.assignPositionOnEdge(self.velocity, self.boxSize)


class ParticleGraveyardClass(Particles):
    """Outgoing particles."""

    def __init__(self, size):
        super().__init__(0)
        self.position = np.full((size, 3), np.nan, dtype=float)
        self.velocity = np.full((size, 3), np.nan, dtype=float)
