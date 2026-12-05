import numpy as np

from particles_body import Particles
from Tools import Distributions


class ParticleCrestClass(Particles):
    """All incoming particles, sampled at once on the box surface."""

    def __init__(self, size, distribution):
        super().__init__(size)
        self.name = 'ParticleCrest'
        self.boxSize = None
        self.Distribution = distribution

    def generateParticles(self):
        self.velocity, _ = Distributions.FullAcceptReject(self.Distribution.generateFluxPDF, self.maxSize)

        self.position = self.assignPosition()
        self.index = np.arange(len(self.position))
        self.maxIndex = len(self.position)

    def assignPosition(self):
        positions = self.Distribution.assignPositionOnEdge(self.velocity, self.boxSize)[0]
        return positions


class ActiveParticlesClass(Particles):
    """Particles currently integrated inside the box."""

    def __init__(self, size):
        self.name = 'ActiveParticles'
        super().__init__(0)
        self.maxSize = size
        self.validity = np.zeros(size, dtype=bool)
        self.range = np.arange(self.maxSize)
        self.position = np.empty((size, 3), dtype=float)
        self.velocity = np.empty((size, 3), dtype=float)
        self.index = np.empty(size, dtype=np.uint)


class ParticleGraveyardClass(Particles):
    """Particles that have left the box, stored by their index."""

    def __init__(self, size):
        self.name = 'ParticleGraveyard'
        super().__init__(0)
        self.position = np.full((size, 3), np.nan, dtype=float)
        self.velocity = np.full((size, 3), np.nan, dtype=float)
        self.index = np.full(size, np.nan, dtype=int)
        self.timeMatrix = np.full(size, np.nan, dtype=float)
        self.currentSize = 0
