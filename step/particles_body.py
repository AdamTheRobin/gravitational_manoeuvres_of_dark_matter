import numpy as np


class Particles:
    """Fixed-size particle container: positions, velocities, indices and validity flags."""

    def __init__(self, maxSize):
        self.index = np.empty(maxSize, dtype=np.uint)
        self.position = np.empty((maxSize, 3), dtype=float)
        self.velocity = np.empty((maxSize, 3), dtype=float)
        self.validity = np.zeros(maxSize, dtype=bool)
        self.maxIndex = 0
        self.currentSize = 0
        self.range = None
        self.maxSize = maxSize
        self.time = 0
        self.timeMatrix = np.zeros(maxSize, dtype=float)

    def __len__(self):
        return self.currentSize

    def __lshift__(self, other):
        """Refill the invalid slots of self with the next particles from `other` (the crest)."""
        size = self.maxSize
        currsize = self.currentSize
        if currsize < size:
            d = size - currsize
            m = self.maxIndex
            not_validity = np.logical_not(self.validity)
            other.timeMatrix[m:m + d] = d * [other.time]
            self.position[not_validity, :] = other.position[m:m + d, :]
            self.velocity[not_validity, :] = other.velocity[m:m + d, :]
            self.index[not_validity] = other.index[m:m + d]
            self.maxIndex += d
            self.currentSize += d

    def __rshift__(self, other):
        """Move the invalid (escaped) particles of self to `other` (the graveyard)."""
        not_validity = np.logical_not(self.validity)
        if np.any(not_validity):
            toExportIndexes = self.index[not_validity]
            other.timeMatrix[toExportIndexes] = np.sum(not_validity) * [other.time]
            other.velocity[toExportIndexes, :] = self.velocity[not_validity, :]
            other.position[toExportIndexes, :] = self.position[not_validity, :]
            other.index[toExportIndexes] = self.index[not_validity]
            nv = np.sum(not_validity)
            other.currentSize += nv
            self.currentSize -= nv
