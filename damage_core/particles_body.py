import numpy as np
from matplotlib.pyplot import pause


class Particles:
    def __init__(self, maxSize):
        self.index = np.empty(maxSize, dtype=np.uint)
        self.position = np.empty((maxSize, 3), dtype=float)
        self.velocity = np.empty((maxSize, 3), dtype=float)
        self.validity = np.zeros(maxSize, dtype=bool)
        self.minIndex = 0
        self.maxIndex = 0
        self.currentSize = 0
        self.range = None
        self.maxSize = maxSize
        self.time = 0
        self.timeMatrix = np.zeros(maxSize, dtype=float)

    def __getitem__(self, key):
        if isinstance(key, slice):
            item = np.column_stack([self.position, self.velocity])
            return item.__getitem__(key)
        elif key == 'pos':
            return self.position
        elif key == 'vel':
            return self.velocity
        elif key == 'index':
            return self.index
        else:
            Warning("GetItem is wrong in particles")

    def DummyFillUp(self):
        self.position = np.ones((self.maxSize, 3), np.float64) * 10
        self.velocity = np.ones((self.maxSize, 3), dtype=np.float64) * 100
        self.index = np.arange(self.maxSize, dtype=np.uint)
        self.maxIndex = self.maxSize
        self.currentSize = self.maxSize

    def __len__(self):
        return self.currentSize

    def leftCleanUp(self):
        pass

    def rightCleanUp(self, indexes):
        self.currentSize -= len(indexes)

    def __lshift__(self, other):
        size = self.maxSize
        currsize = self.currentSize
        if currsize < size:
            d = size - currsize
            m = self.maxIndex
            # curMaxIndex = self.curMaxIndex
            not_validity = np.logical_not(self.validity)
            other.timeMatrix[m:m+d] = d*[other.time]
            self.position[not_validity, :] = other.position[m:m + d, :]
            self.velocity[not_validity, :] = other.velocity[m:m + d, :]
            self.index[not_validity] = other.index[m:m + d]
            self.maxIndex += d
            self.currentSize += d
            self.newOnes = d
            other.leftCleanUp() # ToDo Tohle je potřeba dodělat

    def __rshift__(self, other):
        # for transport to graveyard
        not_validity = np.logical_not(self.validity)
        if np.any(not_validity):
            toExportIndexes = self.index[not_validity]
            other.timeMatrix[toExportIndexes] = np.sum(not_validity)*[other.time]
            other.velocity[toExportIndexes,:] = self.velocity[not_validity,:]
            other.position[toExportIndexes,:] = self.position[not_validity,:]
            other.index[toExportIndexes] = self.index[not_validity]
            nv = np.sum(not_validity)
            other.currentSize += nv
            self.currentSize -= nv
            #self.rightCleanUp(toExport)

    def __call__(self, *args, **kwargs):
        return self.index


class Tracker:
    def __init__(self, **kwargs):
        self.particles = {}
        if kwargs is not None:
            for key, value in kwargs.items():
                match key:
                    case 'indexWise':
                        self.setupAddIndexWise(value)
                    case 'indexDatabase':
                        self.setupAddIndexDatabase(value)
                    case 'both':
                        if isinstance(value, tuple):
                            crestSize = value[0]
                            activeSize = value[1]
                            self.setupBoth(crestSize, activeSize)

    def setupAddIndexWise(self,value):
        for i in range(value):
            self.particles[i] = {'pos': np.array([]), 'vel': np.array([])}
        self.__lshift__ = self.addIndexWise

    def setupAddIndexDatabase(self,activeSize):
        self.positions = np.empty((activeSize, 3), dtype=float)
        self.velocities = np.empty((activeSize, 3), dtype=float)
        self.index = np.empty((activeSize, 3), dtype=np.uint)
        self.__lshift__ = self.addIndexDatabase

    def setupBoth(self, crestSize, activeSize):
        self.setupAddIndexWise(crestSize)
        self.setupAddIndexDatabase(activeSize)
        self.__lshift__ = self.addBothTypes

    def addIndexWise(self, source: Particles):
        for i, j in zip(source.index, range(source.currentSize)):
            self.particles[i]['pos'] = np.append(self.particles[i]['pos'], source.position[j, :], axis=0)
            self.particles[i]['vel'] = np.append(self.particles[i]['vel'], source.velocity[j, :], axis=0)

    def addIndexDatabase(self, source: Particles):
        self.positions = np.append(self.positions, source.position, axis=1)
        self.velocities = np.append(self.velocities, source.velocity, axis=1)
        self.index = np.append(self.index, source.index, axis=1)

    def addBothTypes(self,source):
        self.addIndexWise(source)
        self.addIndexDatabase(source)

if __name__ == "__main__":
    ### debugování základních vlastností trackeru a částic

    t = Tracker(size=100)
    A = Particles(100)
    B = Particles(50)
    A.DummyFillUp()
    B.DummyFillUp()
    B.maxSize = 99
    B << A
    print(B)
    B.maxSize = 100
    B << A
    print(B)
    t << B

    # print(t.particles)

