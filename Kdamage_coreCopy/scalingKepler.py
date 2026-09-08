import numpy as np

def KscaleToUnitBox(position, velocity, boxLength):
    factor = 1/boxLength
    scaledPosition = position * factor
    scaledVelocity = velocity * 1/np.sqrt(factor)
    return scaledPosition, scaledVelocity

def KupscaleTime(time, boxLength):
    factor = boxLength
    return time * factor**(3/2)

def KupscaleToBox(position, velocity, time, boxLength):
    factor = boxLength
    scaledPosition = position * factor
    scaledVelocity = velocity * 1/np.sqrt(factor)
    scaledTime = time * factor**(3/2)
    return scaledPosition, scaledVelocity, scaledTime

