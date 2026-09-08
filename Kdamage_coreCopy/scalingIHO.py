import numpy as np

def scaleToUnitStar(position, velocity, star):
    factor = 1/star
    scaledPosition = position*factor
    scaledVelocity = velocity*factor
    return scaledPosition, scaledVelocity