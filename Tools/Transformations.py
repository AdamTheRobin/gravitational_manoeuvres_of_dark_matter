import numpy as np
from enum import Enum

class FrameType(Enum):
    GALACTIC = 0
    STAR = 1

class Frame():
    def __init__(self, V=0, Frame=FrameType.GALACTIC):
        self.Frame = Frame
        self.V = V

    def ChangeByFrame(self, data: np.array, ToFrame: FrameType, keepFrame=True) -> (np.ndarray, FrameType):
        if ToFrame == None:
            return data
        if ToFrame == self.Frame:
            return data
        oldFrame = self.Frame
        if not keepFrame:
            self.Frame = ToFrame
        match (oldFrame, ToFrame):
            case (FrameType.GALACTIC, FrameType.STAR):
                return self.GalileoTransform(data, -self.V)
            case (FrameType.STAR, FrameType.GALACTIC):
                return self.GalileoTransform(data, self.V)

    def GalileoTransform(self, data, shift):
        if data.shape == (3, 1):
            data[0] = data[0] + shift
            return data
        else:
            data[:, 0] = data[:, 0] + shift
            return data