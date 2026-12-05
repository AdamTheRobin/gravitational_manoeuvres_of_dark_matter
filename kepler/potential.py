import numpy as np

from constants import G


class oneUniformStarSystem:
    """Homogeneous sphere of mass `mass` and radius `radius`: Keplerian outside, harmonic inside."""

    def __init__(self, mass, radius):
        self.mass = mass
        self.radius = radius
        self.volume = 4 / 3 * np.pi * radius ** 3
        self.density = mass / self.volume

    def scaleVelocityUp(self, position, velocity):
        """Energy conservation from infinity to `position`: |v|^2 -> |v|^2 + 2GM/r."""
        pot = self.potential(position)
        scaling = pot / np.square(np.linalg.norm(velocity, axis=1))
        return np.sqrt(1 + scaling)[:, np.newaxis] * velocity

    def scaleVelocityDown(self, position, velocity):
        """Energy conservation from `position` to infinity: |v|^2 -> |v|^2 - 2GM/r."""
        pot = self.potential(position)
        scaling = pot / np.square(np.linalg.norm(velocity, axis=1))
        return np.sqrt(1 - scaling)[:, np.newaxis] * velocity

    def acceleration(self, position):
        distance = np.linalg.norm(position, axis=1)
        direction = -position / (distance[:, np.newaxis])
        acceleration = G * np.where(distance < self.radius,
                                    4.0 / 3.0 * np.pi * self.density * distance,
                                    self.mass / np.square(distance))
        acceleration = acceleration[:, np.newaxis] * direction
        return acceleration

    def potential(self, position):
        """2GM/r, i.e. twice the (positive) Keplerian potential energy per unit mass."""
        return 2 * G * self.mass / (np.linalg.norm(position, axis=1))
