import numpy as np

from constants import G
class oneUniformStarSystem:
    def __init__(self, mass, radius):
        self.mass = mass
        self.radius = radius
        self.volume = 4/3*np.pi*radius**3
        self.density = mass/self.volume

    def scaleVelocityUp(self, position, velocity):
        # it has to have 2 arguments because equilibrium needs it dynamically for different operations
        pot = self.potential(position)
        scaling = pot / np.square(np.linalg.norm(velocity, axis=1))
        return np.sqrt(1 + scaling)[:,np.newaxis]*velocity

    def scaleVelocityDown(self, position, velocity):
        pot = self.potential(position)
        scaling = pot / np.square(np.linalg.norm(velocity, axis=1))
        return np.sqrt(1 - scaling)[:, np.newaxis] * velocity

    def acceleration(self, position):
        distance = np.linalg.norm(position, axis=1)
        direction = -position/(distance[:, np.newaxis])
        acceleration = G * np.where(distance < self.radius,
                                4.0 / 3.0 * np.pi * self.density * distance,
                                self.mass/ np.square(distance))
        acceleration = acceleration[:, np.newaxis] * direction
        return acceleration

    def potential(self, position):
        return 2*G*self.mass/(np.linalg.norm(position, axis=1))



if __name__ == "__main__":
    dist = oneUniformStarSystem(mass=1.5e30, radius=10000)
    pos = np.random.rand(2,3)*100000
    vel = np.array([[1000, 0, 0], [100, 0, 0]])
    print(dist.scaleVelocityUp(pos, vel))
    new = dist.scaleVelocityUp(pos, vel)
    print(dist.scaleVelocityDown(pos, new))

