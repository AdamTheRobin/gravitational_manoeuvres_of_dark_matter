import numpy as np
import particles
import particles_body
import sys
sys.path.append('../')
from Tools import Sphere

class pivotSearch(particles.ActiveParticlesClass):
    def __init__(self, velocity_space, position_space):
        super().__init__(velocity_space*position_space)
        self.x = None
        self.y = None
        self.velocity_space = velocity_space
        self.position_space = position_space

    def createPositions(self):
        import numpy as np
        # Number of points along each axis
        n_points = self.position_space

        # Generate a grid of points
        x = np.linspace(0, 1, n_points,endpoint=True)
        y = np.linspace(0, 1, n_points,endpoint=True)
        xx, yy = np.meshgrid(x, y)

        # Filter points to keep only those inside the triangle
        triangle_mask = xx + yy <= 1
        triangle_x = xx[triangle_mask]
        triangle_y = yy[triangle_mask]

        self.x = triangle_x
        self.y = triangle_y
        self.z = np.zeros_like(self.x)
        self.position = np.transpose(np.array([self.x, self.y,self.z]))

    def createVelocities(self):
        import numpy as np
        n_points = self.velocity_space

        phi = np.linspace(0, 2*np.pi, n_points,endpoint=True)
        theta = np.linspace(0, 1/2, n_points,endpoint=True)
        theta = np.arccos(1-2*theta)
        theta, phi = np.meshgrid(theta, phi)
        theta = theta.flatten()
        phi = phi.flatten()
        vector = np.array([theta,phi])
        vector = np.transpose(vector)

        vector = Sphere.UnitToCartesian(vector)

        p = vector[:, 0].copy()
        z = vector[:, 2].copy()
        vector[:, 0] = z
        vector[:, 2] = p

        self.velocity = vector

    def createParticles(self):
        self.createPositions()
        self.createVelocities()

        self.pos_size = len(self.position)
        self.vel_size = len(self.velocity)

        self.velocity = np.repeat(self.velocity, self.pos_size, axis=0)
        self.position = np.repeat(self.position, self.vel_size, axis=0)

        self.maxSize = len(self.position)
        self.index = np.arange(self.maxSize)
        self.range = np.arange(self.maxSize)

    def rightCleanUp(self,indexes):
        super().rightCleanUp(indexes)
        self.maxSize = self.maxSize - len(indexes)
        self.range = np.arange(self.maxSize)

    def plotPoints(self):
        import matplotlib.pyplot as plt
        plt.plot([0, 1, 0, 0], [0, 0, 1, 0], 'k-', label='Triangle')  # Triangle edges
        plt.scatter(self.x, self.y, s=10, color='blue', label='Points')
        plt.xlabel('x')
        plt.ylabel('y')
        plt.title('Points Covering an Isosceles Right Triangle')
        plt.axis('equal')
        plt.legend()
        plt.grid()
        plt.show()

if __name__ == '__main__':
    piv = pivotSearch(10,100)
    piv.createParticles()
    import box
    import numpy as np
    import stepMethod

    a = 10000
    piv.position = piv.position*a
    piv.position[:,2] = -a
    pos = piv.position[309399,:]
    vel = piv.velocity[309399,:]
    import potential
    potentialL = potential.oneUniformStarSystem(1e15,10)
    pot = potentialL.potential(piv.position)
    piv.velocity = piv.velocity * pot[:,np.newaxis]

    print(pos)
    print(vel)
    print(np.cross(pos,vel))
    print(np.arccos(np.dot(pos,vel)/np.linalg.norm(pos)/np.linalg.norm(vel))/np.pi*180)
    print(np.arccos(pos[2]*vel[2]/np.linalg.norm(pos)/np.linalg.norm(vel))/np.pi*180)


    stepMaker = stepMethod.staticExplicitEuler(0.1, potentialL)
    graveyard = particles.ParticleGraveyardClass()

    counter = 0
    while piv.position.size is not 0:
        stepMaker.step(piv)
        box.validate(piv, box_halfsize=a)
        piv >> graveyard
        counter += 1

    pos = graveyard.position[309399, :]
    vel = graveyard.velocity[309399, :]

    print(" ")
    print(" ")
    print(" ")
    print(" ")

    print(pos)
    print(vel)
    print(np.cross(pos, vel))
    print(np.arccos(np.dot(pos, vel) / np.linalg.norm(pos) / np.linalg.norm(vel)) / np.pi * 180)
    print(np.arccos(pos[2] * vel[2] / np.linalg.norm(pos) / np.linalg.norm(vel)) / np.pi * 180)

    print("Waint 309399")