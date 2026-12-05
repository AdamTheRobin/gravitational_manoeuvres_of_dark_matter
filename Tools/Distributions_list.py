import numpy as np

from Distributions_core import DistributionClass


class diracCM(DistributionClass):
    """Monoenergetic, isotropic dark matter of Galactic speed v, seen from a star moving
    with speed V along +x (stellar-frame velocity u = v n - V e_x)."""

    def __init__(self, v, V):
        self.v = v
        self.V = V

    def generateVelocityVector(self, n):
        """Isotropic directions: cos(theta) uniform on [-1, 1]."""
        cos_theta = np.random.uniform(-1, 1, n)
        theta = np.arccos(cos_theta)
        return theta, cos_theta

    def pdfFlux(self, vel):
        """Flux weight through the cube faces, |u_x| + |u_y| + |u_z|, normalised by its maximum V + sqrt(3) v."""
        return np.linalg.norm(vel, axis=1, ord=1) / (self.V + self.v * np.sqrt(3))

    def generateFluxPDF(self, n):
        theta, cos_theta = self.generateVelocityVector(n)
        phis = np.random.uniform(0, 2 * np.pi, n)
        x = self.v * np.cos(theta) - self.V
        y = self.v * np.sin(theta) * np.cos(phis)
        z = self.v * np.sin(theta) * np.sin(phis)
        o = np.array([x, y, z])
        o = np.swapaxes(o, 0, 1)
        p = self.pdfFlux(o)
        return p, o

    def assignPositionOnEdge(self, velocity, boxSize=1):
        """Entry point on the surface of the cube [-boxSize, boxSize]^3.

        The face perpendicular to axis i is chosen with probability |u_i| / sum_j |u_j|
        (flux through that face), on the side the particle comes from; the position on
        the face is uniform. Returns (positions, face label such as "x+")."""
        X, Y, Z = 0, 1, 2

        probabilityNormalisation = np.linalg.norm(velocity, axis=1, ord=1)
        probability = np.abs(velocity) / probabilityNormalisation[:, np.newaxis]   # (n, 3)
        sign = np.sign(velocity)

        # vectorised choice of one axis per row with the probabilities above
        c = probability.cumsum(axis=1)
        u = np.random.rand(len(c), 1)
        edge_red = (u < c).argmax(axis=1)

        x_indexes = np.where(edge_red == X, True, False)
        y_indexes = np.where(edge_red == Y, True, False)
        z_indexes = np.where(edge_red == Z, True, False)

        flip = np.ones(len(sign))
        flip[x_indexes] = sign[x_indexes, X]
        flip[y_indexes] = sign[y_indexes, Y]
        flip[z_indexes] = sign[z_indexes, Z]

        # normal of the chosen face
        up_down = [0, 0, 1]
        right_left = [1, 0, 0]
        back_front = [0, 1, 0]

        translation = np.zeros_like(velocity)
        translation[x_indexes] = right_left
        translation[y_indexes] = back_front
        translation[z_indexes] = up_down

        # in-plane directions of the chosen face
        down_vector = [1, 1, 0]
        right_vector = [0, 1, 1]
        front_vector = [1, 0, 1]

        spread = np.zeros_like(velocity)
        spread[x_indexes] = right_vector
        spread[y_indexes] = front_vector
        spread[z_indexes] = down_vector

        positions = 1 - 2 * np.random.rand(*velocity.shape)
        positions = -(positions * spread + translation * flip[:, np.newaxis]) * boxSize

        face = np.array(len(flip) * [""], dtype="<U2")
        face[x_indexes & (flip > 0)] = "x+"
        face[y_indexes & (flip > 0)] = "y+"
        face[z_indexes & (flip > 0)] = "z+"
        face[x_indexes & (flip < 0)] = "x-"
        face[y_indexes & (flip < 0)] = "y-"
        face[z_indexes & (flip < 0)] = "z-"

        return positions, face
