import numpy as np
import numpy.linalg as la
import particles as p

def validate(particles: p.Particles, box_halfsize: float):
    validity = la.norm(particles.position, np.inf, axis=1) <= box_halfsize
    particles.validity = validity
    return validity