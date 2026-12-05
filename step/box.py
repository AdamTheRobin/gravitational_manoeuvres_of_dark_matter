import numpy as np
import numpy.linalg as la


def validate(particles, box_halfsize: float):
    """Mark particles inside the cube |x|_inf <= box_halfsize as valid."""
    validity = la.norm(particles.position, np.inf, axis=1) <= box_halfsize
    particles.validity = validity
    return validity
