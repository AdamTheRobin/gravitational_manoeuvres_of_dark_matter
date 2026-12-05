class StepMethod:
    def __init__(self, dt, potential):
        self.dt = dt
        self.potential = potential

    def step(self, p):
        raise NotImplementedError


class Yoshida4(StepMethod):
    """Fourth-order symplectic integrator of Yoshida (1990), drift-kick form."""

    def step(self, p):
        w1 = 1.3512071919596576   # =  1/(2 - 2**(1/3))
        w0 = -1.7024143839193153  # = -2**(1/3)/(2 - 2**(1/3))

        c1 = w1 / 2
        c2 = (w0 + w1) / 2
        c3 = c2
        c4 = c1

        d1 = w1
        d2 = w0
        d3 = w1

        dt = self.dt
        a = self.potential.acceleration

        p.position += c1 * dt * p.velocity
        p.velocity += d1 * dt * a(p.position)

        p.position += c2 * dt * p.velocity
        p.velocity += d2 * dt * a(p.position)

        p.position += c3 * dt * p.velocity
        p.velocity += d3 * dt * a(p.position)

        p.position += c4 * dt * p.velocity

        return p
