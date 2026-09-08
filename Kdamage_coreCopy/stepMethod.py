from damage_core import potential
from particles_body import Particles

class StepMethod:
    def __init__(self, dt, potential):
        self.dt = dt
        self.potential = potential

    def step(self, p: Particles):
        pass

class staticExplicitEuler(StepMethod):
    def __init__(self, step: float, potential):
        StepMethod.__init__(self, step, potential)

    def step(self, p: Particles):
        acceleration = self.potential.acceleration(p.position)
        acceleration = acceleration * self.dt
        p.position = p.position + p.velocity * self.dt
        p.velocity = p.velocity + acceleration
        return p

class RungeKuttaNystrom(StepMethod):
    def __init__(self, step: float, potential):
        StepMethod.__init__(self, step, potential)

    def step(self, p: Particles):
        dt = self.dt
        a = self.potential.acceleration  # Získáme funkci pro výpočet akcelerace

        k1v = dt * a(p.position)
        k1x = dt * p.velocity

        k2v = dt * a(p.position + 0.5 * k1x)
        k2x = dt * (p.velocity + 0.5 * k1v)

        k3v = dt * a(p.position + 0.5 * k2x)
        k3x = dt * (p.velocity + 0.5 * k2v)

        k4v = dt * a(p.position + k3x)
        k4x = dt * (p.velocity + k3v)

        p.position = p.position + (k1x + 2 * k2x + 2 * k3x + k4x) / 6
        p.velocity = p.velocity + (k1v + 2 * k2v + 2 * k3v + k4v) / 6

        return p

class Yoshida4(StepMethod):
    def __init__(self, step: float, potential):
        StepMethod.__init__(self, step, potential)


    def step(self, p: Particles):
        w1 = 1.3512071919596576  # =  1/(2 - 2**(1/3))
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

        # Drift–Kick sequence
        p.position += c1 * dt * p.velocity
        p.velocity += d1 * dt * a(p.position)

        p.position += c2 * dt * p.velocity
        p.velocity += d2 * dt * a(p.position)

        p.position += c3 * dt * p.velocity
        p.velocity += d3 * dt * a(p.position)

        p.position += c4 * dt * p.velocity

        return p

