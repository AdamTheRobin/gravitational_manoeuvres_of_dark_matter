"""Sampling of the incoming flux (Tools/)."""
import numpy as np

from common import use_package, check, finish

use_package("kepler_dask")
import Tools.Distributions as Dist


def main():
    np.random.seed(1)
    v, V, n, L = 300.0, 200.0, 20000, 5.0
    dist = Dist.diracCM(v, V)

    u, p = Dist.FullAcceptReject(dist.generateFluxPDF, n)
    check("FullAcceptReject returns the requested number of particles", u.shape == (n, 3), u.shape)
    check("acceptance probabilities lie in (0, 1]", np.all((p > 0) & (p <= 1 + 1e-12)))

    galactic_speed = np.linalg.norm(u + np.array([V, 0, 0]), axis=1)
    check("Galactic speed of every particle equals v", np.allclose(galactic_speed, v, rtol=1e-12))

    speed = np.linalg.norm(u, axis=1)
    check("stellar-frame speeds lie in [|v - V|, v + V]",
          np.all((speed >= abs(v - V) - 1e-9) & (speed <= v + V + 1e-9)))

    # flux-weighted sampling: the mean of |u_x|/|u|_1 is larger than for isotropic directions
    positions, faces = dist.assignPositionOnEdge(u, L)
    check("all entry points lie on the cube surface", np.allclose(np.max(np.abs(positions), axis=1), L))

    on_face = np.isclose(np.abs(positions), L)
    incoming = np.all(np.sign(positions[on_face]) == -np.sign(u[on_face]))
    check("particles enter through the face they move away from (incoming flux)", incoming)

    expected = np.mean(np.abs(u) / np.abs(u).sum(axis=1, keepdims=True), axis=0)
    observed = np.array([np.mean(np.char.startswith(faces, a)) for a in "xyz"])
    check("faces are chosen with probability |u_i| / sum_j |u_j|",
          np.allclose(observed, expected, atol=0.015), f"observed {observed}, expected {expected}")

    finish()


if __name__ == "__main__":
    main()
