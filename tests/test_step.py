"""Yoshida integrator (step/): a short run and energy conservation."""
import os
import json
import numpy as np

from common import use_package, temp_dir, check, finish

use_package("step")
from simulation import Simulation
from starDictionary import stars
import stepMethod
import potential as U
from particles_body import Particles
import fluxOfSystem


def main():
    # 1. Yoshida4 conserves energy on a single hyperbolic encounter
    star = U.oneUniformStarSystem(stars['G']["mass"], stars['G']["radius"])
    p = Particles(1)
    p.position = np.array([[-5e6, 2e6, 0.0]])        # impact parameter 2e6 km > R_sun: Kepler orbit only
    p.velocity = np.array([[300.0, 0.0, 0.0]])

    def energy(q):
        return 0.5 * np.sum(q.velocity**2) - 0.5 * star.potential(q.position)[0]   # potential() returns 2GM/r
    e0 = energy(p)
    integrator = stepMethod.Yoshida4(10.0, star)
    for _ in range(3000):
        integrator.step(p)
    check("Yoshida4 conserves energy over 3000 steps (rel. < 1e-8)", abs(energy(p) - e0) / abs(e0) < 1e-8,
          f"rel. error {abs(energy(p) - e0) / abs(e0):.2e}")

    # 2. short simulation run
    np.random.seed(3)
    out = temp_dir("step")
    args = {
        "values": {"step": [10, "s"], "size": [400, "-"], "activeSize": [50, "-"], "boxSize": [5e6, "km"],
                   "frameVelocity": [200, "km s^-1"], "mass": [stars['G']["mass"], "kg"],
                   "radius": [stars['G']["radius"], "km"], "distributionVelocity": [250.0, "km/s"]},
        "saveOptions": {"defaultDirectory": out + os.sep, "subDirectory": "velocity250"},
        "id": 0,
    }
    Simulation(args).runSimulation()
    print()
    folder = os.path.join(out, "velocity250")
    expected = ["velocityIn.txt", "velocityOut.txt", "positionIn.txt", "positionOut.txt",
                "indexIn.txt", "indexOut.txt", "TOF.txt", "parameters.json"]
    check("all output files are written", all(os.path.exists(os.path.join(folder, f)) for f in expected))

    v_in = np.loadtxt(os.path.join(folder, "velocityIn.txt"))
    v_out = np.loadtxt(os.path.join(folder, "velocityOut.txt"))
    done = np.all(np.isfinite(v_out), axis=1)
    check("at least `size` particles have left the box", np.sum(done) >= 400, f"{np.sum(done)}")

    # energy at infinity in the stellar frame is conserved: |v_out - U| = |v_in - U|
    U_frame = np.array([200.0, 0, 0])
    speed_in = np.linalg.norm(v_in[done] - U_frame, axis=1)
    speed_out = np.linalg.norm(v_out[done] - U_frame, axis=1)
    # dt = 10 s; the force has a kink at the stellar surface, so orbits through the star are less accurate
    rel = np.max(np.abs(speed_out / speed_in - 1))
    check("stellar-frame speed is conserved for every particle (rel. < 1e-4)", rel < 1e-4, f"max {rel:.2e}")
    print(f"        note: largest relative change of the stellar-frame speed {rel:.1e}")
    check("incoming Galactic speeds equal the bin speed 250 km/s",
          np.allclose(np.linalg.norm(v_in[done], axis=1), 250.0, rtol=1e-9))

    with open(os.path.join(folder, "parameters.json")) as f:
        params = json.load(f)
    check("parameters.json contains the run parameters", params["size"] == 400 and params["totalTime"] > 0)

    # 3. launcher configuration used for the validation
    check("launcher: 136 input bins of 4 km/s up to 544 km/s",
          len(fluxOfSystem.p_space) == 136 and fluxOfSystem.p_space[0] == 2 and fluxOfSystem.p_space[-1] == 542)

    finish()


if __name__ == "__main__":
    main()
