"""Analytic solver in one process (kepler/): short runs, including star crossers."""
import os
import json
import numpy as np
import pandas as pd

from common import use_package, temp_dir, check, finish

use_package("kepler")
import sys
sys.argv = [sys.argv[0]]            # fluxOfSystem reads its mode from the command line
import fluxOfSystem as F
from simulation import Simulation
from starDictionary import stars


def main():
    np.random.seed(4)
    out = temp_dir("kepler")
    n = 20000
    for star, v in (("G", 250), ("BH", 30), ("WD", 490)):
        args = F.define_kepler_arguments(star, v)
        args["values"]["size"] = [n, "-"]
        args["saveOptions"]["defaultDirectory"] = os.path.join(out, f"{star}{v}") + os.sep
        Simulation(args=args, stellarType=stars[star], v_max=540, v_step=20).runSimulation()

        folder = os.path.join(out, f"{star}{v}")
        hist = pd.read_csv(os.path.join(folder, "histogram.txt"), sep="\t")
        with open(os.path.join(folder, "parameters.json")) as f:
            params = json.load(f)
        check(f"{star}, v = {v}: every particle ends in a histogram bin", hist["values"].sum() == n,
              f"{hist['values'].sum()} of {n}")
        check(f"{star}, v = {v}: output bins 0-540 km/s by 20 plus [540, inf)",
              len(hist) == 28 and hist["upper_edge"].iloc[-1] == np.inf)
        check(f"{star}, v = {v}: crossing fraction recorded", 0 <= params["crossing_fraction"] <= 1)

    # validation mode uses the box and binning of step/fluxOfSystem.py
    a = F.define_validation_arguments("G", 250)
    check("validation mode: same box half-length and sample size as the Yoshida run",
          a["values"]["boxSize"][0] == 5e6 and a["values"]["size"][0] == 100000)
    check("validation mode writes to kepler_vs_integrator_densely/kepler/bin<v>/",
          a["saveOptions"]["defaultDirectory"].rstrip("/\\").endswith(os.path.join("kepler_vs_integrator_densely", "kepler", "bin250")))

    finish()


if __name__ == "__main__":
    main()
