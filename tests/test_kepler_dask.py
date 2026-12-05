"""Production solver (kepler_dask/): one chunk directly, then a short run on a local Dask cluster.

Set GM_SKIP_DASK=1 to skip the Dask cluster part."""
import os
import sys
import json
import numpy as np
import pandas as pd

from common import use_package, temp_dir, check, finish

use_package("kepler_dask")


def main():
    out = temp_dir("kepler_dask")
    sys.argv = [sys.argv[0], out]          # fluxOfSystem reads the output directory from the command line
    import fluxOfSystem as F
    from simulation import Simulation
    from starDictionary import stars

    check("launcher: 27 input bins 10 ... 530 km/s",
          list(F.get_bin_centers(F.v_max, F.my_step)) == list(range(10, 531, 20)))
    check("launcher writes to the given output directory",
          F.define_kepler_arguments("G", 250)["save_directory"] == os.path.join(out, "G"))

    # 1. one chunk without Dask, several stellar classes including star crossers
    n = 30000
    for star, v in (("G", 250), ("BH", 30), ("WD", 490), ("O", 10)):
        np.random.seed(5)
        sim = Simulation(args=F.define_kepler_arguments(star, v), stellarType=stars[star], v_max=540, v_step=20)
        result = sim.chunk_run(n)
        check(f"{star}, v = {v}: every particle ends in a histogram bin", result["hist"].sum() == n,
              f"{result['hist'].sum()} of {n}")
        check(f"{star}, v = {v}: fractions in [0, 1]", 0 <= result["cf"] <= 1 and 0 <= result["sf"] <= 1)
        check(f"{star}, v = {v}: 48 output bins (0-940 km/s by 20 plus [940, inf))", len(result["hist"]) == 48)

    # 2. full run on a local Dask cluster
    if os.environ.get("GM_SKIP_DASK"):
        print("  SKIP  Dask cluster run (GM_SKIP_DASK is set)")
    else:
        args = F.define_kepler_arguments("G", 250)
        args["values"]["size"] = [20000, "-"]
        sim = Simulation(args=args, stellarType=stars["G"], v_max=540, v_step=20)
        sim.runSimulation()
        hist_file = os.path.join(out, "G", "histograms", "histogram_GFV250.txt")
        param_file = os.path.join(out, "G", "outputs", "parameters_GFV250.json")
        check("Dask run writes the histogram and parameter files",
              os.path.exists(hist_file) and os.path.exists(param_file))
        hist = pd.read_csv(hist_file, sep="\t")
        with open(param_file) as f:
            params = json.load(f)
        check("Dask run: histogram contains exactly `size` particles", hist["values"].sum() == 20000,
              f"{hist['values'].sum()}")
        check("Dask run: parameters record size, box and crossing fraction",
              params["size"] == 20000 and params["boxSize"] > 0 and 0 <= params["crossing_fraction"] <= 1)

    finish()


if __name__ == "__main__":
    main()
