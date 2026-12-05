"""Write a small synthetic manoeuvring_results/ tree (all classes and bins, few particles)
with the production solver, in the format that galactic_scale/ reads.

    python tests/make_test_data.py <output_dir> [particles per bin]"""
import os
import sys
import numpy as np

from common import use_package

use_package("kepler_dask")


def main():
    out = os.path.abspath(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    sys.argv = [sys.argv[0], out]
    import fluxOfSystem as F
    from simulation import Simulation
    from starDictionary import stars

    np.random.seed(6)
    for star in stars:
        for v in F.get_bin_centers(F.v_max, F.my_step):
            args = F.define_kepler_arguments(star, v)
            args["values"]["size"] = [n, "-"]
            sim = Simulation(args=args, stellarType=stars[star], v_max=F.v_max, v_step=F.my_step)
            result = sim.chunk_run(n)
            sim.crossing_fraction = float(result["cf"])
            sim.straight_line_fraction = float(result["sf"])
            sim.partVsavingSimulation(result["hist"], sim.v_bins)
    print(f"synthetic data written to {out}")


if __name__ == "__main__":
    main()
