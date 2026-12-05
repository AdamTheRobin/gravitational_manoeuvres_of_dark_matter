"""Galactic evaluation and matrix export (galactic_scale/).

1. synthetic data from the production solver -> evaluation_run.py -> export_matrix.py
2. if <repo>/manoeuvring_results exists: the same on the real data, compared with the paper."""
import os
import sys
import pickle
import subprocess
import numpy as np
import pandas as pd

from common import REPO_ROOT, use_package, temp_dir, check, finish

GALACTIC = os.path.join(REPO_ROOT, "galactic_scale")
use_package("galactic_scale")
from evaluation_toolbox.fluxPressure import flux_pressure
from manoeuvre_data_loader.data_integrity import check_data_integrity
import velocity_distributions.distributions_library as dl


def run(cmd, cwd, env=None, quiet=True):
    full_env = dict(os.environ, PYTHONIOENCODING="utf-8", **(env or {}))
    res = subprocess.run(cmd, cwd=cwd, env=full_env, capture_output=True, text=True, encoding="utf-8")
    if res.returncode != 0 or not quiet:
        print(res.stdout[-3000:])
        print(res.stderr[-3000:])
    return res.returncode


def evaluate_and_export(data_dir, label):
    """Run the evaluation and the export on data_dir; return the result database or None."""
    work = temp_dir(f"eval_{label}")
    result_path = os.path.join(work, "result_database.pkl")
    integrity = check_data_integrity(data_dir)
    check(f"[{label}] data integrity check passes", integrity["ok"], integrity["errors"][:3])

    rc = run([sys.executable, "evaluation_run.py"], GALACTIC,
             env={"GM_DATA_PATH": data_dir, "GM_RESULT_PATH": result_path})
    check(f"[{label}] evaluation_run.py finishes", rc == 0 and os.path.exists(result_path))
    if rc != 0:
        return None
    with open(result_path, "rb") as f:
        db = pickle.load(f)

    P_full = db["operator"]["full"][:, :27]
    check(f"[{label}] columns of P_full sum to 1", np.allclose(P_full.sum(axis=0), 1, atol=1e-12))
    check(f"[{label}] P_bound is the bound part of P_full", np.array_equal(db["operator"]["reduced"], P_full[:27]))
    change = db["change_in_vdf"]["total"]
    check(f"[{label}] particle number is conserved (sum of the change = 0)",
          abs(change.sum()) <= 1e-9 * np.abs(change).max())
    M_halo = db["densities"]["Mtot"] / 1.98841e30
    check(f"[{label}] halo mass M(<200 kpc) = 1.00e12 M_sun (eq. 2.11)", abs(M_halo / 1e12 - 1) < 0.01,
          f"{M_halo:.4e}")

    # export
    export_dir = os.path.join(work, "transition_matrix")
    rc = run([sys.executable, "export_matrix.py", export_dir, result_path], GALACTIC)
    files = ["transition_matrix.npz", "P_bound.csv", "P_full.csv"]
    check(f"[{label}] export_matrix.py writes npz and csv",
          rc == 0 and all(os.path.exists(os.path.join(export_dir, f)) for f in files))
    if rc == 0:
        z = np.load(os.path.join(export_dir, "transition_matrix.npz"))
        check(f"[{label}] exported shapes 27 x 27 and 48 x 27",
              z["P_bound"].shape == (27, 27) and z["P_full"].shape == (48, 27))
        check(f"[{label}] exported matrices equal the database",
              np.array_equal(z["P_full"], P_full) and np.array_equal(z["P_bound"], db["operator"]["reduced"]))
        csv = pd.read_csv(os.path.join(export_dir, "P_full.csv"), index_col=0, float_precision="round_trip")
        check(f"[{label}] CSV values are exact (round trip)", np.array_equal(csv.values, z["P_full"]))
        check(f"[{label}] input-bin centres 10 ... 530 km/s", np.array_equal(z["v_in_centres"], np.arange(10, 531, 20)))
    return db


def main():
    # stand-alone pieces
    V = np.array([100.0, 200.0, 300.0])
    check("flux_pressure matches the closed forms", np.allclose(flux_pressure(V=V, U=200.0), [300, 400, 1550 / 3]))
    for name in ("tMB", "alt", "tsallis", "empirical"):
        centres, probs = dl.get_histogram(name, 20, v_esc=540)
        check(f"velocity distribution '{name}' is normalised", abs(probs.sum() * 20 - 1) < 1e-9, probs.sum() * 20)

    # 1. synthetic data
    data_dir = os.path.join(temp_dir("data"), "manoeuvring_results")
    print("  ...  generating synthetic data (11 classes x 27 bins)")
    rc = run([sys.executable, os.path.join(os.path.dirname(__file__), "make_test_data.py"), data_dir, "2000"],
             os.path.dirname(__file__))
    check("synthetic data generated", rc == 0)
    db = evaluate_and_export(data_dir, "synthetic") if rc == 0 else None
    if db is not None:
        observed = db["stellar_evolution"]["stellar_observation"]["stellar_observation"]
        table1 = {"O": 1.51e5, "B": 1.18e8, "A": 1.81e9, "F": 9.37e9, "G": 1.78e10, "K": 3.90e10,
                  "M": 2.19e11, "BD": 1.0e11, "WD": 1.15e10, "NS": 1.0e9, "BH": 1.2e8}
        check("present-day numbers N_s agree with Table 1 of the paper",
              all(abs(observed[k] / table1[k] - 1) < 0.01 for k in table1),
              {k: f"{observed[k]:.3g}" for k in table1})
        evo = db["stellar_evolution"]["stellar_count_database"]
        check("population histories end at N_s(T_MW)/N_s = 1", all(abs(evo[k]["time_evolution"][-1] - 1) < 1e-9 for k in evo))

    # 2. real data, if present
    real = os.path.join(REPO_ROOT, "manoeuvring_results")
    if os.path.isdir(real):
        db = evaluate_and_export(real, "real data")
        if db is not None:
            P_full = db["operator"]["full"][:, :27]
            f = db["velocity_distribution"]["short"]
            delta = db["integrity"]["v_step"]
            F_moved = np.sum(f * delta * (1 - np.diag(P_full)[:27]))
            check("[real data] redistributed fraction F = 2.1e-7 (eq. 4.1)", abs(F_moved / 2.12e-7 - 1) < 0.02,
                  f"{F_moved:.4e}")
            print(f"        note: F = {F_moved:.4e}, i.e. {F_moved * 1e12:.3e} M_sun")
    else:
        print("  SKIP  real data (no manoeuvring_results/ in the repository)")

    finish()


if __name__ == "__main__":
    main()
