"""Export the Galactic transition matrix P from result_database.pkl to portable files.

    cd galactic_scale && python export_matrix.py [output_dir] [result_database.pkl]

Writes (default output_dir: galactic_scale/transition_matrix/):
    transition_matrix.npz         all arrays below
    P_bound.csv                   27 x 27 matrix P_oi of eq. (2.14), bound output bins only
    P_full.csv                    48 x 27 matrix P^full(v_o | v_i) of eq. (2.12), all output bins

Convention: rows are OUTPUT bins v_o, columns are INPUT bins v_i, so that f' = P f
(eqs. 2.15-2.16), with f the binned speed distribution (probability per km/s or per bin,
the matrix is the same). Every column of P_full sums to 1; P_bound is P_full without the
rows v_o >= v_esc and is not renormalised (the missing probability has escaped the Galaxy).
The last output bin [940, inf) is kept for completeness; it is empty in the published run.
"""
import os
import sys
import pickle

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
database_path = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.join(here, "result_database.pkl")
output_dir = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(here, "transition_matrix")

with open(database_path, "rb") as f:
    database = pickle.load(f)

edges = np.asarray(database["integrity"]["edges"], dtype=float)       # output edges, last one is inf
v_step = float(database["integrity"]["v_step"])
operator_full = np.asarray(database["operator"]["full"], dtype=float)  # (n_out, n_out), rows = output
P_bound = np.asarray(database["operator"]["reduced"], dtype=float)     # (n_in, n_in)
n_in = P_bound.shape[0]

P_full = operator_full[:, :n_in]                                       # only real input bins
v_in_edges = edges[:n_in + 1]
v_in_centres = v_in_edges[:-1] + v_step / 2
v_out_edges = edges
v_out_centres = np.where(np.isfinite(v_out_edges[1:]), v_out_edges[:-1] + v_step / 2, np.nan)

column_sums = P_full.sum(axis=0)
if not np.allclose(column_sums, 1.0, rtol=0, atol=1e-12):
    raise RuntimeError(f"Columns of P_full do not sum to 1 (max deviation {np.abs(column_sums - 1).max():.2e})")

os.makedirs(output_dir, exist_ok=True)

np.savez(os.path.join(output_dir, "transition_matrix.npz"),
         P_bound=P_bound, P_full=P_full,
         v_in_edges=v_in_edges, v_in_centres=v_in_centres,
         v_out_edges=v_out_edges, v_out_centres=v_out_centres,
         velocity_distribution=database["velocity_distribution"]["name"])


def write_csv(path, matrix, out_edges, in_centres):
    """First column: output-bin label; header row: input-bin centres [km/s]."""
    labels = [f"{lo:g}-{hi:g}" for lo, hi in zip(out_edges[:-1], out_edges[1:])]
    with open(path, "w", encoding="utf-8") as f:
        f.write("v_out [km/s] \\ v_in [km/s]," + ",".join(f"{c:g}" for c in in_centres) + "\n")
        for label, row in zip(labels, matrix):
            f.write(label + "," + ",".join(f"{x:.17g}" for x in row) + "\n")


write_csv(os.path.join(output_dir, "P_bound.csv"), P_bound, v_in_edges, v_in_centres)
write_csv(os.path.join(output_dir, "P_full.csv"), P_full, v_out_edges, v_in_centres)

print(f"P_bound {P_bound.shape}, P_full {P_full.shape} written to {output_dir}")
