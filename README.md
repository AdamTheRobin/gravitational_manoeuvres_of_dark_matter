# Gravitational manoeuvres of dark matter

Code accompanying A. Červenka and M. Matas, *Gravitational manoeuvre of dark matter: a universal modification of the Galactic velocity distribution*.
Data: Zenodo, DOI 10.5281/zenodo.PLACEHOLDER.

The calculation has two stages:

1. **Single-star simulation.** Dark matter particles are sampled from the flux through the faces of a cube comoving with a star, propagated through the star's potential (Keplerian outside, harmonic inside), and binned by outgoing speed. This gives the velocity-transfer coefficients ξ_s(v_o | v_i) for each stellar class.
2. **Galactic evaluation.** The coefficients are combined with the stellar populations, their history and the dark matter halo into the Galactic transition matrix P.

## Repository layout

| Folder | Purpose |
|---|---|
| `kepler_dask/` | Production solver: analytic Kepler + harmonic-interior solution, parallelised with `dask.bag`. Produces the data used in the paper. |
| `kepler/` | The same analytic solver in a single process, with the box size and binning of the validation run. Used for the comparison with `step/`. |
| `step/` | Time-stepping integrator (fourth-order symplectic Yoshida, `stepMethod.Yoshida4`). Used to validate the analytic solver. |
| `Tools/` | Shared sampling of the incoming flux (`diracCM`, `FullAcceptReject`). |
| `galactic_scale/` | Stellar populations, densities, velocity distributions and construction of P. |

All three solvers add the repository root and `Tools/` to `sys.path` themselves, so they can be started from any directory.

## Installation

```bash
pip install -r requirements.txt
```

## 1. Production simulation

```bash
python kepler_dask/fluxOfSystem.py [output_dir]
```

Runs 11 stellar classes × 27 input-velocity bins (10–530 km/s, width 20 km/s) with 10⁹ trajectories each.
Output is written to `manoeuvring_results/<class>/{histograms,outputs}/`, which is where the evaluation reads it. Another directory can be given as the first argument.
Bins whose output already exists are skipped, so an interrupted run can be restarted.

On a cluster, start the script inside a SLURM job; Dask starts a local cluster on the allocated node.

## 2. Validation (step vs. kepler)

```bash
python step/fluxOfSystem.py G                 # Yoshida integrator, star class G
python kepler/fluxOfSystem.py validation G    # analytic solver, same box, sample size and binning
```

Both use 4 km/s input bins up to 544 km/s and write to `simulation_results/kepler_vs_integrator_densely/`
(`integratorvelocity<v>/` and `kepler/bin<v>/`). The two sets of histograms are compared bin by bin.

`python kepler/fluxOfSystem.py` without arguments runs the analytic solver for all classes with 20 km/s bins
(`simulation_results/different_sizes/`).

## 3. Galactic evaluation

```bash
cd galactic_scale
python evaluation_run.py
```

Reads `manoeuvring_results/` and writes `result_database.pkl` with the transition matrix and derived quantities.

To export the transition matrix to portable files:

```bash
python export_matrix.py            # -> galactic_scale/transition_matrix/
```

This writes `transition_matrix.npz`, `P_bound.csv` (27 × 27, eq. 2.14) and `P_full.csv` (48 × 27, eq. 2.12).
Rows are output bins v_o, columns input bins v_i, so that the modified distribution is f' = P f.
Every column of `P_full` sums to one; `P_bound` drops the rows above the escape speed and is not renormalised.
The CSV values are written with 17 significant digits (read them with `float_precision="round_trip"` in pandas
to recover the exact numbers).

Settings:

- `evaluation_mode.py`: Galactic age, input velocity distribution, data path
- `stellar_evolution/stellar_masses.py`, `stellar_observation.py`: stellar classes and present-day numbers
- `galactic_densities/density_model.py`: dark matter and stellar density profiles
- `velocity_distributions/distributions_params.py`: parameters of the velocity distributions

## Tests

```bash
python tests/run_tests.py            # all tests, about a minute
python tests/run_tests.py --quick    # without the Dask cluster run and the Yoshida simulation
```

Every part is run in its own process and every check prints PASS or FAIL; nothing is written into the
repository. The tests cover the flux sampling (`Tools/`), conservation laws and boundary conditions of the
analytic solver (energy, angular momentum, exit on the box face and the stellar surface), short runs of all
three solvers, and the full evaluation and matrix export on synthetic data generated with `kepler_dask/`.
If `manoeuvring_results/` is present, the evaluation is also run on the real data and the redistributed
fraction (eq. 4.1) is compared with the paper.

## Numerical note

`Ksolver.py` (in `kepler/` and `kepler_dask/`) uses `np.longdouble`. On x86-64 Linux this is 80-bit extended precision, on Apple Silicon it is float64, so results can differ in the last digits between platforms.
