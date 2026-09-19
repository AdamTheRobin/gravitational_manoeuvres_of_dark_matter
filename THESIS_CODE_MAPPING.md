# Mapping the master's thesis onto the DaMaGE codebase

> Source: *The Influence of Gravitational Slingshot on the Velocity Distribution of Dark Matter* (Bc. Adam Červenka, FNSPE CTU, 2026) — supersedes the earlier bachelor's thesis (2024) as the primary reference for this codebase.
> This document maps each chapter of the thesis to concrete files/functions in the repository, and calls out both what exists in the code **beyond** what the thesis documents, and what the thesis covers that has **no** clean code counterpart.

Paths are relative to the repository root `DaMaGE/`.

---

## 0. Why this replaces the bachelor's-thesis mapping

The bachelor's thesis (2024) only described the Euler/Yoshida time-stepping simulation of a single star (the Sun). The master's thesis is a full rewrite of the theory and **is the actual specification of the current codebase**: it explicitly describes *both* simulation methods present in the repo (the symplectic step method **and** the analytic geometric/Kepler method), all 11 stellar types in `starDictionary.py`, the Sormani stellar-density model in `evaluators/density_model.py`, and the alternative DM velocity distributions in `evaluators/dm_distributions.py` — all of which the bachelor's thesis mapping had flagged as "not in the thesis." They are now confirmed to be exactly what the master's thesis calls for. Treat the earlier document as obsolete.

---

## 1. Overview — what has code and what doesn't

| Thesis chapter | Topic | Code counterpart |
|---|---|---|
| Ch. 1 (Introduction to Dark Matter) | History, rotation curves, ΛCDM, NFW/Hernquist profiles, SHM velocity distribution, stellar classification, SDT | **No dedicated code** — background/definitions chapter; the NFW and truncated-MB formulas defined here are *used* later (§4, §5) |
| **Ch. 2 (The Simulation Box)** | Box geometry, flux through faces, Kepler problem, IHO, box scaling, stellar-number evolution | **Yes** — the analytic backbone of `damage_core_KeplerDask/` and `Tools/`, see [§3](#3-chapter-2--the-simulation-box-detailed-analysis) |
| **Ch. 3 (Numerical Simulation)** | Particle synthesiser, step method (Yoshida), geometric method, box-size convergence, the production run, stellar-number ODE | **Yes — the core of the repository**, see [§4](#4-chapter-3--numerical-simulation-of-the-gravitational-manoeuvre) |
| **Ch. 4 (Scale Transition)** | Manoeuvre flow `m`, manoeuvre matrix `M`, Δf(v) | **Partial** — `evaluators/` computes the ingredients, but no single script assembles the full matrix `M`, see [§5](#5-chapter-4--scale-transition-locality-to-galaxy) |
| Ch. 5 (Physical Phenomena) | Direct-detection rate, mean inverse velocity η, EFT operators, core-cusp problem | **Partial** — η(v) plotting exists (`evaluators/etas/`), the EFT rate integral (Eq. 5.7-5.9) and the core-cusp discussion are not implemented in code | 
| Appendix A (Software) | Tooling/environment used | Confirms Python 3.8–3.13, NumPy/SciPy/Pandas/Matplotlib, Dask, Mathematica, Numbat, and cluster access (LUMI via IT4Innovations/e-INFRA CZ) |
| Appendix B (Supplementary Math) | Per-face mean perpendicular velocity, norm definitions | [`fluxPressure.py`](galactic_scale/evaluation_toolbox/fluxPressure.py), [`evaluators/monteCarlo.py`](evaluators/monteCarlo.py) |

---

## 2. Directory layout (who is who)

| Directory | Status |
|---|---|
| [`damage_core_KeplerDask/`](damage_core_KeplerDask) | **Primary implementation.** Contains *both* methods described in the thesis: the Yoshida step method (`stepMethod.py`) and the analytic geometric/Kepler method (`Ksolver.py`, `keplerOrbit.py`, `scaling.py`, `TOF.py`), plus Dask parallelisation for the production run |
| [`Kdamage_coreCopy/`](Kdamage_coreCopy) | Near-duplicate of `damage_core_KeplerDask/` (~77% of shared files byte-for-byte identical; `simulation.py` is a genuinely different, non-Dask orchestrator) — a working/dev copy, not a separate method. `damage_core_KeplerDask/` no longer depends on it for imports (fixed in this session; it previously cross-imported `will_hit_star_vec` from here) |
| [`damage_core/`](damage_core) | Earlier, bachelor's-thesis-era copy: Yoshida step method only, single star ('G' = Sun), no geometric solver, no Dask. Superseded by `damage_core_KeplerDask/` but still present and runnable |
| `Kdamage_core/` | Empty (only `__pycache__`) — leftover, safe to delete |
| [`Tools/`](Tools) | Shared particle-distribution/sampling code (`Distributions*.py`), used by all three core copies above |
| [`evaluators/`](evaluators) | Post-processing: histograms → manoeuvre flow/matrix → galactic-scale results → direct-detection η. Has its own `README.md`/`DOKUMENTACE.md`, which documents the histogram/flow pipeline in more function-level detail than this file |
| [`cluster_runs/run.job`](cluster_runs/run.job) | SLURM batch script for the production run (references `karolina.it4i.cz` for the Dask-dashboard SSH tunnel; Appendix A also credits LUMI/IT4Innovations access) |

For the rest of this document, `damage_core_KeplerDask/` is the reference implementation. `damage_core/` is referenced only where it is the one that actually contains the "step method" entry point used for a single-star run.

---

## 3. Chapter 2 — The Simulation Box: Detailed Analysis

### 3.1 Box faces and flux through them (§2.1–2.2)

Table 2.1 (the six box faces, their normals, and areas) is realized by the face/axis logic in [`Tools/Distributions_list.py:45-114`](Tools/Distributions_list.py) (`diracCM.assignPositionOnEdge`).

**Axis-selection vector, Eq. (2.9)/(3.1)-(3.3):**
```python
# Tools/Distributions_list.py:48-56
probability = np.abs(velocity) / probabilityNormalisation[:, np.newaxis]  # eq. (3.1), P
c = probability.cumsum(axis=1)                                            # eq. (3.2), cP
u = np.random.rand(len(c), 1)
edge_red = (u < c).argmax(axis=1)                                         # eq. (3.3), axis pick
```
This is exactly the stochastic-axis / deterministic-sign scheme of Eq. (3.3): the entry face is picked with probability proportional to `|u_a|/‖u‖₁` (the L1-norm weighting derived in Eq. (2.9c)-(2.9e)), and the sign of the velocity component fixes which of the two faces on that axis (`σ`).

**Flux `J(ṽ)` through the box, Eq. (2.15), and the supersonic/subsonic split (Fig. 2.2):**
[`evaluators/fluxPressure.py:4`](galactic_scale/evaluation_toolbox/fluxPressure.py), `flux_pressure(V, U=200)` — implements the piecewise `J(ṽ)` combining the trailing/leading/axial-face contributions from Appendix B (Eq. B.4, B.7, B.8).
[`evaluators/monteCarlo.py`](evaluators/monteCarlo.py) is a Monte Carlo cross-check of the same per-face mean perpendicular velocity (functions `moje_funkce_e`, `calculate_weights`, `analyze_face`) — i.e. the numerical verification of Appendix B.1 mentioned as part of the Mathematica/analytic cross-checking in Appendix A.

The flow `Q*(v)`, Eq. (2.16), is `flow` in [`evaluators/numericalConsistency.py`](evaluators/numericalConsistency.py)/[`manoeuvre_data_loader/dataLoader.py`](galactic_scale/manoeuvre_data_loader/old/dataLoader.py) (`flow = (2·boxSize)³/totalTime/activeSize` — the discrete area×flux estimate).

### 3.2 The Kepler problem, hyperbola/box crossings (§2.3.1)

This is, equation-for-equation, [`damage_core_KeplerDask/Ksolver.py`](damage_core_KeplerDask/Ksolver.py) (726 lines):

| Thesis equation | Code |
|---|---|
| Eccentricity, LRL vector `A`, Eq. (2.22), (2.24) | [`keplerOrbit.py:3`](damage_core_KeplerDask/keplerOrbit.py), `keplerEccentricity(r, v, mu, return_vector=True)` — computes `h = r×v`, `A = v×h − μr̂`, `e = ‖A‖/μ` |
| Perifocal frame, Eq. (2.33)-(2.34) | Built inline in `Ksolver.py`'s crossing routines from `h`, `A`(≡`p̂`), and their cross product (`b̂`) |
| Hyperbolic anomaly substitution `x=e^H`, quadratic in `x`/`y=x⁻¹`, Eq. (2.46)-(2.51), numerically-stable root (`γ+sign(γ)√D'`) | `Ksolver.py:177` `keplerCrossing3`, and its earlier iterations `keplerCrossing2`/`keplerCrossing` (kept in the file as the method was refined) |
| Time of flight from periapsis (hyperbolic Kepler equation, Eq. (2.44)) | `Ksolver.py:488` `time_from_periapsis_hyperbolic()` |
| Crossing of the hyperbola and the star, Eq. (2.45) | `Ksolver.py:77` `find_star_crossing()`, and `will_hit_star_vec()` at `Ksolver.py:5` for the vectorised pre-filter (`rp < R`, step 5 of the §3.3.1 algorithm) |
| Picking the least-positive-time crossing among all 12 plane solutions (§2.3.1 "Crossing of Box Faces") | `Ksolver.py:622` `pickTheSolution()` |
| Asymptotic velocity, Eq. (2.52)-(2.55) | `damage_core_KeplerDask/simulation.py:77-82` and `:136-144` in `chunk_run()` — the `pot`/`v_sq`/`scaling_factor` computation is exactly `û = √(u²(r) − 2μ/r)` |

An earlier, superseded attempt at box-plane crossing — using interval-zooming/bisection instead of the closed-form quadratic — is kept in [`damage_core_KeplerDask/next_crossing.py`](damage_core_KeplerDask/next_crossing.py) (`find_crossing()`); it is not used by the current `Ksolver.py` pipeline.

### 3.3 Isotropic harmonic oscillator inside the star (§2.3.2)

[`Ksolver.py:648`](damage_core_KeplerDask/Ksolver.py), `iho_next_hit(r0, v0, *, mu, R)` — implements the closed-form escape-time solution Eq. (2.59)-(2.68) (amplitude-phase form, auxiliary angle `α`, the `wrap` operator for the periodic `r²(t)`, and picking the earliest of the two branches `t₁,t₂`).

### 3.4 Scaling the box (§2.4)

[`damage_core_KeplerDask/scaling.py`](damage_core_KeplerDask/scaling.py), `scaleState(r, v, t, problem, mode, L, mu, mu_prime, omega, omega_prime)` — implements both scalings from §2.4.1 (Kepler, `δt = √(δL³/δμ)`) and §2.4.2 (IHO, `δt = 1/δω`) in one function, exactly matching the "fix `δL`, identify the physical parameter, choose `δt` to cancel it" recipe of the "Summary of the scaling" box.

### 3.5 Stellar-number evolution (§2.5)

**No clean, single-purpose script implements Eq. (2.84)-(2.95).** The IMF (Salpeter/Kroupa/Chabrier, Eq. 2.89, Fig. 2.5), the exponential SFR (Eq. 2.90), and the delayed-differential-equation solution for `SNH(t,m)` only exist as exploratory work in [`evaluators/EXACT_SOLUTION.ipynb`](evaluators/EXACT_SOLUTION.ipynb) — a long, messy notebook (55 cells) that tries several SFR parametrisations (delayed-τ, log-normal, "bursty"/Gaussian-burst models), several symbolic (SymPy) integration attempts of the IMF×SFR convolution, a live query to the Gaia archive (`astroquery.gaia`/TAP) for stellar ages, and finally a numeric grid solution (`SCHnormed`, `star_types` mass windows) that appears to be what produced Table 3.2/Fig. 3.8-3.10. Nothing here is packaged as a reusable function — reproducing Table 3.2 means re-running this notebook top to bottom and identifying which of the several competing model attempts was kept.

---

## 4. Chapter 3 — Numerical Simulation of the Gravitational Manoeuvre

### 4.1 Particle synthesiser (§3.1)

- **Acceptance-rejection sampling (§3.1.1):** [`Tools/Distributions_AcceptReject.py:22`](Tools/Distributions_AcceptReject.py), `FullAcceptReject(distribution, size, m=100, ARmax=1)` — the three-step algorithm of §3.1.1 exactly (`acceptRejectOnce` draws a proposal + uniform `u`, keeps it if `u ≤ f(Y)/(c·g(Y))`).
- **Positioning on box faces (§3.1.2):** `Tools/Distributions_list.py`, see [§3.1](#31-box-faces-and-flux-through-them-2122) above.
- **Velocity scaling due to the potential, Eq. (3.4):** [`damage_core_KeplerDask/simulation.py:76-82`](damage_core_KeplerDask/simulation.py) (`chunk_run`, Dask path) and [`damage_core/potential.py:11-15`](damage_core/potential.py) `scaleVelocityUp()` (step-method path) — both implement `u_in = √(1 + 2μ/(‖r‖·‖u_in‖²))·û_in = γ_in·û_in`.

### 4.2 Step method / Yoshida integrator (§3.2)

**Yoshida's 4th-order symplectic integrator, Eq. (3.6)-(3.12):**
```python
# damage_core/stepMethod.py:48-81 == damage_core_KeplerDask/stepMethod.py (identical)
class Yoshida4(StepMethod):
    def step(self, p):
        w1 = 1.3512071919596576   # matches c1,c2,c3,c4 / d1,d2,d3 of Eq. (3.9)-(3.12)
        w0 = -1.7024143839193153
        ...
        # Drift-Kick sequence — Eq. (3.12a)-(3.12d)
```
This is an exact match to the four kick/drift substeps of Eq. (3.12), including the palindromic coefficient symmetry (`c1=c4`, `c2=c3`, `d1=d3`) discussed in the text. `stepMethod.py` additionally contains `staticExplicitEuler` (the plain Euler of Eq. 3.5, used only as a baseline/comparison, cf. Fig. 3.4) and `RungeKuttaNystrom` (RK4, not discussed in the thesis text at all — an extra baseline integrator).

**Implementation / active-particle cycle (§3.2.2, Fig. 3.5):** the fill → evolve → verify → cull loop is [`damage_core/simulation.py:120-140`](damage_core/simulation.py) `partIIIrun()`:
```python
while self.endConditioner():          # "Filling" — pull from crest into actives
    self.activeParticles << self.crest
    self.makeStep.step(p=self.activeParticles)   # "Evolving" — one Yoshida step
    box.validate(self.activeParticles, self.boxSize)  # "Verifying" — ‖r‖∞ ≤ L, eq. (3.13)
    self.activeParticles >> self.graveyard        # "Culling" — move escapees to storage
```
The `<<`/`>>` operators (index-tracking without copying/deleting arrays, exactly the "object pooling"/"data locality" optimisation the text calls out) are defined in [`damage_core/particles_body.py`](damage_core/particles_body.py). The three particle roles — synthesiser (`ParticleCrestClass`), active bunch (`ActiveParticlesClass`), storage (`ParticleGraveyardClass`) — are in [`damage_core/particles.py`](damage_core/particles.py).

### 4.3 Geometric method (§3.3)

**Algorithm (§3.3.1, steps 1-10):** implemented end-to-end in `damage_core_KeplerDask/simulation.py`'s `chunk_run()` (see the table in [§3.2](#32-the-kepler-problem-hyperbolabox-crossings-231) for the individual steps) — the ordering there (Kepler-scale → eccentricity filter → star-crossing branch with IHO swap → box-plane crossing → pick least-positive-time solution → unscale) follows the ten numbered steps of §3.3.1 precisely.

**Implementation / bunching (§3.3.2, Fig. 3.6):** [`damage_core_KeplerDask/simulation.py:153-250`](damage_core_KeplerDask/simulation.py) `runSimulation()` — particles are prepared and solved in bunches (`db.from_sequence(chunk_list)`), each bunch's histogram is summed into the global one (`np.sum([r["hist"] for r in results], axis=0)`), matching Fig. 3.6's "prepare → geometric solver → form bunch histogram → add to global" cycle. The `CHUNK_SIZE` is picked from a `tracemalloc` memory benchmark, and NUMA/core detection via `lscpu`/`SLURM_CPUS_ON_NODE` matches the "measuring real-time speed and peak RAM usage" discussion in §3.3.2. Parallelisation is `dask.distributed.Client` + `dask.bag`, exactly the "Dask... distributed job system" mentioned in the text.

### 4.4 Velocity histogram and box-size convergence (§3.5–3.6)

- **Histogram bins, Eq. (3.14)-(3.16):** `damage_core_KeplerDask/simulation.py:40-42`, `v_bins = np.append(np.arange(0, 940+v_step, v_step), np.inf)` with `v_step=20 km/s` (matches `Δv=20 km/s`); `v_max=540` is close to but not identical to the thesis's `v_esc + 2U` boundary formula (Eq. 3.14) — worth double-checking against the exact `v_esc`/`U` used in a given run.
- **Convergence sweeps (§3.6):** [`damage_core_KeplerDask/hyperParametersTest_*.py`](damage_core_KeplerDask) (`hyperParametersTest_total.py`, `_a.py`, `_density.py`, `_empty.py`, `_impactParameter.py`, `_constant_a.py`, `hyperParameter_uznwm.py`) — these sweep particle count, box size and impact parameter and are the practical counterpart of the "weak"/"strong" convergence criteria of Eq. (3.18)-(3.19); none of them computes the `L^-2` scaling check symbolically, they just re-run the simulation at different `L` for manual inspection.

### 4.5 The production run (§3.7)

The thesis states: **11 stellar types × 27 velocity bins (up to `v_esc=540 km/s`, `Δv=20 km/s`) × 1 billion particles = 297 billion particles total**, using the geometric solver.

[`damage_core_KeplerDask/hyperParametersTest_total.py`](damage_core_KeplerDask/hyperParametersTest_total.py) is structurally the closest match (it loops `star_key` × `velocity_centers` from `get_bin_centers(v_max, my_step)` and calls `Simulation(...).runSimulation()`), **but as currently written it does not reproduce the described run**:
```python
sizes = np.array([1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10])   # sweeps particle count, not fixed at 1e9
...
if __name__ == "__main__":
    star_key = "G"        # only the Sun — not all 11 types from Table 3.1
```
This script is a convergence/hyperparameter sweep for a single star, not the multi-star production driver. To reproduce §3.7 you would need to wrap it in an outer loop over `starDictionary.stars.keys()` and fix `size=1e9`. No such multi-star production script currently exists in the repository — it was likely a one-off script (run on the cluster and not committed) that produced the `simulation_results/` data behind Table 4.1/Fig. 4.4.

Table 3.1 (11 stellar types, mass/radius in solar units) is [`starDictionary.py:7-19`](damage_core_KeplerDask/starDictionary.py) (identical in `damage_core/`, `damage_core_KeplerDask/`, `Kdamage_coreCopy/`) — masses/radii for O, B, A, F, G, K, M, BD, WD, NS, BH match Table 3.1 exactly.

### 4.6 Stellar-number numerical solution (§3.8)

Same code as [§3.5 above](#35-stellar-number-evolution-25) — `evaluators/EXACT_SOLUTION.ipynb`. Table 3.2's `N_eff`/`⟨N⁽¹⁾⟩` values and Fig. 3.8-3.10 are produced somewhere in that notebook's later cells (`SCHnormed`, `grand_mean`, the 3D `stars_params[...]['SCH_grid']` plots), but again not as a clean, re-runnable pipeline.

---

## 5. Chapter 4 — Scale Transition: Locality to Galaxy

### 5.1 Manoeuvre flow `m(vₒ|vᵢ)`, Eq. (3.21)/(4.5)

`m* = 4L²·J(vᵢ)·ξ*(vₒ|vᵢ)` (for `vᵢ≠vₒ`) is the discretised quantity behind `manoeuvre_matrix` in [`evaluators/numericalConsistency.py`](evaluators/numericalConsistency.py) (`createHistogram(..., manoeuvre_matrix=True)`, computing `flow = (2·boxSize)³/totalTime/activeSize` then `histogram · flow`) and [`manoeuvre_data_loader/dataLoader.py`](galactic_scale/manoeuvre_data_loader/old/dataLoader.py) (`manoeuvre_vdf = histogram/Δv`, aggregated across all stellar types into the global `data` dict). Both are documented at the function level in [`evaluators/DOKUMENTACE.md`](evaluators/DOKUMENTACE.md) — read that alongside this section, it is more precise about the exact array shapes.

### 5.2 Manoeuvre matrix `M(vᵢ,vₒ)`, Eq. (4.6)-(4.8)

This is the interaction-density integral × stellar-number × manoeuvre-flow product. The pieces exist separately:
- Interaction-density integral `∫ρ_NFW(r)/M⊛ · f*(r) d³r`, Eq. (4.11) — [`evaluators/density_model.py:100`](evaluators/density_model.py) `compute_interaction_term()`, combining `NFW_density()` (Eq. 1.4) with the Sormani stellar density `rho_sormani()` (Eq. 1.13, the analytic bar+long-bar+disc model from *Sormani et al. 2022*, cited directly in the thesis bibliography as ref. [81]).
- `N_S^eff` (effective stellar number per type) — Table 3.2, from `EXACT_SOLUTION.ipynb` (§4.6 above).
- The manoeuvre flow `m_S(vₒ|vᵢ)` per star type `S` — `evaluators/numericalConsistency.py`/`dataLoader.py`.
- The final assembly into `M(vᵢ,vₒ)` and the perturbation `Δf(v) = Σ_o M(v,vₒ) − Σ_i M(vᵢ,v)` (Eq. 4.8), producing Fig. 4.4/Table 4.1, is done in [`evaluators/evaluation_kepler.ipynb`](evaluators/evaluation_kepler.ipynb) — per `evaluators/DOKUMENTACE.md`, this notebook is exactly "the top of the analysis," combining `dataLoader.py`'s `data` with the Sormani/NFW galactic model to produce the final velocity-distribution change. **No standalone script exists for Eq. (4.6)-(4.8) outside this notebook.**

---

## 6. Chapter 5 — Influence of Gravitational Manoeuvre on Physical Phenomena

- **Mean inverse velocity η(u_min), Eq. (5.6), and its relative change δη, Eq. (5.10) (Fig. 5.1-5.2):** [`evaluators/etas/eta_plotter.ipynb`](evaluators/etas/eta_plotter.ipynb) — loads pickled per-model results (`nacti_vsechny_pickle`) and plots η/δη. **[`evaluators/etas/eta_plotter.py`](evaluators/etas/eta_plotter.py) is an empty file** — the real logic only exists in the notebook of the same name; don't be misled by the `.py` stub.
- **Alternative DM velocity distributions (Lisanti/`alt`, Tsallis, empirical), used for Fig. 5.2:** [`evaluators/dm_distributions.py`](evaluators/dm_distributions.py) (`histogram_alt`, `histogram_tsallis`, `histogram_empirical`) with parameters in [`evaluators/dm_params.py`](evaluators/dm_params.py) (`v0=220, k=3.5` for Lisanti; `v0=220, q=0.836` for Tsallis; `v0=100, p=1.5` for empirical) — these match the values printed in Fig. 5.2's legend exactly. `histogram_tMB` is the SHM baseline, Eq. (1.6).
- **EFT interaction rate, Eq. (5.1)-(5.9), Table 5.1 (16 operators):** **no code found.** This section is a theoretical framework/discussion; no script computes a rate for any of the 16 operators `O₁…O₁₆`.
- **Core-cusp problem (§5.3):** discussion only, comparing the 4000 M⊙ scattered mass from §4.3 against literature — no dedicated script; the number itself comes from the Δf(v)/manoeuvre-matrix pipeline in [§5.2](#52-manoeuvre-matrix-mvivₒ-eq-46-48).

---

## 7. Loose ends and repo/thesis mismatches

- **`hyperParametersTest_total.py` doesn't run the full production sweep** described in §3.7 — it's single-star (`'G'`) and sweeps particle *count* rather than running at the fixed `1e9` used for the paper's results, see [§4.5](#45-the-production-run-37).
- **Stellar-number evolution (§2.5/§3.8) has no clean implementation** — only the sprawling, exploratory `evaluators/EXACT_SOLUTION.ipynb`, which contains multiple abandoned modelling attempts (several SFR parametrisations, a live Gaia TAP query) alongside whatever was actually used for Table 3.2.
- **`eta_plotter.py` is an empty stub** next to the real `eta_plotter.ipynb` — a naming trap if you go looking for the η-computation code.
- **The EFT direct-detection rate (§5.1, Eq. 5.1-5.9) has no code counterpart at all.**
- **Duplicate/stale directories:** `Kdamage_coreCopy/` (near-identical duplicate of `damage_core_KeplerDask/`) and `Kdamage_core/` (empty) — candidates for cleanup.
- **`damage_core/` is the pre-Kepler, single-star predecessor** of `damage_core_KeplerDask/`; it's still the only place the plain step-method entry point (`simulation.py` with `Yoshida4`) lives standalone, so it isn't dead code, but it doesn't reflect the multi-star, Dask-parallel setup the thesis describes as the actual production pipeline.
- `requirements.txt` still doesn't list `dask`, `distributed`, or `tqdm`, which `damage_core_KeplerDask/` depends on.
- Minor numeric drift between scripts for the same physical constant, e.g. NFW virial radius appears as `261 kpc` (thesis text, §1.3.1) vs `261.3 kpc`/`263.3 kpc` in different code defaults (`density_model.py`) — not a bug, just worth using the thesis's Table values as the source of truth when reproducing a specific figure.

---

## 8. How to run the simulations

Both methods share `starDictionary.py` and `constants.py` but produce different output formats. Install dependencies first — [`requirements.txt`](requirements.txt) **is missing `dask`, `distributed`, and `tqdm`**:

```bash
pip install -r requirements.txt
pip install dask distributed "tqdm[dask]"
```

### 8.1 Step method (Yoshida4 integrator, §3.2)

Directory: [`damage_core/`](damage_core)

```bash
cd damage_core
python simulation.py
```
Parameters (`step`, `size`, `boxSize`, `distributionVelocity`, star `mass`/`radius`, …) are set in the `if __name__ == "__main__":` block at [`damage_core/simulation.py:278-309`](damage_core/simulation.py). Output (`velocityIn/Out.txt`, `positionIn/Out.txt`, `TOF.txt`, `parameters.json`) is saved via `partVsavingSimulation()`.

For a velocity sweep on one star: `python fluxOfSystem_repair.py G` (argument = key from `starDictionary.stars`). ⚠️ this script and `big_brother.py` contain hardcoded Windows paths (`C:/Users/adamc/...`) that need editing before use.

### 8.2 Geometric method (Kepler + Dask, §3.3)

Directory: [`damage_core_KeplerDask/`](damage_core_KeplerDask)

```bash
cd damage_core_KeplerDask
python simulation.py
```
Default parameters are at [`simulation.py:297-312`](damage_core_KeplerDask/simulation.py). The script auto-detects hardware, benchmarks memory via `tracemalloc` to pick a Dask chunk size, and opens a Dask dashboard link. Output: `histogram_GFV<v>.txt` + `parameters_GFV<v>.json` under `~/<save_directory>/{histograms,outputs}/`.

For a convergence sweep: `python hyperParametersTest_total.py` (single star `'G'`, particle counts `1e4`–`1e10`, all velocity bins up to `v_esc`). To reproduce the thesis's actual §3.7 production run (11 stars × 27 bins × 1e9 particles = 297·10⁹ total), you need to wrap this in an additional loop over `starDictionary.stars.keys()` and fix `size=1e9` — no such script currently exists in the repo.

For a cluster run, submit [`cluster_runs/run.job`](cluster_runs/run.job) via `sbatch run.job <script.py>` (SLURM; references Karolina in the SSH-tunnel instructions for the Dask dashboard, though Appendix A credits LUMI for the production run).

### 8.3 Evaluating results (§4)

```bash
cd evaluators
python dataLoader.py     # loads simulation_results/, opens an interactive viewer (dataViewer.py)
```
Then open [`evaluators/evaluation_kepler.ipynb`](evaluators/evaluation_kepler.ipynb) for the galactic-scale synthesis (manoeuvre matrix `M`, Δf(v)), and [`evaluators/etas/eta_plotter.ipynb`](evaluators/etas/eta_plotter.ipynb) for the direct-detection η plots (Ch. 5). See [`evaluators/DOKUMENTACE.md`](evaluators/DOKUMENTACE.md) for function-level detail on the histogram/flow pipeline.
