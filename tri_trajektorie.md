# Three Trajectories

Three independent implementations of the same gravitational manoeuvre, mapped one function per box against the algorithm as written in the master's thesis *"The Influence of Gravitational Slingshot on the Velocity Distribution of Dark Matter"* (A. Červenka, 2026). Thesis section/equation numbers are given under each function name.

**Notation:** dotted arrow = loop-back or a branch that skips ahead.

## Quick comparison

| Method | Directory | Command | Needs Dask | Output |
|---|---|---|---|---|
| Step method | `damage_core/` | `python simulation.py` | no | `…/simulation_results/kepler_vs_integrator/integrator/` |
| Kepler | `Kdamage_coreCopy/` | `python simulation.py` | yes — locally (`dask.array`) | `…/simulation_results/_test_/` |
| Kepler + Dask | `damage_core_KeplerDask/` | `python simulation.py` | yes — distributed (`Client`) | `~/<save_directory>/{histograms,outputs}/` |

---

## 1 · Step method

Thesis §3.2: Yoshida4 symplectic integrator, one time step Δt at a time, run as the "active cycle" of §3.2.2 / Fig. 3.5.

```bash
cd damage_core && python simulation.py
```

```mermaid
flowchart TD
    A["__main__"]

    subgraph SG1["partIpreparation()  ·  §3.1 Particle Synthesiser"]
        direction TB
        B["FullAcceptReject()<br/>§3.1.1"]
        C["assignPositionOnEdge()<br/>§3.1.2"]
        D["scaleVelocityUp()<br/>§3.1.3, Eq. 3.4"]
        B --> C --> D
    end

    subgraph SG2["partIIIrun()  ·  §3.2.2 Active Cycle, Fig. 3.5"]
        direction TB
        L1["1. Filling<br/>activeParticles &lt;&lt; crest"]
        L2["2. Evolving<br/>Yoshida4.step()<br/>Eq. 3.9–3.12"]
        L2b["potential.acceleration()<br/>called × 3 per step"]
        L3["3. Verifying<br/>box.validate()<br/>Eq. 3.13"]
        L4["4. Culling<br/>activeParticles &gt;&gt; graveyard"]
        L1 --> L2
        L2 --> L2b
        L2b --> L2
        L2 --> L3 --> L4
        L4 -. "next Δt" .-> L1
    end

    subgraph SG3["partIVclosing()"]
        direction TB
        E["scaleVelocityDown()"]
        F["exportParameters()"]
        E --> F
    end

    G["partVsavingSimulation()<br/>§3.5 histogram + raw arrays"]

    A --> SG1
    SG1 --> SG2
    SG2 --> SG3
    SG3 --> G
```

*Test run: ~360,000 loop iterations for 1000 particles.*

### Files switched on

| File | Functions used |
|---|---|
| `simulation.py` | `Simulation` class — entry point, phases I–V |
| `stepMethod.py` | `Yoshida4.step()` (used); `staticExplicitEuler`, `RungeKuttaNystrom` (unused) |
| `potential.py` | `oneUniformStarSystem.acceleration()`, `.scaleVelocityUp()`, `.scaleVelocityDown()` |
| `particles.py` | `ParticleCrestClass`, `ActiveParticlesClass`, `ParticleGraveyardClass` |
| `particles_body.py` | `Particles.__lshift__` (`<<`), `Particles.__rshift__` (`>>`) |
| `box.py` | `validate()` |
| `Tools/Distributions_AcceptReject.py` | `FullAcceptReject()` |
| `Tools/Distributions_list.py` | `diracCM.generateFluxPDF()`, `diracCM.assignPositionOnEdge()` |
| `constants.py`, `starDictionary.py` | `G`; `M`, `R` of star `'G'` |
| `directories.py` | `make_directory()` |

`simulation.py` only ever runs the one star hardcoded in its `__main__` block. To run all 11 stellar types, use [`runFullSimulation.py`](damage_core/runFullSimulation.py) — it loops `starKeys` and subprocess-calls [`fluxOfSystem_repair.py`](damage_core/fluxOfSystem_repair.py) once per star. As shipped, `starKeys = ["G"]` and the full `starDictionary.stars.keys()` line is commented out, so it currently still only runs the Sun.

---

## 2 · Kepler (single process)

Thesis §3.3: geometric solver, the 10-step algorithm of §3.3.1, run bunch-by-bunch per §3.3.2.

```bash
cd Kdamage_coreCopy && python simulation.py
```

```mermaid
flowchart TD
    A["__main__"]
    A --> BUNCH

    subgraph BUNCH["runSimulation()  ·  §3.3.2 bunch loop — repeats ⌈total∕bunch⌉ times"]
        direction TB

        subgraph CREATE["creation of particles  ·  partIpreparation(chunk), §3.1"]
            direction TB
            B1["FullAcceptReject()<br/>§3.1.1"]
            B2["assignPositionOnEdge()<br/>§3.1.2"]
            B3["scaleVelocityUp()<br/>§3.1.3, Eq. 3.4"]
            B1 --> B2 --> B3
        end

        subgraph RUN["run of simulation  ·  partIIIrun(), §3.3.1 Geometric Method Algorithm"]
            direction TB
            S0["will_hit_star_vec()<br/>steps 2–4: ε, 𝒜, ĥ, e, r_p"]
            S1["scaleState(mode='to')<br/>step 1: Kepler scale μ'=1, L=1"]
            S5a["find_star_crossing()<br/>step 5a, Eq. 2.45"]
            S5b["scaleState(mode='from')<br/>step 5b: remove Kepler scale"]
            S5cde["iho_next_hit()<br/>steps 5c–5e, Eq. 2.59, 2.68"]
            S5f["scaleState(mode='to')<br/>step 5f: Kepler scale back"]
            S7["daskKeplerCrossing() → keplerCrossing()<br/>step 7: box-plane crossings, §2.3.1"]
            S6["time_from_periapsis_hyperbolic()<br/>step 6, Eq. 2.44"]
            S9["argmin_positive()<br/>steps 8–9: Δt, least positive time"]
            S10["scaleState(mode='from')<br/>step 10: remove Kepler scale"]

            S0 --> S1 --> S5a --> S5b --> S5cde --> S5f
            S0 -. "curved but does not hit the star" .-> S7
            S5f --> S7 --> S6 --> S9 --> S10
        end

        subgraph CLOSE["closing"]
            direction TB
            HIST["partIVclosing()<br/>np.histogram(), §3.5"]
            ACCUM["hist += new_hist<br/>add to main histogram"]
            HIST --> ACCUM
        end

        CREATE --> RUN --> CLOSE
    end

    SAVE["partVsavingSimulation()<br/>→ histogram.txt, parameters.json"]
    BUNCH --> SAVE
```

> `useDask=True` is the default inside `pickTheSolution()`, so step 7 is `daskKeplerCrossing()` — Dask used locally (`dask.array`, threaded), not distributed.
> `test=True` is **no longer** the default (fixed in the working tree) — a normal run does not open a blocking plot window anymore.

### Files switched on

| File | Functions used |
|---|---|
| `simulation.py` | `Simulation` class — bunch loop, 4 phases |
| `Ksolver.py` | `will_hit_star_vec`, `find_star_crossing`, `pickTheSolution` → `daskKeplerCrossing`/`keplerCrossing`, `time_from_periapsis_hyperbolic`, `argmin_positive`, `iho_next_hit` |
| `keplerOrbit.py` | imported inside `pickTheSolution` (call itself commented out — unused) |
| `keplerTools.py` | `mean_anomaly_from_hyperbolic_anomaly()` |
| `scaling.py` | `scaleState()` |
| `potential.py` | `scaleVelocityUp()`, `scaleVelocityDown()` |
| `Tools/Distributions_AcceptReject.py`, `Tools/Distributions_list.py` | same as step method |
| `constants.py`, `starDictionary.py`, `directories.py` | same as step method |

[`fluxOfSystem.py`](Kdamage_coreCopy/fluxOfSystem.py) is the working multi-star driver here — its `__main__` loops `starKeys = list(stars.keys())` (all 11 types, uncommented) × velocity bins, at production size `1e9`, calling `Simulation(...).runSimulation()` directly for each. The `runFullSimulation.py` / `fluxOfSystem_repair.py` subprocess pair also exists in this directory, but it's the same single-star-hardcoded-to-`"G"` mechanism as the step method's — redundant with `fluxOfSystem.py`, and still crippled.

---

## 3 · Kepler + Dask

Same §3.3.1 algorithm as method 2, but the §3.3.2 bunching is distributed across workers via `dask.distributed`, exactly as described as the "distributed job system" in §3.3.2.

```bash
cd damage_core_KeplerDask && python simulation.py
```

```mermaid
flowchart TD
    A["__main__"]

    subgraph DEVICE["device detection"]
        direction TB
        DETECT["hardware detection<br/>platform.system(), lscpu / SLURM_CPUS_ON_NODE / psutil<br/>→ num_workers, threads_per_worker"]
        BENCH["benchmark<br/>calls chunk_run(test_n) once, to measure<br/>+ tracemalloc → memory per particle"]
        CSIZE["compute CHUNK_SIZE<br/>RAM ÷ workers ÷ threads ÷ mem_per_particle<br/>clamped to [5 000, 500 000]"]
        CLIENT["Client(n_workers, threads_per_worker)<br/>→ Dask dashboard — this is the actual worker pool"]
        CLIST["build chunk_list<br/>num_chunks = ⌈size ∕ CHUNK_SIZE⌉ — this is the bunch count"]
        DETECT --> BENCH --> CSIZE --> CLIENT --> CLIST
    end

    A --> DEVICE --> PAR

    subgraph PAR["Dask  ·  §3.3.2 distributed job system<br/>dask.bag.map(chunk_run) spreads num_chunks bunches<br/>over num_workers × threads_per_worker at a time"]
        direction TB

        subgraph BUNCH2["chunk_run(chunk_size)  —  one bunch"]
            direction TB

            subgraph PREP2["creation of particles  ·  §3.1"]
                direction TB
                P1["FullAcceptReject()<br/>§3.1.1"]
                P2["assignPositionOnEdge()<br/>§3.1.2"]
                P1 --> P2
            end

            subgraph SOLVE2["run of simulation  ·  §3.3.1 Geometric Method Algorithm"]
                direction TB
                T0["will_hit_star_vec()<br/>steps 2–4: ε, 𝒜, ĥ, e, r_p"]
                T1["scaleState(mode='to')<br/>step 1: Kepler scale μ'=1, L=1"]
                T5a["find_star_crossing()<br/>step 5a, Eq. 2.45"]
                T5b["scaleState(mode='from')<br/>step 5b"]
                T5cde["iho_next_hit()<br/>steps 5c–5e"]
                T5f["scaleState(mode='to')<br/>step 5f"]
                T7["pickTheSolution()"]
                T7b["keplerCrossing()<br/>step 7 (useDask=False)"]
                T6["time_from_periapsis_hyperbolic()<br/>step 6, Eq. 2.44"]
                T9["argmin_positive()<br/>steps 8–9"]
                T10["scaleState(mode='from')<br/>step 10"]

                T0 --> T1 --> T5a --> T5b --> T5cde --> T5f
                T0 -. "curved but does not hit the star" .-> T7
                T5f --> T7 --> T7b
                T7b --> T6 --> T9 --> T10
            end

            CLOSE2["closing<br/>np.histogram(), §3.5"]

            PREP2 --> SOLVE2 --> CLOSE2
        end

        ACCUM2["add to total histogram<br/>np.sum(hist chunks) · client.shutdown()"]
        BUNCH2 --> ACCUM2
    end

    SAVE2["partVsavingSimulation()<br/>→ ~/&lt;save_directory&gt;/…"]
    PAR --> SAVE2
```

> `pickTheSolution()` in this directory defaults to `useDask=False`, so step 7 is plain `keplerCrossing()`.

### Files switched on

| File | Functions used |
|---|---|
| `simulation.py` | `Simulation` class — hardware detection, `Client`, `chunk_run()` |
| `Ksolver.py` | same functions as method 2 (no longer references `keplerOrbit.py`) |
| `keplerTools.py`, `scaling.py` | same role as method 2 |
| `dask.distributed.Client` | local cluster + dashboard |
| `dask.bag`, `tqdm.dask` | distributes `chunk_run()` over workers |
| `psutil`, `tracemalloc`, `platform` | estimate `CHUNK_SIZE` |
| `Tools/Distributions_AcceptReject.py`, `Tools/Distributions_list.py` | same as the other two methods |
| `constants.py`, `starDictionary.py` | same as the other two methods |

[`fluxOfSystem.py`](damage_core_KeplerDask/fluxOfSystem.py) is the multi-star driver here too — same pattern as method 2's: loops all 11 `starKeys` × velocity bins at size `1e9`, calling `Simulation(...).runSimulation()` (each call internally runs the Dask-distributed `chunk_run` pipeline above). `runFullSimulation.py` also exists in this directory, but it's broken: it subprocess-calls `fluxOfSystem_repair.py`, and that file does not exist here — only in `Kdamage_coreCopy/`.

---

## Running the full list of stellar objects

Every method's `simulation.py` on its own only ever simulates one star at a time — the star given directly in its `__main__` block (or, for method 1, via `sys.argv[1]` to `fluxOfSystem.py`). Running the thesis's full production set (Table 3.1, all 11 stellar types) needs the driver script for that directory, sweeping over the star database:

**Star database** (identical content in all three directories):
- [`damage_core/starDictionary.py`](damage_core/starDictionary.py)
- [`Kdamage_coreCopy/starDictionary.py`](Kdamage_coreCopy/starDictionary.py)
- [`damage_core_KeplerDask/starDictionary.py`](damage_core_KeplerDask/starDictionary.py)

**Run files:**

| Method | Driver | Status |
|---|---|---|
| Step method | [`damage_core/runFullSimulation.py`](damage_core/runFullSimulation.py) → [`fluxOfSystem_repair.py`](damage_core/fluxOfSystem_repair.py) | crippled — `starKeys = ["G"]`, the `stars.keys()` line is commented out |
| Kepler | [`Kdamage_coreCopy/fluxOfSystem.py`](Kdamage_coreCopy/fluxOfSystem.py) | works — loops all 11 stars × velocity bins, size `1e9` |
| Kepler + Dask | [`damage_core_KeplerDask/fluxOfSystem.py`](damage_core_KeplerDask/fluxOfSystem.py) | works — same loop, each star/velocity call runs the Dask pipeline |

`runFullSimulation.py`/`fluxOfSystem_repair.py` exists in all three directories (identical subprocess-per-star pattern) but is only load-bearing for the step method — for the two Kepler variants, `fluxOfSystem.py` already loops over every star in-process, and `runFullSimulation.py` is a redundant, still-crippled alternative (and outright broken in `damage_core_KeplerDask/`, since `fluxOfSystem_repair.py` doesn't exist there).

---

*Built from the current repo state (branch `main`, after commit `ba47651`, plus uncommitted fixes: `test=False` default in `Kdamage_coreCopy/simulation.py`, the `import keplerOrbit` dead code removed from `damage_core_KeplerDask/Ksolver.py`'s `pickTheSolution()`, and the `Ksolver.py`/`simulation.py` variable rename in `damage_core_KeplerDask/`). Thesis section numbers refer to F4-DP-2026-Cervenka-Adam-dp_jcf_26_cervenka.pdf, Chapter 3. Full run instructions: [README.md](README.md).*
