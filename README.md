# DaMaGE
The references starting with "§" come from a master's thesis available at: https://hdl.handle.net/10467/179930
## Running the simulations
There are three simulation programs, each in its own folder. All of the programs use the file `starDictionary.py` to determine stellar mass and radius (the Sun being the default option and the type being set to `'G'`), and all three must be run **from within their own directory** (this requires first carrying out a `cd <dir>` command and then running python simulation.py) since they make use of bare, non-package imports.

One run of the simulation determines the behaviour of particles with a single discrete velocity. It returns a list of velocities (for the step method) or a velocity histogram (for the Kepler method), along with the parameters.

For a complete set of velocity bins, the full-run codes are available.


### Requirements

```bash
pip install -r requirements.txt
pip install dask distributed tqdm
```

The file `requirements.txt` fails to list `dask`/`distributed`/`tqdm`, even though `Kdamage_core_KeplerDask` requires Dask and `Kdamage_coreCopy` also needs it, since in `Kdamage_coreCopy/Ksolver.py` the function `pickTheSolution(..., **useDask=True**)` has its use of Dask disabled by default. Only the part in `damage_core/` (the step method) needs nothing at all.

On Windows, it is also necessary to set `PYTHONIOENCODING=utf-8` prior to running the script — the Kepler scripts display progress messages in Czech (for example, `Úspěšnost:`), and Windows' default console codepage (cp1252) causes a `UnicodeEncodeError` whenever stdout is not being sent to a UTF-8 terminal (for instance, when it is directed to a file or when used in a plain `cmd.exe` window):

```bash
set PYTHONIOENCODING=utf-8
```
This will be removed in future versions.
### 1. Step method (`damage_core/`)

The Yoshida4 symplectic integrator (§3.2 of the thesis) simulates a single star using simple time steps.

```bash
cd damage_core
python simulation.py
```

**Parameters:** The parameters are contained within the `if __name__ == "__main__":` block in the file `damage_core/simulation.py` at lines 278 to 309: these are the step (in seconds), the size (number of particles to collect in the graveyard), the activeSize (number of particles evolved at the same time), the boxSize (in km, the half-length of the box), the frameVelocity, the mass and radius of the star (taken from the starDictionary), and the distributionVelocity.


**What happens:** Particles are generated on the sides of the box, joined to an active group, advanced one at a time using a `Yoshida4` step, and then transferred to the graveyard when they exit the box (procedure: fill → step → validate → cull loop).

**Output:** was written under `../simulation_results/kepler_vs_integrator/integrator/` (relative to `damage_core/`, i.e. `<repo root>/simulation_results/...`))
- `velocityIn.txt` and `velocityOut.txt`, `positionIn.txt` and `positionOut.txt`, `indexIn.txt` /
`indexOut.txt` — one row per particle, in/out of the box
- `TOF.txt` — time-of-flight per particle
- `parameters.json` — run metadata (step, size, box, mass, timing, etc.)

### 2. Kepler method, single-process (`Kdamage_coreCopy/`)
The analytic/geometric solver (§3.3): rather than advancing in time, it determines the particle's hyperbolic Kepler orbit (and IHO orbit if the particle enters the star) in closed form and directly calculates it right up to the point where it crosses the box. The term "single-process" applies to the outer loop involving the particles—although within the box-crossing solution Dask can be used (`Ksolver.pickTheSolution` leads to `daskKeplerCrossing`), it is disabled by default.

```bash
cd Kdamage_coreCopy
python simulation.py
```

**Parameters**, in [`Kdamage_coreCopy/simulation.py:320-360`](Kdamage_coreCopy/simulation.py): 
`size` (total particles), `boxSize`, `frameVelocity`, star `mass`/`radius`, `distributionVelocity`, plus `v_max`/`v_step` for the output histogram binning. Particles are processed in chunks of `CHUNK_SIZE` (100,000,000 by default) to bound memory.

**What happens:** for each chunk — generate particles on the box faces → scale into the potential → vectorised check to see which particles' hyperbolae actually clip the star (`will_hit_star_vec`) → for star-hitters, solve for the entry point, then for an isotropic-harmonic-oscillator exit → for everyone else, solve the box-plane crossing directly → unscale and bin into a velocity histogram. Progress The number of prints per chunk includes efficiency (success rate), memory usage, and an estimated time of arrival.

**Output:** The output directory can be specified in the parameters of the simulation
- histogram.txt — a velocity histogram given in tab-separated form with the lower_edge, upper_edge and values
- `parameters.json` — run metadata, including `crossing_fraction` (fraction of particles whose trajectory intersected the star)

### 3. Kepler + Dask (`damage_core_KeplerDask/`)

Same geometric solver as above, but auto-detects hardware (cores/NUMA nodes/RAM), selects a chunk size via a `tracemalloc` memory benchmark, and distributes chunks across a local or cluster `dask.distributed` cluster.

```bash
cd damage_core_KeplerDask
python simulation.py
```

**Parameters**, in
[`damage_core_KeplerDask/simulation.py:296-312`](damage_core_KeplerDask/simulation.py): `size`, `boxSize`, `frameVelocity`, star `mass`/`radius`, `distributionVelocity`, `v_max`/`v_step`, and `save_directory`.

**What happens:** it benchmarks memory-per-particle on a small sample, computes a `CHUNK_SIZE` One that is clamped between 5,000 and 500,000 and suits the RAM that is available then launches a local `dask.distributed.Client`, prints a **Dask dashboard URL** (`http://127.0.0.1:8787/status` — open it in a browser to watch the run live), then maps the chunk-solving function across a `dask.bag` with a `tqdm` progress bar, and finally sums all chunks' histograms.

**Output:**
- histogram: `/<repo>/damage_core_KeplerDask/test/histograms/histogram_GFV<distributionVelocity>.txt`
- parameters: `/<repo>/damage_core_KeplerDask/test/parameters_GFV<distributionVelocity>.json`

**⚠️ Also worth knowing:** when `size` is smaller than the auto-computed `CHUNK_SIZE` (easy to hit on a quick test run), the chunking loop still runs one full `CHUNK_SIZE`-sized chunk *plus* a remainder chunk of size `size % CHUNK_SIZE` — so a "quick test" with `size=5000` can actually simulate The number is 505,000, not 5,000. This point only becomes important in small-scale tests, whereas if the size is much greater than the CHUNK_SIZE, the chunking is correct.
### Summary table

| | Method | Directory | Needs Dask? | Output location |
|---|---|---|---|---|
| 1 | Step (Yoshida4) | `damage_core/` | No | `<repo>/simulation_results/kepler_vs_integrator/integrator/` |
| 2 | Kepler (geometric) | `Kdamage_coreCopy/` | If enabled | `<repo>/simulation_results/_test_/` |
| 3 | Kepler + Dask | `damage_core_KeplerDask/` | Yes, distributed (`dask.distributed.Client` across the whole run) | `/<repo>/damage_core_KeplerDask/test/{histograms,outputs}/` |

