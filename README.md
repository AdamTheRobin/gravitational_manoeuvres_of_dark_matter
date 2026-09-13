# DaMaGE
 Kepler equation goes as follows
$$ M = \sinh H - H $$

## Running the simulations

There are three separate simulation implementations, each in its own directory. All three read
`starDictionary.py` for stellar mass/radius (defaults to the Sun, type `'G'`), and all three must
be run **from inside their own directory** (`cd <dir>; python simulation.py`) because they use
bare, non-package imports.

### Setup (once)

```bash
pip install -r requirements.txt
pip install dask distributed tqdm
```

`requirements.txt` doesn't list `dask`/`distributed`/`tqdm`, but **both Kepler directories** need
them at runtime — including the "single-process" copy: `Kdamage_coreCopy/Ksolver.py`'s
`pickTheSolution(..., useDask=True)` defaults to routing every box-crossing solve through
`daskKeplerCrossing()`, which uses `dask.array` with a local `"threads"` scheduler (no cluster, no
dashboard — just Dask as an in-process chunked-array engine). Only `damage_core/` (the step
method) needs neither.

On Windows, also set `PYTHONIOENCODING=utf-8` before running — the Kepler scripts print
Czech-language progress messages (e.g. `Úspěšnost:`), and Windows' default console codepage
(cp1252) crashes with `UnicodeEncodeError` on those characters whenever stdout isn't a UTF-8
terminal (e.g. redirected to a file, or a plain `cmd.exe` window):

```bash
set PYTHONIOENCODING=utf-8
```

### 1. Step method (`damage_core/`)

The Yoshida4 symplectic integrator (§3.2 of the thesis) — single star, brute-force time-stepping.

```bash
cd damage_core
python simulation.py
```

**Parameters** live in the `if __name__ == "__main__":` block at
[`damage_core/simulation.py:278-309`](damage_core/simulation.py): `step` (s), `size` (particles to
collect in the graveyard), `activeSize` (particles evolved concurrently), `boxSize` (km, box
half-length), `frameVelocity`, star `mass`/`radius` (from `starDictionary`),
`distributionVelocity`.

**What happens:** particles are generated on the box faces, pulled into an "active" batch, stepped
one `Yoshida4` step at a time, and moved to the "graveyard" once they leave the box (fill → step →
validate → cull loop). A live progress bar (`⣻⣽⣾...`) prints particle count and steps/sec.

**Output:** written under `../simulation_results/kepler_vs_integrator/integrator/` (relative to
`damage_core/`, i.e. `<repo root>/simulation_results/...`):
- `velocityIn.txt` / `velocityOut.txt`, `positionIn.txt` / `positionOut.txt`, `indexIn.txt` /
  `indexOut.txt` — one row per particle, in/out of the box
- `TOF.txt` — time-of-flight per particle
- `parameters.json` — run metadata (step, size, box, mass, timing, etc.)

**⚠️ Currently broken:** running it with the shipped defaults crashes immediately:
```
File "damage_core\particles.py", line 63-64, in assignPosition
    positions = self.Distribution.assignPositionOnEdge(...)   # returns a (position, face) tuple
    return positions   # ...but this doesn't unpack it, so self.position becomes malformed
ValueError: setting an array element with a sequence...
```
`assignPositionOnEdge` returns `(positions, face)`, but
[`damage_core/particles.py:63`](damage_core/particles.py) assigns the whole tuple to
`self.position` instead of unpacking it. The sibling copy in `Kdamage_coreCopy/particles.py:43`
does this correctly (`positions, face = ...`).

### 2. Kepler method, single-process (`Kdamage_coreCopy/`)

The analytic/geometric solver (§3.3): instead of stepping through time, it solves each particle's
hyperbolic Kepler orbit (and IHO orbit if it enters the star) in closed form directly to its
box-crossing point. "Single-process" refers to the outer particle loop — internally, the
box-crossing solve (`Ksolver.pickTheSolution` → `daskKeplerCrossing`) still uses `dask.array` with
a local threaded scheduler by default, so `dask` must be installed for a normal run here too, not
just to satisfy an import.

```bash
cd Kdamage_coreCopy
python simulation.py
```

**Parameters**, in [`Kdamage_coreCopy/simulation.py:320-360`](Kdamage_coreCopy/simulation.py):
`size` (total particles), `boxSize`, `frameVelocity`, star `mass`/`radius`,
`distributionVelocity`, plus `v_max`/`v_step` for the output histogram binning. Particles are
processed in chunks of `CHUNK_SIZE` (100,000,000 by default) to bound memory.

⚠️ The shipped `__main__` block also sets `"test": True` with
`test_type: "init_velocity_distribution"`, which pops up a blocking `matplotlib` window
(`plt.show()`) showing velocity-distribution histograms before the run continues, plus another
plot at the end for `"distribution"`. Set `"test": False` for a normal run.

**What happens:** for each chunk — generate particles on the box faces → scale into the potential
→ vectorized check of which particles' hyperbola actually clips the star (`will_hit_star_vec`) →
for star-hitters, solve entry point then an isotropic-harmonic-oscillator exit → for everyone
else, solve the box-plane crossing directly → unscale and bin into a velocity histogram. Progress
prints per chunk: efficiency (`Úspěšnost:`), memory use, and an ETA.

**Output:** a single directory under `../simulation_results/_test_/` (relative to
`Kdamage_coreCopy/`, i.e. `<repo root>/simulation_results/_test_/`):
- `histogram.txt` — tab-separated `lower_edge / upper_edge / values` velocity histogram
- `parameters.json` — run metadata, including `crossing_fraction` (fraction of particles whose
  trajectory intersected the star)

### 3. Kepler + Dask (`damage_core_KeplerDask/`)

Same geometric solver as above, but auto-detects hardware (cores/NUMA nodes/RAM), picks a chunk
size via a `tracemalloc` memory benchmark, and distributes chunks across a local (or cluster)
`dask.distributed` cluster. This is the "production run" implementation referenced in the thesis.

```bash
cd damage_core_KeplerDask
python simulation.py
```

**Parameters**, in
[`damage_core_KeplerDask/simulation.py:296-312`](damage_core_KeplerDask/simulation.py): `size`,
`boxSize`, `frameVelocity`, star `mass`/`radius`, `distributionVelocity`, `v_max`/`v_step`, and
`save_directory`.

**What happens:** it benchmarks memory-per-particle on a small sample, computes a `CHUNK_SIZE`
(clamped to 5,000–500,000) that fits your available RAM, starts a local `dask.distributed.Client`,
prints a **Dask dashboard URL** (`http://127.0.0.1:8787/status` — open it in a browser to watch
the run live), then maps the chunk-solving function across a `dask.bag` with a `tqdm` progress
bar, and finally sums all chunks' histograms.

**Output**, unlike the other two, is **not relative to the repo** — it's written under your
**home directory** (`Path.home()`), stripping any leading `/` from `save_directory`:
- `~/<save_directory>/histograms/histogram_GFV<distributionVelocity>.txt`
- `~/<save_directory>/outputs/parameters_GFV<distributionVelocity>.json`

(e.g. on Windows with the default `save_directory: "/results/test/"`, that's
`C:\Users\<you>\results\test\...`.)

**⚠️ Currently broken out of the box:**
```
File "damage_core_KeplerDask\Ksolver.py", line 617, in pickTheSolution
    import keplerOrbit
ModuleNotFoundError: No module named 'keplerOrbit'
```
`damage_core_KeplerDask/` is missing `keplerOrbit.py` — it only exists in `Kdamage_coreCopy/`.
Copying `Kdamage_coreCopy/keplerOrbit.py` into `damage_core_KeplerDask/` fixes this.

**⚠️ Also worth knowing:** for a `size` smaller than the auto-computed `CHUNK_SIZE` (easy to hit on
a quick test run), the chunking loop still runs one full `CHUNK_SIZE`-sized chunk *plus* a
`size % CHUNK_SIZE` remainder chunk — so a "quick test" with `size=5000` can actually simulate
~505,000 particles, not 5,000. This only matters for small test runs; at production scale
(`size` ≫ `CHUNK_SIZE`) the chunking is correct.

### Summary table

| | Method | Directory | Needs Dask? | Output location |
|---|---|---|---|---|
| 1 | Step (Yoshida4) | `damage_core/` | No | `<repo>/simulation_results/kepler_vs_integrator/integrator/` |
| 2 | Kepler (geometric) | `Kdamage_coreCopy/` | Yes, locally (`dask.array`, threaded, per box-crossing solve) | `<repo>/simulation_results/_test_/` |
| 3 | Kepler + Dask | `damage_core_KeplerDask/` | Yes, distributed (`dask.distributed.Client` across the whole run) | `~/<save_directory>/{histograms,outputs}/` |
