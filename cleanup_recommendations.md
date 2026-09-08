# Doporučení na úklid repozitáře DaMaGE

Audit celého repa (mimo hloubkovou analýzu `damage_core/`, ta je v
[`damage_core_structure.md`](damage_core_structure.md)). Řazeno podle dopadu.

## 1. Rychlé velké výhry

| Co | Proč | Doporučení |
|---|---|---|
| `evaluation/.claude/worktrees/` | **1.1 GB** starých Claude Code agent worktreů (6×), každý obsahuje vlastní vnořenou kopii celého repa. Netrackované, není v `.gitignore`. | Smazat. Přidat `.claude/worktrees/` do `.gitignore`. |
| `out/` | Plná vnořená kopie repa včetně vlastního `.git`, `.venv`, `.idea`, `.vs`. Netrackované, nikde jinde v repu nereferencované. | Smazat. |
| `Kdamage_core/` | Obsahuje pouze `__pycache__` (29 starých `.pyc`), žádný zdrojový soubor. Mrtvé. | Smazat. |

## 2. Duplicitní "core" balíčky — **není to prosté smazání**

`damage_core/`, `Kdamage_coreCopy/` a `damage_core_KeplerDask/` nejsou jen zastaralé kopie —
tvoří řetězec rostoucího rozsahu (base → +Kepler → +Kepler+Dask) a jsou vzájemně provázané:

- `Kdamage_coreCopy/` přidává reálnou práci na Kepler solveru (`Ksolver.py`, `TOF.py`,
  `keplerOrbit.py`, `keplerTools.py`, `next_crossing.py`, `hyperbola_plot*.py`,
  `scaling*.py`), naposledy upraveno 2025-12-20 (den po `damage_core/`).
- `damage_core_KeplerDask/simulation.py:59` dělá
  `from Kdamage_coreCopy.Ksolver import will_hit_star_vec` — **živá závislost**, tahle dvojice
  se nedá bezpečně smazat bez refaktoru importu. `damage_core_KeplerDask/` je nejnovější
  (2025-12-21) a navíc obsahuje 11 zapomenutých log souborů (`simulation.log`,
  `sim_*.log`, `simulation_20251217_*.log`, ~316 KB).

**Doporučení:** nejde o "smaž duplikát", ale o vědomé sloučení — buď (a) `Kdamage_coreCopy` a
`damage_core_KeplerDask` sjednotit do jednoho balíčku a `damage_core/` z něj udělat podmnožinu,
nebo (b) rozhodnout, který je "canonical" pro finální verzi práce, a zbylé dva přejmenovat na
jasně označené archivy (např. `archive/` mimo hlavní strom) — ne nechávat tři podobně
pojmenované balíčky vedle sebe v rootu.

Uvnitř obou navíc leží scratch soubory (`ccc.py`, `pokus.py`, `ttt.py`, `dd.ipynb`,
`vvvv.py`, `hyperParameter_uznwm.py`) — ty smazat bez ohledu na výsledek konsolidace.

## 3. `evaluation/` vs `evaluators/` — pravděpodobně jedna zastaralá verze druhé

- `evaluators/` — 51 položek, naposledy upraveno 2025-12-16. Skutečné analytické notebooky
  (`EXACT_SOLUTION.ipynb`, `evaluation_kepler.ipynb`, `numericalConsistency.py`) pomíchané
  s cache daty (`*.pickle`) a scratch soubory (`ddd.ipynb`, `lplpl.py`).
- `evaluation/` — 23 položek, naposledy upraveno 2025-10-01 (o 2.5 měsíce starší). Vlastní
  fyzikální skripty (`macroscale.py`, `milkyWay.py`, `convergency.py`, `recoil_spectrum_beta.py`)
  + animační notebooky (`kalman_animation.py`, `gravitational_waves_animation.ipynb`,
  `dual_basis_animation.py`), které v `evaluators/` nemají ekvivalent.
- Obě obsahují identicky pojmenovaný `entire_evaluation.ipynb` — silný signál, že jedna
  nahradila druhou.

**Doporučení:** `evaluators/` vypadá jako aktivně udržovaná verze. Před smazáním `evaluation/`
ale ručně protřídit animační/fyzikální skripty bez ekvivalentu (`kalman_*`,
`gravitational_waves_*`, `macroscale.py`, `milkyWay.py`, `convergency.py`,
`recoil_spectrum_beta.py`) — ty buď přesunout do `evaluators/`, nebo vědomě zahodit.

## 4. Scratch/odpadní soubory (podle názvu)

Bezvýznamná/dočasná jména, kandidáti na smazání bez dalšího zkoumání obsahu:

- `damage_core/ccc.py`
- `Kdamage_coreCopy/ccc.py`, `pokus.py`, `ttt.py`, `dd.ipynb`
- `damage_core_KeplerDask/ccc.py`, `pokus.py`, `ttt.py`, `vvvv.py`
- `evaluators/ddd.ipynb`
- `evaluation/pokusy.py`
- `playground/nnnn.py`
- top-level: `mass.ipynb`, `uzNwm.py`, `lol.py`, `hit_area.ipynb`, `pokusy.py` (prázdný, 0 B),
  `psi_kusy_pokusy.ipynb`, `kkk.ipynb`

## 5. Generované artefakty, co by neměly být v gitu

`.gitignore` aktuálně obsahuje jen `simulation_results/*` — nic z tohohle není ignorováno:

- `__pycache__/` (11× mimo `.venv`/worktrees), `.pytest_cache/` (`damage_core/`)
- `.DS_Store` (18×), `.idea/`, `.vs/`, `.venv/` (top-level)
- `*.log` simulační logy — 11 souborů, všechny v `damage_core_KeplerDask/`
- `*.pkl`/`*.pickle` — 8× v `evaluators/` (+`evaluators/etas/`), 2× v `paper/`
- `*.png`/`*.pdf`/`*.eps` vygenerované grafy vedle zdrojového kódu — ~126 souborů
  (`evaluators/`, `evaluation/`, `Old_code/old/`, ...)

**Doporučení:** doplnit do `.gitignore`: `__pycache__/`, `*.pyc`, `.pytest_cache/`,
`.DS_Store`, `.idea/`, `.vs/`, `.venv/`, `*.log`, `.claude/worktrees/`. U `*.pkl`/`*.png`/`*.pdf`
zvážit adresář `outputs/` mimo verzování, pokud jde skutečně o regenerovatelná data.

## 6. Soubory tematicky mimo projekt (temná hmota / gravitační prak)

Přečteno prvních ~20 řádků/docstring každého — žádný nesouvisí s rozptylem temné hmoty na
hvězdách:

| Soubor | O čem to je |
|---|---|
| `map.py`, `map_continents.py`, `map_grad.py`, `map_laplace.py`, `map_plato.py` | Vizualizace topografie Země z ETOPO datasetu (Plotly 3D povrchy) — jedna rodina experimentů, nic společného s DM |
| `bispinor.py` | Diracova rovnice / bispinory, relativistická QFT animace — vypadá na samostatný QFT vedlejší projekt |
| `grav/kerr_anim.py`, `kerr_geodesics.py`, `kerr_river.py`, `kerr_river_grid.py` | Geodetiky rotující (Kerr) černé díry — obecná relativita, ne rozptyl DM na hvězdách |
| `histogram/histogram.py` | Obecná histogramová utilita — možná relevantní pro VDF histogramy, ale leží osamocená mimo balíček; stojí za ověření, jestli `damage_core`/`evaluators` už nemá stejnou logiku duplicitně |

**Doporučení:** `map*.py`, `bispinor.py` a `grav/` přesunout mimo tento repozitář (do
samostatného playground/QFT repa) — v diplomové práci o gravitačním praku temné hmoty nemají
co dělat a matou strukturu.

## 7. Další nepřehlednosti

- `Old_code/old/` — cca 25 souborů explicitně označených jako legacy (`main.py`, `animate.py`,
  staré grafy). Kandidát na smazání nebo přesun do archivu mimo aktivní strom.
- `Experiments/` — prázdný adresář, žádný obsah.
- `playground/` — mix scratch souborů s nejasnými názvy (`nnnn.py`, `final8minutes.ipynb`).
- `Bin dynamics/` — název adresáře obsahuje mezeru (špatná praxe bez ohledu na obsah).
- `comparator.py`/`comparatorTools.py`/`compareAll.ipynb` — leží v rootu mimo libovolný balíček;
  `comparator.ipynb` byl dle git statusu smazán zatímco `comparator.py` existuje, vypadá to na
  rozdělanou migraci notebook → script, stojí za dokončení nebo úklid.

## 8. Specificky v `damage_core/` (viz [`damage_core_structure.md`](damage_core_structure.md))

- `accelerator.py`, `simulationVariables.py` — prázdné soubory, nikde nepoužité.
- `allStars.py` — subprocess volá `entire_simulation.py`, který v `damage_core/` neexistuje —
  rozbitý skript.
- `particles.py` vs `particles_body.py` — pravděpodobný bug z nedokončeného refaktoru
  (self-import, prohozené moduly) — **oprava kódu, ne úklid**, ale stojí za prioritu.
- `fluxOfSystem.py` / `fluxOfSystem_repair.py` / `fluxOfSystem_zeromass.py` / `fluxOfStar.py` —
  čtyři skoro identické batch driver varianty. Stojí za sjednocení do jednoho parametrizovaného
  skriptu (star type + scheduling strategy jako argumenty) místo čtyř kopií.
