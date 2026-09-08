# Co smazat / co nepatří do repozitáře DaMaGE

Audit celého repa z pohledu "co je odpad, duplicita, nebo tematicky mimo" (téma repa = numerická simulace gravitačního praku temné hmoty na hvězdách). Psáno nezávisle na `cleanup_recommendations.md`/`damage_core_structure.md` (existující audit z 20. 7.) — obsahově se místy překrývají, ale tenhle navíc ověřuje, co je opravdu **trackované v gitu** vs. jen na disku, a co je právě **staged ke commitu**.

Řazeno od nejjistějšího/nejbezpečnějšího po "vyžaduje tvé rozhodnutí".

---

## 0. Pozor — tohle je staged a chystá se to commitnout

`git status` ukazuje, že následující soubory jsou `A`/`AM` (přidané/staged), tedy při nejbližším `git commit` skončí natrvalo v historii, pokud je teď neodstraníš ze stage:

- **`bispinor.py`** (root) — vizualizace Diracovy rovnice/bispinorů (QFT), s tématem gravitačního praku temné hmoty nemá nic společného.
- **`hit_area.ipynb`, `mass.ipynb`, `map.py`, `map_continents.py`, `map_grad.py`, `map_laplace.py`, `map_plato.py`** (root) — `map*.py` je vizualizace topografie Země (ETOPO dataset, Plotly), `mass.ipynb`/`hit_area.ipynb` nemají zjevnou souvislost s DM simulací.
- **`damage_core_KeplerDask/vvvv.py`**, **`evaluators/ddd.ipynb`**, **`evaluators/lplpl.py`** — bezvýznamná/placeholder jména, vypadají jako rozpracované scratch soubory.
- **`paper/Nunit.pickle`** (84 MB!) — binární pickle přidávaný do gitu. I kdyby byl potřeba, binárka přes 80 MB nepatří do git historie (git ji bude tahat navždy při každém klonu).

Doporučení: `git restore --staged <soubor>` u těch, co nechceš commitnout, než uděláš další commit. U `Nunit.pickle` zvlášť — pokud je to skutečně potřebný datový soubor, patří do Git LFS nebo úplně mimo verzování, ne do běžného commitu.

---

## 1. Bezpečné rychlé smazání (disk, nic netrackované)

| Co | Velikost | Proč | Akce |
|---|---|---|---|
| `evaluation/.claude/worktrees/` | **1.1 GB** | 6 starých worktree kopií z předchozích Claude Code session (`charming-cohen`, `determined-davinci`, `inspiring-brown`, `pensive-poincare`, `sleepy-buck`, `sleepy-haslett`), všechny na stejném commitu jako `main` (`9410ffc`) — žádné unikátní commity. Netrackované, jen zabírají místo. | `git worktree remove <cesta>` pro každou (ne ručně `rm -rf`, git by pak měl "duchy" ve `.git/worktrees/`), poté `git worktree prune`. Předtím `git status` v každé, jestli tam nemáš rozdělanou práci. |
| `out/` | 24 KB (ale obsahuje vlastní `.idea/`, `.venv/`, `.vs/`) | Vypadá jako omylem vytvořená vnořená kopie/build output, nikde v repu nereferencovaná. Netrackované. | Smazat. |
| `.venv/` | 1.9 GB | Virtuální prostředí, nikdy nepatří do gitu (naštěstí netrackované). | Smazat z disku (ne z gitu, tam není), přidat do `.gitignore`. |
| `.DS_Store` (23×) | drobné | macOS junk, netrackované, ale žádné negitignorované. | `find . -name .DS_Store -delete`, přidat `.DS_Store` do `.gitignore`. |
| `Experiments/` | 0 B | Prázdný adresář, žádný obsah. | Smazat (git prázdné adresáře stejně netrackuje). |

---

## 2. Trackované v gitu, ale nemělo by být (git rm --cached + .gitignore)

Tohle **je** v git historii, takže „smazat ze disku" nestačí — je potřeba `git rm -r --cached <cesta>` a doplnit `.gitignore` (aktuálně obsahuje jen `simulation_results/*`).

| Co | Ověřeno | Doporučení |
|---|---|---|
| `.idea/` | `git ls-files .idea` vrací výsledky — **je trackované** (`DaMaGE.iml`, `.name`, …) | `git rm -r --cached .idea`, přidat `.idea/` do `.gitignore` |
| `.vs/` | `git ls-files .vs` vrací výsledky, včetně binárních `.vsidx` souborů | `git rm -r --cached .vs`, přidat `.vs/` do `.gitignore` |
| `__pycache__/` | **48 `.pyc` souborů trackovaných** napříč repem (mimo worktrees) | `git rm -r --cached '*__pycache__*'`, přidat `__pycache__/` a `*.pyc` do `.gitignore` |
| `Old_code/old/` | Celé trackované, včetně vlastního `.gitignore`, `.gitattributes`, `qodana.yaml` a vlastních `__pycache__/*.pyc` | Adresář se sám hlásí jako "old" — buď smazat, nebo přesunout mimo aktivní strom (`archive/`) |
| `Gdamage_core/__pycache__/*`, `Kdamage_core/__pycache__/*` | Git status je ukazuje jako `D` (smazané v pracovním stromu, ale ještě ve stage/historii) | Dokončit smazání: `git rm -r --cached Gdamage_core Kdamage_core` a commitnout, ať to zmizí i z indexu |

Po tomhle kroku stojí za zvážení `.gitignore` doplnit i o `*.log`, `.pytest_cache/`, `*.pkl`, `*.pickle` (viz [§5](#5-velké-binární-soubory-a-generované-artefakty)).

---

## 3. Duplicitní "core" balíčky — **není to prosté smazání**

`damage_core/`, `Kdamage_coreCopy/` a `damage_core_KeplerDask/` vypadají jako tři kopie téhož, ale nejsou úplně zaměnitelné:

- ~~`damage_core_KeplerDask/simulation.py:59` dělal `from Kdamage_coreCopy.Ksolver import will_hit_star_vec` — živá cross-package závislost.~~ **Opraveno v této session** — přesměrováno na lokální `Ksolver.will_hit_star_vec` (obě kopie `Ksolver.py` měly tuhle funkci stejnou, ověřeno diffem i tím, že po dočasném přejmenování `Kdamage_coreCopy/` pryč `chunk_run()` proběhl beze změny). `damage_core_KeplerDask/` je teď na `Kdamage_coreCopy/` nezávislé.
- `damage_core/` je bachelor's-era verze (jen Euler/Yoshida step method, jedna hvězda, žádný Kepler solver, žádný Dask) — je to funkční předchůdce, ne mrtvý kód, ale nereflektuje popis produkčního běhu z diplomky (viz `THESIS_CODE_MAPPING.md` §4.5).
- `Kdamage_core/` (bez přípony Copy) je už prázdný — viz [§1](#1-bezpečné-rychlé-smazání-disk-nic-netrackované)/[§2](#2-trackované-v-gitu-ale-nemělo-by-být-git-rm---cached--gitignore), jeho smazání je jen dokončení už rozjeté operace.

**Doporučení:** nejde o "smaž duplikát", ale o vědomé sloučení. Buď (a) `Kdamage_coreCopy` přejmenovat/sloučit do `damage_core_KeplerDask` a opravit import, nebo (b) rozhodnout který je "canonical" pro finální verzi práce a zbylé přejmenovat na jasně označené archivy mimo hlavní strom (`archive/damage_core_v1/` apod.) — ne nechávat tři podobně pojmenované balíčky vedle sebe v rootu, kde si každý čtenář musí sám domýšlet, který je aktuální (viz i moje poznámka v `THESIS_CODE_MAPPING.md` §2).

Uvnitř všech tří navíc leží stejné scratch soubory (`ccc.py`, `pokus.py`, `ttt.py`) — ty smazat bez ohledu na výsledek konsolidace (viz [§6](#6-scratch-soubory-podle-názvu)).

---

## 4. Tematicky mimo projekt (temná hmota / gravitační prak)

Přečetl jsem začátek/docstring každého — žádné nesouvisí s rozptylem temné hmoty na hvězdách:

| Co | O čem to je |
|---|---|
| `grav/` (`kerr_anim.py`, `kerr_geodesics.py`, `kerr_river.py`, `kerr_river_grid.py`, `simulation.py`) | Geodetiky rotující (Kerr) černé díry — obecná relativita, nesouvisí s newtonovským gravitačním prakem, který je předmětem práce |
| `bispinor.py` | Diracova rovnice / bispinory — samostatný QFT vedlejší projekt (viz i [§0](#0-pozor--tohle-je-staged-a-chystá-se-to-commitnout), je navíc staged) |
| `map.py`, `map_continents.py`, `map_grad.py`, `map_laplace.py`, `map_plato.py` | Vizualizace topografie Země (ETOPO dataset, Plotly 3D povrchy) — geodesie, ne DM |
| `evaluation/` (velká část) | `kalman_animation.py`, `dual_basis_animation.py`/`dual_basis_notebook.ipynb`, `gravitational_waves_animation.ipynb`, `everhart_restricted_three_body.ipynb`, `michel_parameters.py`/`.pdf`/`.png` (parametry rozpadu mionu), `recoil_spectrum_beta.py` (beta rozpad), `statnice.html` (poznámky ke státnicím) — vypadá to na společný adresář pro *jiné* kurzy/přípravu na státnice, ne na tuto diplomku. Shoduje se to s tím, že `evaluation/` je i pracovní adresář této Claude Code session (`cwd`), takže je pochopitelné, že se sem nastřádaly věci z více projektů. |

**Doporučení:** `grav/`, `bispinor.py`, `map*.py` a netematickou část `evaluation/` přesunout do samostatného repozitáře/složky mimo `DaMaGE` — v diplomce o gravitačním praku temné hmoty nemají co dělat a matou strukturu (a u `bispinor.py` navíc hrozí, že skončí v historii, viz §0).

## 4b. `evaluation/` vs `evaluators/` — pravděpodobně jedna nahrazuje druhou

- `evaluators/` — aktivně udržovaná, obsahuje skutečné analytické notebooky vázané na diplomku (`EXACT_SOLUTION.ipynb`, `evaluation_kepler.ipynb`, `numericalConsistency.py`, `density_model.py`, `dm_distributions.py` — všechny podrobně zmapované v `THESIS_CODE_MAPPING.md`).
- `evaluation/` — starší, obsahuje jak DM-relevantní věci (`milkyWay.py`, `convergency.ipynb`, `recoil_spectrum_beta.py` — pozor, název zavádí, recoil spektrum souvisí s detekcí, ale organizačně je to mimo `evaluators/`), tak zjevně nesouvisející scratch (viz [§4](#4-tematicky-mimo-projekt-temná-hmota--gravitační-prak) výše).

**Doporučení:** než `evaluation/` smažeš nebo přesuneš, ručně protřídit — cokoliv DM-relevantní (pokud existuje a nemá ekvivalent v `evaluators/`) přesunout tam, zbytek pryč z tohoto repa.

---

## 5. Velké binární soubory a generované artefakty

| Co | Velikost | Poznámka |
|---|---|---|
| `paper/Nunit.pickle` | 84 MB, **trackované** | Viz [§0](#0-pozor--tohle-je-staged-a-chystá-se-to-commitnout) — patří do Git LFS nebo úplně mimo git |
| `Tools/myfile.tex` | 29 MB | Podezřele velké na `.tex` zdroják (typicky KB) — pravděpodobně obsahuje embedded binární data nebo je poškozený/vygenerovaný omylem |
| `paper/data.pkl`, `paper/function_cache.pkl` | menší, ale cache soubory | Cache výstupy, neměly by být v gitu — regenerovatelné z kódu |
| `evaluators/*.pickle`, `evaluators/etas/*.pickle` (`tMB.pickle`, `tsallis.pickle`, `alt.pickle`, `empirical.pickle`, `SHM.pkl`) | menší | Stejně — cache/výstupní data vedle zdrojového kódu, patří do negitignorovaného `outputs/` adresáře, ne do repa |
| ~126 `*.png`/`*.pdf`/`*.eps` vygenerovaných grafů (`evaluators/`, `evaluation/`, `paper/`, `Old_code/old/`) | různé | Regenerovatelné z kódu — typický kandidát na `.gitignore`, ne na verzování |

---

## 6. Scratch soubory (podle názvu)

Bezvýznamná/dočasná jména napříč repem — kandidáti na smazání bez dalšího zkoumání obsahu (u těch v `evaluators/`/`damage_core_KeplerDask/` navíc platí, že jsou právě teď **staged**, viz §0):

- Root: `mass.ipynb`, `uzNwm.py`, `lol.py`, `hit_area.ipynb`, `kkk.ipynb`, `psi_kusy_pokusy.ipynb`, `pokusy.py` (0 B, prázdný)
- `damage_core/ccc.py`
- `Kdamage_coreCopy/ccc.py`, `pokus.py`, `ttt.py`, `dd.ipynb`
- `damage_core_KeplerDask/ccc.py`, `pokus.py`, `ttt.py`, `vvvv.py`
- `evaluators/ddd.ipynb`, `evaluators/lplpl.py`
- `playground/nnnn.py`
- `paper/"wtf not work.png"` (název souboru doslova říká, co se s ním stalo)
- `paper/orbit/cube_and_hyperbola_matlab.asv` — MATLAB autosave soubor, nikdy nepatří do gitu

---

## 7. Prázdné/mrtvé soubory

- [`damage_core/accelerator.py`](damage_core/accelerator.py) — 0 bytů.
- `damage_core/simulationVariables.py` — 0 bytů, nikde nereferencovaný (dle `damage_core_structure.md`).
- [`evaluators/etas/eta_plotter.py`](evaluators/etas/eta_plotter.py) — 0 bytů; skutečná logika je v `eta_plotter.ipynb` stejného jména — matoucí past, buď `.py` smazat, nebo doplnit obsahem.
- `damage_core/allStars.py` — subprocess volá `entire_simulation.py`, který v adresáři neexistuje → rozbitý skript, nejde spustit.

---

## 8. Menší nepřehlednosti (nejsou "smazat", ale stojí za zvážení)

- `Bin dynamics/` — název adresáře obsahuje mezeru (nedoporučená praxe bez ohledu na obsah), obsahuje jediný soubor (`bin_dynamics.ipynb`).
- `histogram/histogram.py` — jediný soubor v samostatném adresáři, mimo balíček; stojí za ověření, jestli `damage_core*`/`evaluators` už nemá stejnou logiku duplicitně, než ho tam necháš ležet osamocený.
- `fluxOfSystem.py` / `fluxOfSystem_repair.py` / `fluxOfSystem_zeromass.py` / `fluxOfStar.py` (v `damage_core*`) — čtyři skoro identické batch-driver varianty; kandidát na sjednocení do jednoho parametrizovaného skriptu.
- `comparator.py` v rootu vs. smazaný `comparator.ipynb` (dle gitu) — vypadá na rozdělanou migraci notebook → script; buď dokončit, nebo `comparator.py` taky smazat, pokud migrace nikam nevede.

---

## Shrnutí — doporučené pořadí kroků

1. **Než commitneš:** `git restore --staged` u `bispinor.py`, `map*.py`, `Nunit.pickle` a ostatních scratch souborů z [§0](#0-pozor--tohle-je-staged-a-chystá-se-to-commitnout), pokud je nechceš natrvalo v historii.
2. **Bez rizika:** smazat obsah [§1](#1-bezpečné-rychlé-smazání-disk-nic-netrackované) (worktrees přes `git worktree remove`, ne `rm -rf`).
3. **Vyžaduje `git rm --cached`:** vyčistit [§2](#2-trackované-v-gitu-ale-nemělo-by-být-git-rm---cached--gitignore) a rozšířit `.gitignore`.
4. **Vyžaduje rozhodnutí, ne jen smazání:** [§3](#3-duplicitní-core-balíčky--není-to-prosté-smazání) (sloučení core balíčků) a [§4b](#4b-evaluation-vs-evaluators--pravděpodobně-jedna-nahrazuje-druhou) (evaluation/ vs evaluators/).
5. **Klidně smazat rovnou:** [§4](#4-tematicky-mimo-projekt-temná-hmota--gravitační-prak) (mimo-téma), [§6](#6-scratch-soubory-podle-názvu) (scratch), [§7](#7-prázdnémrtvé-soubory) (prázdné soubory).
