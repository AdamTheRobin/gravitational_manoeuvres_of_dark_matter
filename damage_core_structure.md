# Struktura `damage_core`

Mapování modulů `damage_core/` na koncepty z diplomové práce (Simulation Box, Particle
Synthesiser, Step Method / Yoshida integrátor, Isotropic Harmonic Oscillator, stellar density
profily) a graf toho, co reálně volá co.

## Moduly podle role

### Vstupní body (batch drivery, `if __name__ == "__main__"` nebo runnable skripty)

| Soubor | Co dělá |
|---|---|
| `runFullSimulation.py` | Iteruje typy hvězd, pro každý spustí subprocesem `fluxOfSystem_repair.py`. Aktuálně hardcoded jen na `["G"]`. |
| `fluxOfSystem.py` | Batch driver — sweep přes rychlosti pro hvězdu zadanou CLI argumentem (`sys.argv[1]`), škáluje box podle hmotnosti hvězdy. |
| `fluxOfSystem_repair.py` | Varianta `fluxOfSystem.py` s průběžným (rolling) plánováním procesů místo round-robin. |
| `fluxOfSystem_zeromass.py` | Kontrolní/sanity-check varianta s pevnou nulovou hmotností. |
| `fluxOfStar.py` | Sweep přes rychlosti pro jednu defaultní hvězdu (bez CLI argumentu). |
| `big_brother.py` | Multiprocess launcher přes `damage_core.simulation.Simulation` (package-qualified import — nutno spouštět z rootu repa). |
| `ccc.py` | Subprocess batch driver nad `fluxOfSystem_repair.py`, bez `__main__` guardu. |
| `allStars.py` | Subprocess batch driver — **volá `entire_simulation.py`, který v `damage_core/` neexistuje** (rozbitý skript). |
| `test_prerequizities.py` | `unittest` entry point, obsahuje jen triviální/placeholder test. |

### Orchestrátor

| Soubor | Co dělá |
|---|---|
| `simulation.py` | Centrální `Simulation` třída — příprava částic, equilibrium seeding, Step Method smyčka (Yoshida4), uzavření/transformace rámců, uložení výsledků. Fyzikální jádro práce. |

### Fyzikální jádro

| Soubor | Co dělá |
|---|---|
| `particles_body.py` | **Particle Synthesiser** — `ParticleCrestClass` (acceptance-rejection generování na stěnách boxu), `ActiveParticlesClass`, `ParticleGraveyardClass`, `ParticleTracker`. |
| `particles.py` | Bázová `Particles` třída + `Tracker`. Viz ⚠️ níže — pravděpodobně nekonzistentní s `particles_body.py`. |
| `potential.py` | `oneUniformStarSystem` — gravitační potenciál jedné hvězdy (Isotropic Harmonic Oscillator), škálování rychlosti do/z potenciálové jámy. |
| `stepMethod.py` | **Step Method** — `staticExplicitEuler`, `RungeKuttaNystrom`, `Yoshida4` (primární 4. řádu symplektický integrátor z práce). |
| `box.py` | `validate()` — kontrola, zda jsou částice stále uvnitř pohyblivého simulačního boxu. |
| `equilibrium.py` | Předsimulační naplnění boxu a iterace Step Method do ustáleného stavu (`EquilibriumClass`, `randomPositionEquilibriumClass`). |
| `pivotSearch.py` | Systematická (ne náhodná) mřížka pozic/rychlostí pro porovnání Geometric Method vs. Step Method. |

### Data / konfigurace

| Soubor | Co dělá |
|---|---|
| `constants.py` | Fyzikální konstanty, převodní tabulka jednotek, parametry Mléčné dráhy (`MW` dict). |
| `starDictionary.py` | Tabulka typů hvězd (O,B,A,F,G,K,M,BD,WD,NS,BH) s hmotností/poloměrem. |
| `directories.py` | Pomocné funkce pro tvorbu timestampovaných výstupních adresářů. |
| `test_checks.py` | Feature-flag dict `tc` (přepínače debug grafů). |
| `core_dependencies.py` | Shim `import numpy, pandas, matplotlib, seaborn, pickle` pro wildcard import (používá jen `big_brother.py`). |

### Mrtvé/prázdné soubory

| Soubor | Stav |
|---|---|
| `accelerator.py` | Prázdný soubor (0 bytů). |
| `simulationVariables.py` | Prázdný soubor (0 bytů), nikde nereferencovaný. |

## ⚠️ Nalezená nekonzistence: `particles.py` vs `particles_body.py`

`particles_body.py` řádek 5 dělá `from particles_body import Particles` — self-import (třída
`Particles` v tomto souboru vůbec není definovaná, je jen v `particles.py`). Zároveň
`simulation.py`, `pivotSearch.py` a `test_prerequizities.py` dělají `import particles as p` /
`from particles import ...`, ale používají třídy (`ParticleCrestClass`, `ActiveParticlesClass`,
`ParticleGraveyardClass`, `ParticleTracker`), které jsou definované v `particles_body.py`, ne
v `particles.py`. Vypadá to na nedokončený refaktor/přejmenování modulu — při izolovaném
spuštění by to mělo spadnout na `AttributeError`/`ImportError`. Stojí za samostatnou opravu,
neopravoval jsem to automaticky.

## Graf volání (Mermaid)

```mermaid
flowchart TD
    subgraph entry["Vstupní body / batch drivery"]
        runFullSimulation["runFullSimulation.py"]
        fluxOfSystem["fluxOfSystem.py"]
        fluxOfSystem_repair["fluxOfSystem_repair.py"]
        fluxOfSystem_zeromass["fluxOfSystem_zeromass.py"]
        fluxOfStar["fluxOfStar.py"]
        big_brother["big_brother.py"]
        ccc["ccc.py"]
        allStars["allStars.py ⚠️ rozbité"]
    end

    subgraph orchestrator["Orchestrátor"]
        simulation["simulation.py\nSimulation"]
    end

    subgraph physics["Fyzikální jádro"]
        particles_body["particles_body.py\nParticleCrestClass / ActiveParticlesClass\nParticleGraveyardClass / ParticleTracker"]
        particles["particles.py\nParticles / Tracker"]
        potential["potential.py\noneUniformStarSystem"]
        stepMethod["stepMethod.py\nYoshida4 / staticExplicitEuler / RungeKuttaNystrom"]
        box["box.py\nvalidate"]
        equilibrium["equilibrium.py\nrandomPositionEquilibriumClass"]
        pivotSearch["pivotSearch.py"]
    end

    subgraph data["Data / konfigurace"]
        constants["constants.py"]
        starDictionary["starDictionary.py"]
        directories["directories.py"]
        test_checks["test_checks.py"]
        core_dependencies["core_dependencies.py"]
    end

    subgraph tests["Testy"]
        test_prerequizities["test_prerequizities.py"]
    end

    runFullSimulation -. subprocess .-> fluxOfSystem_repair
    ccc -. subprocess .-> fluxOfSystem_repair
    allStars -. "subprocess, chybí entire_simulation.py" .-> allStars

    runFullSimulation --> starDictionary
    ccc --> starDictionary
    allStars --> starDictionary
    fluxOfSystem --> starDictionary
    fluxOfSystem_repair --> starDictionary
    fluxOfSystem_zeromass --> starDictionary

    fluxOfSystem --> simulation
    fluxOfSystem_repair --> simulation
    fluxOfSystem_zeromass --> simulation
    fluxOfStar --> simulation
    big_brother --> simulation
    big_brother --> core_dependencies

    simulation --> particles_body
    simulation --> potential
    simulation --> stepMethod
    simulation --> equilibrium
    simulation --> box
    simulation --> directories
    simulation --> starDictionary
    simulation --> test_checks

    equilibrium --> stepMethod
    equilibrium --> box
    equilibrium --> potential

    pivotSearch --> particles
    pivotSearch --> box
    pivotSearch --> potential
    pivotSearch --> stepMethod

    stepMethod --> potential
    potential --> constants
    starDictionary --> constants

    test_prerequizities --> particles

    classDef broken fill:#fee,stroke:#c00,color:#900;
    class allStars broken;
```

## Použití mimo `damage_core/`

Ze zbytku repozitáře je reálně importováno jen:

- `constants.py` — z `evaluation/milkyWay.py`, `evaluation/macroscale.py`, `evaluation/__init__.py`
  a notebooků `entire_evaluation.ipynb`, `evaluation.ipynb`.
- `fluxOfSystem.py` — `lol.py` v rootu čte pouze proměnnou `arg_list`, žádnou funkci.
- `velocityIn.txt`, `velocityOut.txt`, `parameters.json` — čteny natvrdo přes relativní cestu
  z `evaluation/__init__.py` a `evaluation/macroscale.py` (ne přes import, ale je to reálná vazba).

Žádný jiný submodul (`box.py`, `equilibrium.py`, `particles_body.py`, `potential.py`,
`starDictionary.py`, `stepMethod.py`, `simulation.py`) není odjinud v repu importován —
jsou spotřebovávány čistě uvnitř balíčku.
