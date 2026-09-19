# Dokumentace k adresáři /evaluators

Tento adresář obsahuje skripty a Jupyter notebooky pro vyhodnocování výsledků simulací.

## Popis souborů

* `../galactic_scale/manoeuvre_data_loader/old/dataLoader.py`: Načítá data ze simulací, zpracovává je a připravuje pro vizualizaci.
* `../galactic_scale/manoeuvre_data_loader/dataViewer.py`: Obsahuje funkce pro vizualizaci dat.
*   `evaluation_kepler.py`: Provádí specifické vyhodnocení pro Keplerův problém.
*   `numericalConsistency.py`: Obsahuje funkce pro kontrolu numerické konzistence a výpočet manévrovacích matic.
*   `*.ipynb`: Jupyter notebooky pro interaktivní analýzu a vizualizaci.

## Rovnice pro kontrolu

Během vyhodnocování se používají následující veličiny a rovnice:

### 1. Manévrovací VDF (Velocity Distribution Function)

Manévrovací VDF se vypočítává z hrubého histogramu rychlostí:

```
manoeuvre_vdf = histogram / delta
```

Kde:
*   `histogram`: Histogram rychlostí získaný ze simulace.
*   `delta`: Šířka binu v histogramu (konstantní hodnota).

Tento výpočet se provádí v `../galactic_scale/manoeuvre_data_loader/old/dataLoader.py`. `manoeuvre_vdf` tedy představuje hustotu pravděpodobnosti přechodu mezi rychlostmi.

### 2. Tok (Flow)

Tok je hodnota charakterizující "průtok" částic simulací a počítá se z parametrů simulace:

```
flow = (8 * boxSize^3) / (totalTime * activeSize)
```

Kde:
*   `boxSize`: Velikost simulačního boxu.
*   `totalTime`: Celkový čas simulace.
*   `activeSize`: Aktivní velikost simulace.

Tento výpočet se provádí v `../galactic_scale/manoeuvre_data_loader/old/dataLoader.py` a `numericalConsistency.py`.

### 3. Manévrovací matice

Manévrovací matice kombinuje histogram s tokem:

```
manoeuvre_matrix = histogram * flow
```
Tento výpočet se provádí ve funkci `createHistogram` v souboru `numericalConsistency.py` (pokud je zapnut příznak `manoeuvre_matrix`).

### Poznámka ke skriptu `evaluation_kepler.py`

Ve skriptu `evaluation_kepler.py` je lokální proměnná `flow` počítána jako druhá mocnina `manoeuvre_vdf`:

```python
# evaluation_kepler.py
flow = data[key]["manoeuvre_vdf"]["data"] * data[key]["manoeuvre_vdf"]["data"]
```

Tato hodnota se následně použije pro vytvoření heatmapy. Je důležité si uvědomit, že se jedná o specifickou operaci v tomto skriptu a **nejde** o obecnou definici toku (`flow`), která je popsána v bodě 2. Jde o transformaci VDF pro účely vizualizace v tomto konkrétním vyhodnocení.
