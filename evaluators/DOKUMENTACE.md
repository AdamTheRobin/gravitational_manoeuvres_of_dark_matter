# Kompletní dokumentace k adresáři /evaluators

Tento dokument poskytuje podrobný popis klíčových skriptů a notebooků v adresáři `/evaluators`. Cílem těchto souborů je zpracování, analýza a vizualizace dat získaných ze simulací interakcí temné hmoty a hvězd.

## Obsah
1.  [numericalConsistency.py](#1-numericalconsistencypy)
2.  [dataLoader.py](#2-dataloaderpy)
3.  [evaluation_kepler.ipynb](#3-evaluation_kepleripynb)

---

## 1. `numericalConsistency.py`

Tento modul slouží jako základní nástroj pro načítání a primární zpracování dat ze simulací. Jeho hlavním úkolem je procházet adresářovou strukturu s výsledky, extrahovat data, vytvářet z nich histogramy a počítat odvozené veličiny jako manévrovací matice.

### Klíčové funkce

#### `list_immediate_folders(path: str) -> list`

*   **Popis:** Pomocná funkce, která vrací seznam přímých podadresářů v zadané cestě. Slouží k automatické detekci jednotlivých simulačních běhů (binů) nebo systémů.
*   **Argumenty:** `path` - cesta k prohledávanému adresáři.
*   **Vrací:** Seznam názvů adresářů.

#### `createHistogram(path: str, **kwargs) -> dict`

*   **Popis:** Hlavní funkce pro zpracování standardních výstupů simulace. Prochází podadresáře typu `bin{velocity}` (např. `bin10`, `bin20`), načítá předpočítané histogramy ze souborů `histogram.txt` a parametry simulace ze souborů `parameters.json`.
*   **Struktura dat:** Očekává, že pro každý typ hvězdy (např. "G") existuje adresář, který obsahuje podadresáře `binX` pro každou vstupní rychlost.
*   **Argumenty:**
    *   `path`: Cesta k adresáři daného typu hvězdy (např. `../simulation_results/kepler/G`).
    *   `**kwargs` (volitelné):
        *   `combined=True`: Spojí jednotlivé 1D histogramy do jedné 2D `numpy` matice.
        *   `manoeuvre_matrix=True`: Vypočítá a přidá do výsledků manévrovací matici.
        *   `show_plot=True`: Zobrazí heatmapu vytvořených histogramů.
*   **Výpočet manévrovací matice:** Pokud je `manoeuvre_matrix=True`, provede se výpočet:
    ```
    flow = ((2 * boxSize)**3) / totalTime / activeSize
    manoeuvre_matrix = histogram * flow
    ```
*   **Vrací:** Slovník obsahující `histograms`, `parameters` a volitelně `combined_histogram` a `manoeuvre_matrix`.

#### `createHistogramIntegrator(path: str, **kwargs) -> tuple`

*   **Popis:** Alternativní funkce pro zpracování dat z jiného typu simulace (integrátoru). Místo načítání hotových histogramů načítá seznamy výstupních rychlostí ze souborů `velocityOut.txt` a histogramy tvoří dynamicky pomocí `np.histogram`.
*   **Struktura dat:** Očekává adresáře pojmenované `integratorvelocity{velocity}`.
*   **Vrací:** Dvojici slovníků: (slovník histogramů, slovník parametrů).

#### `createAllSystemsHistogram(path: str, **kwargs) -> dict`

*   **Popis:** Orchestrující funkce, která prochází adresáře pro všechny typy systémů (hvězd, např. "O", "B", "A", "G"...) a na každý z nich aplikuje funkci `createHistogram`. Tímto způsobem agreguje data z celé sady simulací.
*   **Argumenty:**
    *   `path`: Cesta k hlavnímu adresáři se všemi systémy (např. `../simulation_results/kepler`).
    *   `**kwargs`: Argumenty, které se předají dál funkci `createHistogram`.
*   **Vrací:** Slovník, kde klíčem je název systému (např. "G") a hodnotou je kompletní datová struktura vrácená funkcí `createHistogram`.

### Blok `if __name__ == "__main__"`

*   **Popis:** Tato část slouží pro testování a přímé spuštění. Typicky se zde porovnávají výsledky ze dvou různých typů simulací (např. `createHistogram` vs. `createHistogramIntegrator`). Vypočítá se poměr jejich výsledků a zobrazí se jako heatmapa, což umožňuje vizuální kontrolu numerické konzistence mezi různými metodami.

---

## 2. `../galactic_scale/manoeuvre_data_loader/old/dataLoader.py`

Tento skript navazuje na `numericalConsistency.py`. Jeho úkolem je vzít surová data (histogramy a parametry) načtená pomocí `createAllSystemsHistogram` a transformovat je do finální podoby připravené pro analýzu a vizualizaci v noteboocích.

### Hlavní kroky zpracování

1.  **Načtení dat:** Na začátku skriptu se zavolá `createAllSystemsHistogram()` pro načtení všech dostupných dat ze simulací.

2.  **Zpracování histogramů:**
    *   Histogramy jsou převedeny na `pandas.DataFrame` pro snazší manipulaci.
    *   Poslední řádek každého histogramu, který reprezentuje "uniklé" částice (`escapers`), je oddělen a uložen zvlášť.

3.  **Extrakce a výpočet parametrů:**
    *   Z načtených parametrů jsou extrahovány klíčové hodnoty (`totalTime`, `boxSize`, `activeSize`).
    *   Je vypočítán **tok (flow)** pro každý systém a každý rychlostní bin podle rovnice:
        ```python
        flow = (8 * boxSize**3) / totalTime / activeSize
        ```

4.  **Vytvoření finální datové struktury `data`:**
    *   Hlavním výstupem skriptu je globální proměnná `data`. Jedná se o slovník, kde klíče jsou názvy systémů ("O", "B", "A"...).
    * Pro každý systém obsahuje vnořený slovník s klíčovými datovými poli připravenými pro vizualizaci pomocí funkcí z `../galactic_scale/manoeuvre_data_loader/dataViewer.py` (`prepare_heatmap`, `prepare_scatter`).
    *   **Klíčové položky ve struktuře `data`:**
        *   `manoeuvre_vdf`: Matice VDF (Velocity Distribution Function) vypočítaná jako `histogram / delta`. `delta` je šířka rychlostního binu.
        *   `manoeuvre_vdf_LOG`: Logaritmická verze VDF.
        *   `escapers`: 1D pole s počty uniklých částic.
        *   `tofs`: Doby letu (`totalTime`) pro jednotlivé biny.
        *   `flow`: Vypočítaný tok (viz výše).

5.  **Generování testovacích dat:**
    *   Skript obsahuje funkci `col_constant_with_midzero` pro generování syntetických matic.
    *   Tyto matice jsou přidány do struktury `data` pod klíči `TEST_RECT` a `TEST_SQ` a slouží k testování a ladění vizualizačních a analytických postupů.

### Spuštění

Pokud je skript spuštěn přímo, zavolá funkci `show_data(data)` z modulu `dataViewer`, která zobrazí interaktivní prohlížeč všech připravených dat.

---

## 3. `evaluation_kepler.ipynb`

Tento Jupyter notebook představuje vrchol celé analýzy. Integruje data připravená v `../galactic_scale/manoeuvre_data_loader/old/dataLoader.py` s analytickými modely (např. hustota hvězd v Galaxii) a provádí finální výpočty, jejichž cílem je odhadnout celkový vliv interakcí temné hmoty na rychlostní distribuci hvězd.

Notebook je rozdělen do několika buněk (`#%%`), které na sebe logicky navazují.

### Buňka 1: Maxwell-Boltzmannova distribuce

*   **Popis:** Tato buňka se zabývá teoretickou Maxwell-Boltzmannovou distribucí rychlostí. Pomocí `sympy` je symbolicky zintegrována hustota pravděpodobnosti, aby se získala kumulativní distribuční funkce (CDF).
*   Následně je tato CDF použita k výpočtu teoretického rozdělení hvězd do stejných rychlostních binů, jaké se používají v simulacích. Výsledkem je diskretizovaná M-B distribuce `dist`, která slouží jako výchozí (neporušené) rozdělení.

### Buňka 2: Výpočet manévrovacích matic

* **Popis:** Zde se načítá globální proměnná `data` z `../galactic_scale/manoeuvre_data_loader/old/dataLoader.py`.
*   Pro každý typ hvězdy se počítá **manévrovací matice** (`manoeuvre_matrix`). Je důležité si všimnout, že se zde nejedná o stejnou veličinu jako v `numericalConsistency.py`. Zde se počítá jako:
    ```python
    flow = data[key]["manoeuvre_vdf"]["data"] * np.array(data[key]["flow"]["data"]["y"])
    ```
    Tento `flow` je tedy kombinací VDF a toku z parametrů. Dále se počítá `manoeuvre_matrix_joined` jako `dist * flow`, což reprezentuje aplikaci manévrovací matice na počáteční M-B distribuci.

### Buňka 3-6: Analytický model Galaxie (Sormani et al. 2022)

*   **Popis:** Tyto buňky implementují komplexní analytický model pro hustotu hvězd v Mléčné dráze podle práce Sormani et al. (2022). Dále implementují standardní NFW profil pro hustotu temné hmoty.
*   **Cíl:** Cílem je vypočítat **interakční koeficient (`interaction`)**. Tento koeficient reprezentuje integrál přes objem Galaxie, který váží součin hustoty hvězd a hustoty temné hmoty. Fyzikálně odpovídá celkové "míře překryvu" obou složek.
    ```python
    interaction_integrand = 4*pi*r**2 * NFW_density(r) * rho_sormani_normed_number(r)
    interaction, _ = quad(interaction_integrand, ...)
    ```

### Buňka 7: Syntéza hvězdné populace

*   **Popis:** V této buňce se na základě dat z astronomických katalogů a publikací odhaduje celkový počet hvězd (`N_counts`) a pozůstatků (`remnants`) každého typu v Galaxii.
*   V kombinaci s daty z `Nunit.pickle` (které pravděpodobně obsahuje normalizační faktory ze simulací) se vypočítá `meanNumber` – efektivní počet hvězd daného typu, který přispívá k interakcím.

### Buňka 8: Finální výpočet "Enhancement"

*   **Popis:** Toto je klíčová buňka, kde se všechny předchozí výsledky spojí.
*   V cyklu přes všechny typy hvězd se počítá `work_matrix`:
    ```python
    work_matrix = interaction * data[key]["manoeuvre_matrix_joined"]["data"] * meanNumber[key] / Mtot * ...
    ```
    Tato matice reprezentuje absolutní počet hvězd, které za dobu existence Galaxie změní svou rychlost z jedné hodnoty na druhou v důsledku interakcí s temnou hmotou.
*   Sumací řádků a sloupců `work_matrix` se získá distribuce hvězd, které do daného rychlostního binu "přitekly" (`out_dist`) a které z něj "odtekly" (`in_dist`).
*   Rozdíl `enhancement_system = out_dist - in_dist` představuje čistou změnu (změnu hustoty) v rychlostní distribuci pro daný typ hvězdy.
*   Sečtením příspěvků od všech typů hvězd se získá celkový **`enhancement`** – finální predikce změny rychlostní distribuce hvězd v Galaxii.

### Buňka 9: Třída `Histogram` a analytické jádro

*   **Popis:** Tato buňka definuje třídu `Histogram`, která slouží k pokročilé analytické práci s výslednými distribucemi. Implementuje metody pro výpočet konvolučního jádra (`kernel`) a odvozené veličiny `eta`, která pravděpodobně souvisí s relaxačními časovými škálami nebo jinými dynamickými vlastnostmi systému.
*   Umožňuje porovnat původní a "vylepšenou" distribuci na analytické úrovni.
