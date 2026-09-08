import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from matplotlib.colors import LogNorm


## -------------------------------------------------------------------
##  Finální funkce (verze 5 - s ignorováním extrémů)
## -------------------------------------------------------------------

def segment_heatmap_dbscan_manual(heatmap_data: np.ndarray,
                                  eps: float = 0.1,
                                  min_samples: int = 10,
                                  value_weight: float = 5.0,
                                  ignore_above_value: float = None,
                                  nan_strategy: str = 'median') -> np.ndarray:
    """
    Segmentuje 2D heatmapu pomocí prostorového DBSCAN s ruční normalizací.
    Tato verze umí "ignorovat" extrémně vysoké hodnoty (jako diagonály)
    a soustředit se na shluky v pozadí.

    Argumenty:
    ----------
    (eps, min_samples, value_weight jsou stejné jako dříve)

    ignore_above_value : float, volitelné
        **KLÍČOVÝ PARAMETR PRO VÁS:**
        Všechny hodnoty ve vstupní heatmapě, které jsou *nad* touto
        hranicí, budou ignorovány (interně převedeny na NaN).
        Nastavte toto na hodnotu, která je "začátek" vaší
        nežádoucí diagonály (např. 1e5). (výchozí: None)

    nan_strategy : str, volitelné
        Co dělat s NaN (včetně těch vytvořených pomocí 'ignore_above_value').
        **Musí být 'median'**, aby se díry vyplnily mediánem pozadí.
        (výchozí: 'median')

    Vrací:
    -------
    np.ndarray
        2D pole se stejnou velikostí jako 'heatmap_data' s ID shluků.
    """

    print("Spouštím segmentaci...")
    try:
        height, width = heatmap_data.shape
    except (AttributeError, ValueError) as e:
        raise ValueError(f"Vstup 'heatmap_data' musí být 2D NumPy pole. Chyba: {e}")

    # --- 0.A Sanitize: Ignorování extrémů ---
    # Toto je nový, klíčový krok:
    # Vytvoříme kopii dat, abychom nepřepsali originál
    working_data = np.array(heatmap_data, dtype=float)

    if ignore_above_value is not None:
        print(f"Ignoruji všechny hodnoty > {ignore_above_value:.2e}")
        working_data[working_data > ignore_above_value] = np.nan

        if np.isnan(working_data).all():
            print("Varování: 'ignore_above_value' je příliš nízké, "
                  "všechna data byla ignorována. Vracím prázdnou mapu.")
            return np.zeros_like(working_data, dtype=int)

    # --- 0.B Sanitize: Ošetření NaN ---
    print(f"Zpracovávám NaN (strategie: {nan_strategy})...")
    if np.isnan(working_data).any():
        if nan_strategy == 'median':
            # Medián se spočítá POUZE z dat, která ZBYLA
            # (tj. z pozadí)
            median_val = np.nanmedian(working_data)
            if np.isnan(median_val): median_val = 0.0
            print(f"Medián pozadí je: {median_val:.2f}")
            clean_data = np.nan_to_num(working_data, nan=median_val)
        else:  # 'zero'
            clean_data = np.nan_to_num(working_data, nan=0.0)
    else:
        clean_data = working_data

    # --- 1. Příprava dat ---
    # Ošetření záporných pro logaritmus
    clean_data = np.maximum(clean_data, 0)

    indices = np.indices((height, width))
    y_coords = indices[0].ravel()
    x_coords = indices[1].ravel()

    # Použijeme log1p pro transformaci hodnot pozadí
    values = np.log1p(clean_data.ravel())

    # --- 2. Ruční Normalizace (Min-Max Scaling) ---
    print("Provádím ruční normalizaci (všechny osy na [0, 1])...")

    max_val = values.max()
    if max_val <= 0: max_val = 1.0  # Ochrana proti dělení nulou

    data_for_clustering = np.vstack([
        y_coords / (height - 1 if height > 1 else 1),  # y osa na [0, 1]
        x_coords / (width - 1 if width > 1 else 1),  # x osa na [0, 1]
        values / max_val  # log-hodnota osa na [0, 1]
    ]).T

    # --- 3. Aplikace váhy ---
    data_for_clustering[:, 2] *= value_weight

    # --- 4. Spuštění DBSCAN ---
    print(f"Spouštím DBSCAN s eps={eps}, min_samples={min_samples}...")
    db = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
    clusters = db.fit_predict(data_for_clustering)

    # --- 5. Vrácení výsledku ---
    label_map = clusters.reshape((height, width))

    n_clusters = len(set(clusters)) - (1 if -1 in clusters else 0)
    print(f"Metoda DBSCAN: Nalezeno {n_clusters} shluků v pozadí.")

    return label_map


## -------------------------------------------------------------------
##  Příklad použití (simulace diagonály A OSTROVŮ V POZADÍ)
## -------------------------------------------------------------------
if __name__ == "__main__":
    # --- 1. Vytvoření ukázkových dat (jako vaše) ---
    N = 130
    my_heatmap = np.zeros((N, N))

    # Přidání malého šumu do pozadí (hodnoty 0-100)
    my_heatmap += np.random.rand(N, N) * 100

    # Přidání "ostrovů v pozadí", které nás zajímají
    my_heatmap[20:40, 80:100] = 500 + np.random.rand(20, 20) * 100  # Ostrov 1
    my_heatmap[90:110, 30:50] = 800 + np.random.rand(20, 20) * 100  # Ostrov 2

    # Přidání oslepující diagonály (kterou chceme ignorovat)
    x = np.arange(N)
    y = np.arange(N)
    xx, yy = np.meshgrid(x, y)
    diag_values = np.exp(-0.1 * (xx - yy) ** 2) * 2e12
    my_heatmap += diag_values

    # --- 2. Zavolání funkce (DBSCAN) ---

    # LADĚNÍ PRO ANALÝZU POZADÍ:

    # 1. Nastavte práh pro ignorování. Musí být vyšší než ostrovy
    #    (800), ale nižší než diagonála (1e12). Zkusíme 1e5.
    IGNORE_THRESHOLD = 10000.0  # (10^4)

    # 2. Musíme přeladit 'eps' a 'value_weight'
    #    Hledáme teď jemné rozdíly (např. 100 vs 500 vs 800)

    label_map = segment_heatmap_dbscan_manual(
        my_heatmap,
        ignore_above_value=IGNORE_THRESHOLD,
        nan_strategy='median',  # Kritické!

        eps=0.1,  # Menší 'eps' najde těsnější shluky
        min_samples=20,
        value_weight=5.0  # Vyšší váha, aby algoritmus vnímal rozdíl 100 vs 500
    )

    # --- 3. Vizualizace výsledků ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 8))

    # Původní heatmapa (stále s log normou, abychom viděli vše)
    plot_data = np.maximum(my_heatmap, 1)  # Pro LogNorm
    im1 = ax1.imshow(plot_data, cmap='viridis', norm=LogNorm(vmin=1, vmax=np.max(plot_data)))
    ax1.set_title(f'Původní Heatmapa (Log škála)')
    fig.colorbar(im1, ax=ax1, orientation='vertical', label='Hodnota (Log)', shrink=0.7)

    # Výsledek shlukování (ukáže jen shluky v pozadí)
    im2 = ax2.imshow(label_map, cmap='Set3')
    ax2.set_title(f'Nalezené oblasti v POZADÍ')
    cbar = fig.colorbar(im2, ax=ax2, orientation='vertical', label='ID Shluku', shrink=0.7)

    plt.tight_layout()
    plt.show()