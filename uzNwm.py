import numpy as np
import matplotlib.pyplot as plt
import dask.array as da
from dask.distributed import Client, LocalCluster
import pandas as pd
import time


# --- NOVÁ FUNKCE: GENERÁTOR VZORKŮ (Importance Sampling) ---
def create_importance_samples(N, a, sigma, chunk_size):
    """
    GENERÁTOR VZORKŮ (Importance Sampling)
    Vzorkuje x,y,z z Gaussova rozdělení N(0, sigma^2).
    Vrací také "lazy" pole pro Gaussovskou hustotu pravděpodobnosti g(x).

    POZNÁMKA: 'a' (aktuální hodnota ze smyčky) je zde potřeba.
    """
    # print(f"  Definuji Dask pole pro {N:,.0f} vzorků (IS, sigma={sigma:,.0e})...")

    # Vzorkujeme z Gausse, ne z uniformní distribuce
    x_samples = da.random.normal(0, sigma, N, chunks=(chunk_size,))
    y_samples = da.random.normal(0, sigma, N, chunks=(chunk_size,))
    z_samples = da.random.normal(0, sigma, N, chunks=(chunk_size,))

    # Tyto zůstávají uniformní
    phi_samples = da.random.uniform(0, 2 * np.pi, N, chunks=(chunk_size,))
    cos_theta_samples = da.random.uniform(-1, 1, N, chunks=(chunk_size,))

    # Spočítejme hustotu pravděpodobnosti g(x) pro každý vzorek
    r_sq = x_samples ** 2 + y_samples ** 2 + z_samples ** 2
    g_pdf_const = 1.0 / ((2.0 * np.pi * sigma ** 2) ** 1.5)
    g_pdf_lazy = g_pdf_const * da.exp(-r_sq / (2.0 * sigma ** 2))

    return {
        "N": N,
        "a": a,  # Předáváme aktuální 'a' ze smyčky
        "x": x_samples,
        "y": y_samples,
        "z": z_samples,
        "phi": phi_samples,
        "cos_theta": cos_theta_samples,
        "g_pdf": g_pdf_lazy  # Hustota nové distribuce
    }


def moje_funkce_e(samples, v, U, mu, face_type):
    """
    VYHODNOCOVAČ (VAŠE FUNKCE) - Nyní s Dask
    Počítá excentricitu 'e' pro zadaný typ stěny ('X', 'Y', nebo 'Z').
    Tato funkce je téměř identická, jen používá Dask operace (da.sqrt, da.cos...).
    """
    a = samples["a"]
    x = samples["x"]
    y = samples["y"]
    z = samples["z"]
    phi = samples["phi"]
    cos_theta = samples["cos_theta"]

    theta = da.arccos(cos_theta)
    sin_theta = da.sqrt(1.0 - cos_theta ** 2)
    cos_phi = da.cos(phi)
    sin_phi = da.sin(phi)

    v_inf_mag_sq = v ** 2 + U ** 2 - 2 * v * U * cos_theta

    if face_type == 'X':
        r_vec_mag_sq = a ** 2 + y ** 2 + z ** 2
        r_dot_v_inf = (a * (v * cos_theta - U) +
                       y * (v * sin_theta * cos_phi) +
                       z * (v * sin_theta * sin_phi))
    elif face_type == 'Y':
        r_vec_mag_sq = x ** 2 + a ** 2 + z ** 2
        r_dot_v_inf = (x * (v * cos_theta - U) +
                       a * (v * sin_theta * cos_phi) +
                       z * (v * sin_theta * sin_phi))
    elif face_type == 'Z':
        r_vec_mag_sq = x ** 2 + y ** 2 + a ** 2
        r_dot_v_inf = (x * (v * cos_theta - U) +
                       y * (v * sin_theta * cos_phi) +
                       a * (v * sin_theta * sin_phi))
    else:
        raise ValueError("Neznámý typ stěny.")

    r_vec_mag = da.sqrt(r_vec_mag_sq)
    v_r_sq = v_inf_mag_sq + (2.0 * mu / r_vec_mag)
    r_dot_v_inf_sq = r_dot_v_inf ** 2
    h_inf_sq = r_vec_mag_sq * v_inf_mag_sq - r_dot_v_inf_sq
    h_inf_sq = da.maximum(0.0, h_inf_sq)
    e_sq = 1.0 + (v_r_sq * h_inf_sq) / (mu ** 2)

    return da.sqrt(e_sq)


def calculate_weights(samples, v, U, face_type):
    """
    Počítá váhy (kolmý tok) pro danou stěnu - Nyní s Dask
    """
    cos_theta = samples["cos_theta"]
    phi = samples["phi"]

    if face_type == 'X':
        return da.fabs(v * cos_theta - U)
    elif face_type == 'Y':
        sin_theta = da.sqrt(1.0 - cos_theta ** 2)
        cos_phi = da.cos(phi)
        return da.fabs(v * sin_theta * cos_phi)
    elif face_type == 'Z':
        sin_theta = da.sqrt(1.0 - cos_theta ** 2)
        sin_phi = da.sin(phi)
        return da.fabs(v * sin_theta * sin_phi)
    else:
        raise ValueError("Neznámý typ stěny.")


def plot_filtered_distribution(e_filtered, w_filtered, total_avg_e, v, u, PARAM_A):
    """
    Vykreslí finální histogram POUZE pro filtrované vzorky (1 <= e <= 5)
    z posledního běhu cyklu.
    """
    print(f"\n--- Vykresluji finální 'SUMA' distribuci (pouze filtrované vzorky) ---")
    print(f"--- (Detailní histogram pro poslední běh: A = {PARAM_A:,.2e}) ---")

    if e_filtered.size == 0:
        print("POZOR: Nebyly nalezeny žádné vzorky v rozsahu 1 <= e <= 5.")
        return

    bins = np.linspace(1, 5, 101)  # 100 binů mezi 1 a 5
    h, edges = np.histogram(e_filtered, bins=bins, weights=w_filtered)

    fig, ax = plt.subplots(figsize=(10, 6))
    width = edges[1:] - edges[:-1]
    ax.bar(edges[:-1], h, width=width, align='edge', label='Vážený počet vzorků')

    ax.axvline(total_avg_e, color='red', linestyle='dashed', linewidth=2,
               label=f'Průměr filtrovaných <e> ({total_avg_e:.4f})')

    # *** OPRAVA: Použito 'rf' (raw f-string) k opravení SyntaxWarning ***
    ax.set_title(rf'Distribuce pro $1 \leq e \leq 5$ (v={v}, U={u})\n'
                 rf'(A = {PARAM_A:,.2e}, Nalezeno {e_filtered.size:,.0f} vzorků)',
                 fontsize=16)
    ax.set_xlabel('Excentricita $e$', fontsize=12)
    ax.set_ylabel('Vážený počet', fontsize=12)
    ax.set_xlim(1, 5)
    ax.legend()
    ax.grid(True, linestyle=':', alpha=0.6)


# --- Hlavní spuštění s Dask a cyklem (Importance Sampling) ---

if __name__ == "__main__":

    # --- Statické parametry ---

    # Celkový počet vzorků na JEDNU iteraci cyklu
    # Díky IS stačí méně vzorků, ale klidně nechte 100M
    N_TOTAL_SAMPLES = 1_000_000_000  # 100 milionů na bod

    # Velikost jedné části (chunk). 10M-50M je obvykle dobrý start.
    CHUNK_SIZE = 20_000_000

    # *** NOVÝ PARAMETR: Směrodatná odchylka pro IS ***
    PARAM_SIGMA = 1.0e6  # 100 milionů km

    R_sun_km = 695700.0
    PARAM_MU = 1.3271244e11
    PARAM_V = 200.0
    PARAM_U = 200.0

    # --- HODNOTY A, KTERÉ CHCETE TESTOVAT ---
    A_values_log = np.logspace(5, 15, 10)
    A_values_km = A_values_log * R_sun_km

    print("Budou testovány následující hodnoty A (v km) s Importance Sampling:")
    for A in A_values_km:
        print(f"  {A:,.2e}")
    print(f"\nN_per_iterace = {N_TOTAL_SAMPLES:,.0f}, Sigma_IS = {PARAM_SIGMA:,.1e} km")
    print("--------------------------------------------------")

    # Seznam pro ukládání výsledků
    results_list = []

    # Data pro poslední graf (detailní histogram)
    last_run_data = {}

    # Krok 1: Nastavení Dask Clusteru (JEN JEDNOU)
    cluster = LocalCluster(n_workers=None, threads_per_worker=None, memory_limit='10GiB')
    client = Client(cluster)
    print(f"Dask Dashboard je dostupný na: {client.dashboard_link}")
    print("--------------------------------------------------")

    total_start_time = time.time()

    try:
        # Krok 2: Spuštění cyklu přes hodnoty A
        for i, PARAM_A in enumerate(A_values_km):

            iter_start_time = time.time()
            print(f"\n🚀 ZAČÍNÁM SIMULACI {i + 1}/{len(A_values_km)} PRO A = {PARAM_A:,.2e} km 🚀")

            # Krok 2a: Definování "lazy" Dask polí (NOVÝ SAMPLER)
            vzorky = create_importance_samples(N_TOTAL_SAMPLES, PARAM_A, PARAM_SIGMA, CHUNK_SIZE)

            # Krok 2b: Definování "lazy" výpočtů
            print("  Definuji výpočetní graf a IS váhy...")

            # --- VÝPOČET IS VAHY (w_IS = p/g) ---
            g_pdf_lazy = vzorky["g_pdf"]
            # p(x) je konstanta: 1 / objem boxu (aktuálního 'A')
            p_pdf_const = 1.0 / (8.0 * (PARAM_A ** 3))
            w_IS_lazy = p_pdf_const / g_pdf_lazy

            # --- VÝPOČET FYZIKÁLNÍ VÁHY (w_flux) ---
            e_X_lazy = moje_funkce_e(vzorky, PARAM_V, PARAM_U, PARAM_MU, 'X')
            w_flux_X_lazy = calculate_weights(vzorky, PARAM_V, PARAM_U, 'X')

            e_Y_lazy = moje_funkce_e(vzorky, PARAM_V, PARAM_U, PARAM_MU, 'Y')
            w_flux_Y_lazy = calculate_weights(vzorky, PARAM_V, PARAM_U, 'Y')

            e_Z_lazy = moje_funkce_e(vzorky, PARAM_V, PARAM_U, PARAM_MU, 'Z')
            w_flux_Z_lazy = calculate_weights(vzorky, PARAM_V, PARAM_U, 'Z')

            # --- VÝPOČET CELKOVÉ VÁHY (w_total = w_flux * w_IS) ---
            w_total_X_lazy = w_flux_X_lazy * w_IS_lazy
            w_total_Y_lazy = w_flux_Y_lazy * w_IS_lazy
            w_total_Z_lazy = w_flux_Z_lazy * w_IS_lazy

            # Krok 2c: Definování FILTRACE (používá celkovou váhu)
            condition_X = (e_X_lazy >= 1) & (e_X_lazy <= 5)
            condition_Y = (e_Y_lazy >= 1) & (e_Y_lazy <= 5)
            condition_Z = (e_Z_lazy >= 1) & (e_Z_lazy <= 5)

            w_X_filtered = w_total_X_lazy[condition_X]
            w_Y_filtered = w_total_Y_lazy[condition_Y]
            w_Z_filtered = w_total_Z_lazy[condition_Z]

            # Krok 2d: Definování finálních agregací (používá celkovou váhu)
            total_weight_sum = w_total_X_lazy.sum() + w_total_Y_lazy.sum() + w_total_Z_lazy.sum()
            filtered_weight_sum = w_X_filtered.sum() + w_Y_filtered.sum() + w_Z_filtered.sum()

            # --- Definice pro detailní graf (spočítáme jen u poslední iterace) ---
            is_last_iteration = (i == len(A_values_km) - 1)

            if is_last_iteration:
                print("  (Poslední iterace, definuji i sběr dat pro histogram.)")
                e_X_filtered = e_X_lazy[condition_X]
                e_Y_filtered = e_Y_lazy[condition_Y]
                e_Z_filtered = e_Z_lazy[condition_Z]

                e_total_filtered = da.concatenate([e_X_filtered, e_Y_filtered, e_Z_filtered])
                w_total_filtered = da.concatenate([w_X_filtered, w_Y_filtered, w_Z_filtered])

                # *** OPRAVA: Přidáno axis=0 a nan_to_num pro robustnost ***
                avg_e_filtered = da.average(e_total_filtered, axis=0, weights=w_total_filtered)
                avg_e_filtered = da.nan_to_num(avg_e_filtered, 0.0)

                tasks_to_run = [total_weight_sum, filtered_weight_sum,
                                e_total_filtered, w_total_filtered, avg_e_filtered]
            else:
                # Pro všechny ostatní iterace počítáme jen to nutné
                tasks_to_run = [total_weight_sum, filtered_weight_sum]

            # Krok 2e: Spuštění VÝPOČTU
            print(f"  Spouštím da.compute() pro A={PARAM_A:,.2e}... (může to trvat)")

            results = da.compute(*tasks_to_run)

            iter_end_time = time.time()
            print(f"  Výpočet dokončen za {iter_end_time - iter_start_time:.2f} s.")

            # Krok 2f: Zpracování výsledků
            total_W = results[0]
            filtered_W = results[1]

            if total_W > 0:
                percentage = (filtered_W / total_W) * 100.0
            else:
                percentage = 0.0

            print(f"  -----------------------------------------------")
            print(f"  VÝSLEDEK PRO A = {PARAM_A:,.2e} km:")
            print(f"  PODÍL TOKU v rozsahu 1-5: {percentage:.5E} %")
            print(f"  (Tok 1-5: {filtered_W * PARAM_A ** 2 * 4:.5E} / Celk. tok: {total_W:,.2f})")
            print(f"  -----------------------------------------------")

            # Uložení výsledku
            results_list.append({
                "A (km)": PARAM_A,
                "A (log10 R_sun)": np.log10(PARAM_A / R_sun_km),
                "Procento (%)": percentage,
                "Tok (1-5)": filtered_W * (PARAM_A ** 2) * 4,
                "Tok (Celkem)": total_W,
                "Cas (s)": iter_end_time - iter_start_time
            })

            # Uložení dat pro finální histogram
            if is_last_iteration:
                last_run_data = {
                    "e_NP": results[2],
                    "w_NP": results[3],
                    "avg_e_NP": results[4],
                    "PARAM_A": PARAM_A
                }

    except Exception as e:
        print(f"\nCHYBA BĚHEM ZPRACOVÁNÍ: {e}")
    finally:
        # Krok 3: Ukončení Dask clusteru (AŽ PO VŠECH CYKLECH)
        print("\n==================================================")
        print("✅ Všechny simulace dokončeny.")
        total_end_time = time.time()
        print(f"Celkový čas simulací: {(total_end_time - total_start_time) / 60.0:.2f} minut.")
        print("Ukončuji Dask klienta a cluster...")
        client.close()
        cluster.close()

    # Krok 4: Zobrazení souhrnných výsledků

    print("\n--- SOUHRNNÉ VÝSLEDKY ---")
    if not results_list:
        print("Nebyly zaznamenány žádné výsledky.")
    else:
        results_df = pd.DataFrame(results_list)
        # Nastavení formátování pro přehlednost
        pd.set_option('display.float_format', '{:,.6e}'.format)
        pd.set_option('display.max_rows', None)
        pd.set_option('display.width', 1000)
        print(results_df)

        # Uložení do CSV pro další analýzu
        csv_filename = f"simulace_v{PARAM_V}_U{PARAM_U}_results_IS_loop.csv"
        results_df.to_csv(csv_filename, index=False)
        print(f"\nVýsledky uloženy do souboru: {csv_filename}")

        # Krok 5: Vykreslení souhrnného grafu
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(results_df["A (km)"], results_df["Tok (1-5)"], 'o-')
        # ax.set_xscale('log')  # Logaritmická osa X je pro 'A' vhodná
        ax.set_yscale('log')  # Logaritmická osa Y pro procenta
        ax.set_xscale('log')

        # *** OPRAVA: 'r' pro raw string ***
        ax.set_title(rf'Závislost podílu toku (1 <= e <= 5) na velikosti boxu A (IS)\n'
                     rf'(v={PARAM_V}, U={PARAM_U}, N={N_TOTAL_SAMPLES:,.0f} na bod)', fontsize=16)
        ax.set_xlabel(r'Parametr A (km) [log scale]', fontsize=12)
        ax.set_ylabel(r'Podíl toku v rozsahu 1-5 (%) [log scale]', fontsize=12)
        ax.grid(True, which="both", linestyle=':', alpha=0.6)

    # Krok 6: Vykreslení detailního histogramu z POSLEDNÍHO běhu
    if last_run_data:
        plot_filtered_distribution(
            last_run_data["e_NP"],
            last_run_data["w_NP"],
            last_run_data["avg_e_NP"],
            PARAM_V,
            PARAM_U,
            last_run_data["PARAM_A"]
        )

    # Zobrazí VŠECHNY grafy najednou
    print("\nZobrazuji grafy...")
    plt.show()