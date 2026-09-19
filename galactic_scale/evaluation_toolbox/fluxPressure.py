import numpy as np


def flux_pressure(V, U=200):
    """
    Vypočítá celkový normalizovaný tok (součet abs. hodnot)
    vektorizovaným způsobem. Verze 3: Robustní pro skaláry i pole.

    U a V mohou být skaláry nebo NumPy pole.
    """

    # Převedeme na pole pro konzistentní operace
    U = np.asarray(U)
    V = np.asarray(V)

    # Vytvoříme 'bezpečnou' verzi V, abychom se vyhnuli dělení nulou.
    # Nahradíme 0 hodnotou 1.0 (výsledek bude stejně zahozen)
    V_safe = np.where(V == 0, 1.0, V)

    # --- 1. Výpočet obou scénářů pro všechny prvky ---

    # a) Subsonický tok: V + (V^2 + U^2) / (2V)
    subsonic_flux = V_safe + (V_safe ** 2 + U ** 2) / (2 * V_safe)

    # b) Supersonický tok: V + |U|
    supersonic_flux = V + np.abs(U)

    # --- 2. Výběr správného scénáře pomocí np.where ---

    # Podmínka: abs(U) < V
    flux = np.where(
        np.abs(U) < V,  # Kde je subsonický
        subsonic_flux,  # Použij tento výsledek
        supersonic_flux  # Jinak použij tento
    )

    # --- 3. Finální úklid ---

    # Všechny případy, kde V bylo neplatné (menší než 0), nastavíme na 0.
    # np.where také správně zvládne skalární vstupy.
    final_flux = np.where(V < 0, 0.0, flux)

    return final_flux

if __name__ == "__main__":

    # --- Test pro V = 0 (který selhal) ---

    U_moving = 100.0
    U_static = 0.0
    V_zero = 0.0

    # --- Test pro pole (který fungoval i dříve) ---
    U_val = 200.0
    V_array = np.linspace(0, 544, 544)

    print(f"\nPOLE: U = {U_val}")
    print(f"POLE: V pole = {V_array}")
    # Očekáváme: [100.  208.33  466.67  800.  0. ]

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    U_array = [0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500]
    colors = plt.cm.viridis(np.linspace(0, 1, len(U_array)))
    for i, u, c in zip(range(len(U_array)),U_array, colors):
        ax.plot(V_array, flux_pressure(u, V_array), color=c, label=f"U={u} km/s")
        ax.scatter(u, flux_pressure(u, u), color=c, s=50)

    ax.set_title("Tok jako funkce V pro U=200")
    ax.set_xlabel("V (km/s)")
    ax.set_ylabel("Tok")
    plt.show()
