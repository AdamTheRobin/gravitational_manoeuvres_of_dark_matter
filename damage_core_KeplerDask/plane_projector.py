import numpy as np
from typing import Tuple


def urci_bazi_roviny(bod_A: np.ndarray, vektor_v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vypočítá ortonormální bázi (e_u, e_w) pro rovinu definovanou počátkem (0,0,0),
    bodem A a směrovým vektorem v. Osa u je zarovnána s vektorem v.

    Args:
        bod_A: Vektor (x_A, y_A, z_A) definující směr a. Musí mít tvar (3,).
        vektor_v: Vektor (v_x, v_y, v_z) definující směr u. Musí mít tvar (3,).

    Returns:
        Trojice (e_u, e_w, normala_n), kde e_u a e_w jsou ortonormální bázové
        vektory v rovině, a normala_n je normálový vektor roviny.
    """

    # 1. Směr e_u: Normalizace vektoru v
    norm_v = np.linalg.norm(vektor_v)
    if norm_v == 0:
        raise ValueError("Vektor v nemůže být nulový vektor.")
    e_u = vektor_v / norm_v

    # 2. Směr e_w: Kolmice k e_u pomocí Gram-Schmidtovy ortogonalizace
    vektor_a = bod_A

    # Projekce a na e_u (používá se skalární součin a násobení vektoru skalárem)
    proj_a_on_eu = np.dot(vektor_a, e_u) * e_u

    # Vektor w_prime je složka a kolmá na e_u (část a, která leží mimo e_u)
    w_prime = vektor_a - proj_a_on_eu

    # Kontrola lineární nezávislosti
    if np.linalg.norm(w_prime) < 1e-9:
        raise ValueError("Vektory A a v jsou kolineární, nedefinují unikátní rovinu.")

    # Normalizace w'
    e_w = w_prime / np.linalg.norm(w_prime)

    # 3. Normálový vektor n (pro úplnost)
    normala_n = np.cross(e_u, e_w)

    return e_u, e_w, normala_n


def transformuj_trajektorii(e_u: np.ndarray, e_w: np.ndarray, trajektorie_3D: np.ndarray) -> np.ndarray:
    """
    Transformuje sadu 3D bodů trajektorie do 2D souřadnic (u, w)
    pomocí ortonormální báze roviny. Předpokládáme počátek (0,0,0).

    Args:
        e_u: Jednotkový bázový vektor pro osu u.
        e_w: Jednotkový bázový vektor pro osu w.
        trajektorie_3D: 3D body, pole tvaru (N, 3).

    Returns:
        2D body (u, w), pole tvaru (N, 2).
    """
    # Transformace 3D bodů na 2D koordináty (u = P . e_u, w = P . e_w)

    # Koordináta u: Projekce P na e_u
    u_koordinaty = np.dot(trajektorie_3D, e_u)

    # Koordináta w: Projekce P na e_w
    w_koordinaty = np.dot(trajektorie_3D, e_w)

    # Sestavení výsledného pole (N, 2)
    trajektorie_2D = np.stack((u_koordinaty, w_koordinaty), axis=1)

    return trajektorie_2D


def full_plane_transform(A: np.ndarray, vec: np.ndarray, traj: np.ndarray) -> np.ndarray:
    """
    Hlavní funkce, která vezme data trajektorií a definice roviny,
    a transformuje 3D trajektorii do 2D báze (u, w).
    Zajišťuje, že A a vec jsou použity jako jeden vektor, i když jsou předány jako pole.

    Args:
        A: Bod(y) A definující rovinu (např. self.crest.position).
        vec: Vektor(y) V definující směr u (např. self.crest.velocity).
        traj: 3D trajektorie k transformaci.

    Returns:
        2D trajektorie.
    """

    # --- Extrakce jednoho vektoru A a VEC ---
    # Zajištění, že bod A a vektor V jsou použity jako jednoduché 3D vektory (3,).

    # Bod A pro definici roviny (požadovaný tvar (3,))
    if A.ndim == 2:
        # Pokud A je pole (N, 3), vezmeme první bod (P[0])
        A_jednotkovy = A[0]
    elif A.ndim == 1:
        A_jednotkovy = A
    else:
        raise ValueError(f"Neočekávaný tvar pro bod A: {A.shape}. Očekává se (3,) nebo (N, 3).")

    # Vektor V pro definici směru u (požadovaný tvar (3,))
    if vec.ndim == 2:
        # Pokud VEC je pole (N, 3), vezmeme první vektor (V[0])
        vec_jednotkovy = vec[0]
    elif vec.ndim == 1:
        vec_jednotkovy = vec
    else:
        raise ValueError(f"Neočekávaný tvar pro vektor V: {vec.shape}. Očekává se (3,) nebo (N, 3).")

    # --- Výpočet Báze a Transformace ---

    # Krok 1: Spočítání báze
    e_u, e_w, _ = urci_bazi_roviny(A_jednotkovy, vec_jednotkovy)

    # Krok 2: Transformace celé trajektorie
    tr = transformuj_trajektorii(e_u, e_w, traj)
    return tr


# --- PŘÍKLAD POUŽITÍ KÓDU ---

# 1. Definice Roviny (Používáme pole, abychom simulovali Váš problémový vstup)
bod_A_vstup = np.array([
    [3.0, 0.0, 0.0],  # Toto se použije jako A
    [3.1, 0.1, 0.1]
])

vektor_v_vstup = np.array([
    [1.0, 1.0, 1.0],  # Toto se použije jako V
    [1.0, 1.0, 1.0]
])

# 2. Ukázková 3D Trajektorie (body P)
trajektorie_3D_ukazka = np.array([
    [0.0, 0.0, 0.0],  # 1. Počátek O
    [1.0, 1.0, 1.0],  # 2. Vektor V
    [3.0, 0.0, 0.0],  # 3. Bod A
    [4.0, 1.0, 1.0],  # 4. V + A
    [-1.0, -1.0, -1.0]  # 5. -V
])

print("### Vstupní data ###")
print(f"Bod A (vstupní pole): {bod_A_vstup.shape}")
print(f"Vektor V (vstupní pole): {vektor_v_vstup.shape}")
print(f"3D Trajektorie P:\n{trajektorie_3D_ukazka}\n")

# 3. Spuštění kompletní transformace
try:
    trajektorie_2D = full_plane_transform(
        bod_A_vstup,
        vektor_v_vstup,
        trajektorie_3D_ukazka
    )

    print("--- Výsledek Transformace ---")
    print("2D Trajektorie (u, w):")
    for P_3D, P_2D in zip(trajektorie_3D_ukazka, trajektorie_2D):
        print(f"3D: {P_3D} -> 2D: {np.round(P_2D, 4)}")

except ValueError as e:
    print(f"Chyba: {e}")