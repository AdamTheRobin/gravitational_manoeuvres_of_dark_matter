import numpy as np
from typing import Tuple, List

# --- Globální konstanty ---
TOL = 1e-7  # Obecná tolerance pro polohu a deduplikaci
V_TOL = 1e-5  # Tolerance pro směr rychlosti
T0_TOL = 1e-9  # Tolerance pro detekci T=0 (periapsis)


# ======================================================================
# 1. ORBITÁLNÍ FUNKCE A ZÁKLADNÍ ANALYTIKA
# ======================================================================

def _get_elements(r0: np.ndarray, v0: np.ndarray, mu: float = 1.0) -> dict:
    """Vypočítá klíčové prvky pro hyperbolu."""
    r0_mag = np.linalg.norm(r0, axis=1);
    v0_mag = np.linalg.norm(v0, axis=1)
    h = np.cross(r0, v0, axis=1);
    h_mag = np.linalg.norm(h, axis=1)
    e_vec = (np.cross(v0, h, axis=1) / mu) - (r0 / r0_mag[:, np.newaxis])
    ecc = np.linalg.norm(e_vec, axis=1)

    energy = (v0_mag ** 2 / 2) - (mu / r0_mag)
    A = -mu / (2 * energy)  # Velikost hlavní poloosy |a|

    # Stabilizace pro hyperbolu (semi-latus rectum a orbitální rámec)
    p = h_mag ** 2 / mu
    I_hat = e_vec / ecc[:, np.newaxis]
    K_hat = h / h_mag[:, np.newaxis]
    J_hat = np.cross(K_hat, I_hat, axis=1)

    return {'ecc': ecc, 'A': A, 'p': p, 'I_hat': I_hat, 'J_hat': J_hat, 'is_hyperbolic': ecc > 1.0}


def _state_from_H(H: float, i: int, el: dict, mu: float = 1.0) -> Tuple[np.ndarray, np.ndarray, float]:
    """Analyticky spočítá R, V a T z H (pro hyperbolu)."""
    e, A = el['ecc'][i], el['A'][i]
    I_hat, J_hat = el['I_hat'][i], el['J_hat'][i]

    try:
        cosh_H = np.cosh(H);
        sinh_H = np.sinh(H)
    except OverflowError:
        return np.full((3,), np.nan), np.full((3,), np.nan), np.nan

    # Poloha R
    # Faktor pro Y_orbit je sqrt(e^2-1) * A / |A|
    Y_factor = np.sqrt(e[i] ** 2 - 1) * A[i] / np.abs(A[i])

    X_orbit = A[i] * (e[i] - cosh_H)
    Y_orbit = sinh_H * Y_factor

    R = X_orbit * I_hat + Y_orbit * J_hat

    # Rychlost V
    N_mean = np.sqrt(mu / np.abs(A[i]) ** 3)
    denom = e[i] * cosh_H - 1
    if np.abs(denom) < 1e-10: return np.full((3,), np.nan), np.full((3,), np.nan), np.nan

    dHdt = N_mean / denom
    VX_orbit = -A[i] * sinh_H * dHdt
    VY_orbit = cosh_H * Y_factor * dHdt

    V = VX_orbit * I_hat + VY_orbit * J_hat

    # Čas T
    M = e[i] * sinh_H - H
    T = M / N_mean

    return R, V, T


# ======================================================================
# 2. ANALYTICKÉ ŘEŠENÍ (KVADRATICKÁ ROVNICE)
# ======================================================================

def _solve_H_analytically(i: int, axis_idx: int, target_value: float, S: float, el: dict) -> List[np.ndarray]:
    """
    Řeší C1*cosh(H) + C2*sinh(H) = C3 pro H pomocí kvadratické rovnice (z=e^H).
    Vrací seznam průsečíků: [index, T, R.x, R.y, R.z, V.x, V.y, V.z]
    """
    e, A = el['ecc'][i], el['A'][i]
    I_hat, J_hat = el['I_hat'][i], el['J_hat'][i]

    # Koeficienty rovnice C1*cosh(H) + C2*sinh(H) = C3
    C1 = A[i] * I_hat[axis_idx]

    # Faktor pro Y_orbit je sqrt(e^2-1) * A / |A|
    Y_factor = np.sqrt(e[i] ** 2 - 1) * A[i] / np.abs(A[i])
    C2 = Y_factor * J_hat[axis_idx]

    C3 = target_value

    # Koeficienty kvadratické rovnice: (C1 + C2) z^2 - 2*C3*z + (C2 - C1) = 0
    a_quad = C1 + C2
    b_quad = -2 * C3
    c_quad = C2 - C1

    if np.abs(a_quad) < 1e-12:
        # Lineární případ (např. C1 + C2 = 0)
        if np.abs(b_quad) < 1e-12: return []
        z_roots = [(C1 - C2) / (-2 * C3)]
    else:
        # Standardní kvadratické řešení
        discriminant = b_quad ** 2 - 4 * a_quad * c_quad
        if discriminant < 0: return []

        # Pro minimalizaci numerického odečítání použijeme vzorec s ochranou (alternativa k b_quad -/+ sqrt)
        if b_quad > 0:
            q = -0.5 * (b_quad + np.sqrt(discriminant))
        else:
            q = -0.5 * (b_quad - np.sqrt(discriminant))

        z_roots = []
        if np.abs(q) > 1e-12:
            z_roots.append(q / a_quad)
            z_roots.append(c_quad / q)
        else:  # Pokud q=0, řešení je degenerované, ale platné z1=0, z2=c/a
            if np.abs(c_quad) < 1e-12:
                z_roots = [0.0]  # Speciální případ, z=0 (H=-inf)

    results = []
    for z in z_roots:
        if z <= 0 or np.iscomplex(z): continue  # H musí být reálné, z=e^H musí být kladné

        H = np.log(z.real)

        R, V, T = _state_from_H(H, i, el, mu)

        if np.isnan(T) or np.any(np.isnan(R)): continue

        # Fyzikální filtr: Kontrola, že je na ploše krychle
        is_on_face = True
        for ax in range(3):
            if ax != axis_idx and np.abs(R[ax]) > S + TOL:
                is_on_face = False;
                break

        if is_on_face:
            results.append(np.array([i, T, R[0], R[1], R[2], V[0], V[1], V[2]]))

    return results


# ======================================================================
# 3. HLAVNÍ FUNKCE A FILTRACE
# ======================================================================

def find_crossing_points_hyperbolic_analytical(
        r0: np.ndarray,
        v0: np.ndarray,
        mu: float = 1.0,
        S: float = 1.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Analytické řešení průsečíků hyperbolických drah (H) s krychlí.
    """
    if r0.ndim == 1: r0 = r0[np.newaxis, :]
    if v0.ndim == 1: v0 = v0[np.newaxis, :]

    N = r0.shape[0]
    elements = _get_elements(r0, v0, mu)
    is_hyperbolic = elements['is_hyperbolic']

    all_crossings = []

    # T=0 CHECK (Vstupní průsečík, pokud R0 je na stěně a V směřuje dovnitř)
    is_R0_valid_crossing = np.zeros(N, dtype=bool)
    is_on_plus_S = (np.abs(r0) > S - TOL) & (r0 > 0)
    is_on_minus_S = (np.abs(r0) > S - TOL) & (r0 < 0)

    for i in range(N):
        if is_hyperbolic[i]:
            check = False
            for axis in range(3):
                if (is_on_plus_S[i, axis] and v0[i, axis] < -V_TOL) or \
                        (is_on_minus_S[i, axis] and v0[i, axis] > V_TOL):
                    check = True;
                    break
            if check and np.all(np.abs(r0[i]) <= S + TOL): is_R0_valid_crossing[i] = True

    if np.any(is_R0_valid_crossing):
        i_R0 = np.where(is_R0_valid_crossing)[0]
        R0_crossing_data = np.stack([i_R0, np.zeros_like(i_R0, dtype=float),
                                     r0[i_R0, 0], r0[i_R0, 1], r0[i_R0, 2], v0[i_R0, 0], v0[i_R0, 1], v0[i_R0, 2]
                                     ], axis=1)
        all_crossings.append(R0_crossing_data)

    # ANALYTICKÝ H SEARCH (Analytické řešení geometrie)
    PLANES = [(0, S), (0, -S), (1, S), (1, -S), (2, S), (2, -S)]

    for i in range(N):
        if not is_hyperbolic[i]: continue

        for axis_idx, target_value in PLANES:

            # Najdeme analytické kořeny (H) a s nimi spojené (R, V, T)
            new_crossings = _solve_H_analytically(i, axis_idx, target_value, S, elements)

            # Fyzikální filtr pro V (směr ven)
            for crossing_data in new_crossings:
                T = crossing_data[1];
                V = crossing_data[5:8]

                # Pokud je T=0, je to periapsida na stěně, přidáme ji jen jednou (buď zde nebo v T=0 checku)
                if np.abs(T) < T0_TOL: continue

                # Kontrola V SMĚREM VEN (pro T > 0)
                is_V_correct = False
                V_axis = V[axis_idx]
                if target_value > 0:  # Stěna +S (V musí být kladné)
                    is_V_correct = V_axis > V_TOL
                else:  # Stěna -S (V musí být záporné)
                    is_V_correct = V_axis < -V_TOL

                if is_V_correct:
                    all_crossings.append(crossing_data)

    # FINALIZACE (Deduplikace a plnění matic - ZDE NENÍ ZJEDNODUŠENÍ MOŽNÉ)
    R_final = np.full((N, 12, 3), np.nan);
    V_final = np.full((N, 12, 3), np.nan);
    T_final = np.full((N, 12), np.inf)

    if not all_crossings: return R_final, V_final, T_final

    all_crossings_combined = np.array(all_crossings)

    # Rozdělení na T=0 a T!=0
    is_T0 = np.abs(all_crossings_combined[:, 1]) < T0_TOL
    T0_crossings = all_crossings_combined[is_T0]
    NonT0_crossings = all_crossings_combined[~is_T0]

    # Deduplikace T != 0 bodů
    if NonT0_crossings.shape[0] > 1:
        sort_indices = np.lexsort((NonT0_crossings[:, 1], NonT0_crossings[:, 0]))
        sorted_NonT0_crossings = NonT0_crossings[sort_indices]
        i_diff = np.diff(sorted_NonT0_crossings[:, 0])
        t_diff = np.abs(np.diff(sorted_NonT0_crossings[:, 1]))
        r_diff = np.linalg.norm(np.diff(sorted_NonT0_crossings[:, 2:5], axis=0), axis=1)
        is_duplicate_next = (i_diff == 0) & (t_diff < 1e-9) & (r_diff < 1e-8)
        is_unique_nonT0 = np.ones(sorted_NonT0_crossings.shape[0], dtype=bool)
        is_unique_nonT0[1:] = ~is_duplicate_next
        final_NonT0_crossings = sorted_NonT0_crossings[is_unique_nonT0]
    else:
        final_NonT0_crossings = NonT0_crossings

    final_unique_crossings = np.concatenate([T0_crossings, final_NonT0_crossings], axis=0)
    sort_indices = np.lexsort((final_unique_crossings[:, 1], final_unique_crossings[:, 0]))
    final_unique_crossings = final_unique_crossings[sort_indices]

    unique_indices, counts = np.unique(final_unique_crossings[:, 0], return_counts=True)

    current_index = 0
    for i_idx, count in zip(unique_indices.astype(int), counts):
        start = current_index;
        end = start + min(count, 12)
        data_slice = final_unique_crossings[start:end]
        fill_indices = np.arange(data_slice.shape[0])

        T_final[i_idx, fill_indices] = data_slice[:, 1]
        R_final[i_idx, fill_indices, :] = data_slice[:, 2:5]
        V_final[i_idx, fill_indices, :] = data_slice[:, 5:8]

        current_index += count

    return R_final, V_final, T_final


# ======================================================================
# PŘÍKLAD POUŽITÍ A TESTOVÁNÍ
# ======================================================================

if __name__ == '__main__':
    print("Test kódu POUZE pro HYPERBOLICKÉ dráhy s ANALYTICKÝM řešením H (Kvadratická rovnice).")
    S_test = 1.0

    r0_test = np.array([
        [-0.45065, -0.58429, 1.00000],  # T1: Na stěně Z=S, Vstup
        [0.5, 0.5, 0.5],  # T2: Uvnitř (výstup na X=S)
    ])
    v0_test = np.array([
        [-6.39, 5.03, -1.56],  # T1: Hyperbola, Vstup Z=S, Výstup někde jinde
        [1.5, 0.1, 0.1],  # T2: Hyperbola, Vstup (T<0) a Výstup (T>0)
    ])

    R_cross, V_cross, T_cross = find_crossing_points_hyperbolic_analytical(r0_test, v0_test, S=S_test)

    print("\n" + "=" * 80)
    print("VÝSLEDEK ANALYTICKÉHO ŘEŠENÍ")
    print("=" * 80)

    for i in range(R_cross.shape[0]):
        num_found = np.sum(T_cross[i] != np.inf)

        print(f"\n--- Dráha {i + 1} ---")
        if num_found > 0:
            print(f"Nalezeno unikátních průsečíků: {num_found}")
            print("Časy (T) [s]:")
            print(T_cross[i, :num_found].round(8))
            print("Polohy R (zaokrouhleno na 5 des. míst):")
            print(R_cross[i, :num_found].round(5))
        else:
            print("Nalezeno unikátních průsečíků: 0")