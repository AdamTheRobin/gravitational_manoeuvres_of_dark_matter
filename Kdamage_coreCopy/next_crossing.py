import numpy as np
from scipy.optimize import brentq
from typing import Tuple


def find_crossing(
        r0: np.ndarray,
        v0: np.ndarray,
        mu: float = 1.0,
        S: float = 1.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Řešení průsečíků POUZE pro HYPERBOLICKÉ dráhy (ecc > 1).
    Používá Interval Zooming, filtraci V a T=0/deduplikaci.
    """

    # --- 1. ORBITÁLNÍ PARAMETRY (Vektorizace N) ---
    if r0.ndim == 1: r0 = r0[np.newaxis, :]
    if v0.ndim == 1: v0 = v0[np.newaxis, :]

    N = r0.shape[0]

    # Výpočet orbitálních prvků
    r0_mag = np.linalg.norm(r0, axis=1);
    v0_mag = np.linalg.norm(v0, axis=1)
    h = np.cross(r0, v0, axis=1);
    h_mag = np.linalg.norm(h, axis=1)
    e_vec = (np.cross(v0, h, axis=1) / mu) - (r0 / r0_mag[:, np.newaxis])
    ecc = np.linalg.norm(e_vec, axis=1)

    energy = (v0_mag ** 2 / 2) - (mu / r0_mag)
    A = -mu / (2 * energy)
    N_mean = np.sqrt(mu / np.abs(A) ** 3)

    # Orbitální rámec
    I_hat = e_vec / ecc[:, np.newaxis];
    K_hat = h / h_mag[:, np.newaxis]
    J_hat = np.cross(K_hat, I_hat, axis=1)

    is_hyperbolic = ecc > 1.0

    R_MAX_CUBE = S * np.sqrt(3)
    P_MAX_ORBIT = 2 * np.pi * np.sqrt(R_MAX_CUBE ** 3 / mu)
    T_MAX = P_MAX_ORBIT * 1.05

    # Toleranční konstanty
    TOL = 1e-7  # Obecná tolerance pro polohu
    BRENTQ_XTOL = 1e-14  # Přísná numerická tolerance pro čas T
    V_TOL = 1e-5  # Tolerance pro směr rychlosti
    T0_TOL = 1e-9  # Tolerance pro detekci T=0

    # --- 2. VNITŘNÍ FUNKCE (Skalární a Vektorová) ---

    def _kepler_H_solver_single(M_val: float, i: int) -> float:
        """Skalární řešení H pro hyperbolické dráhy."""
        if not is_hyperbolic[i]: return np.nan
        e = ecc[i]
        if np.abs(M_val) > 700: return np.sign(M_val) * np.log(2 * np.abs(M_val) / e)
        H = M_val / (e - 1)
        for _ in range(20):
            try:
                f_H = e * np.sinh(H) - H - M_val
                f_prime_H = e * np.cosh(H) - 1
            except OverflowError:
                return np.nan
            if np.abs(f_prime_H) < 1e-10: return np.nan
            H_new = H - f_H / f_prime_H
            if np.abs(H_new - H) < 1e-12: return H_new
            H = H_new
        return np.nan

    def _state_vector_scalar(T: float, i: int) -> Tuple[np.ndarray, np.ndarray]:
        """Skalární propagace: Vrací NaN, pokud není hyperbolická."""
        R_nan, V_nan = np.full((3,), np.nan), np.full((3,), np.nan)
        if not is_hyperbolic[i]: return R_nan, V_nan

        M = N_mean[i] * T
        H = _kepler_H_solver_single(M, i)
        if np.isnan(H): return R_nan, V_nan

        e = ecc[i];
        A_val = A[i];
        N_m = N_mean[i]

        X_orbit = A_val * (e - np.cosh(H));
        Y_orbit = A_val * np.sinh(H) * np.sqrt(e ** 2 - 1) / np.abs(A_val)

        dHdt = N_m / (e * np.cosh(H) - 1)
        VX_orbit = -A_val * np.sinh(H) * dHdt
        VY_orbit = A_val * np.cosh(H) * np.sqrt(e ** 2 - 1) / np.abs(A_val) * dHdt

        R = X_orbit * I_hat[i] + Y_orbit * J_hat[i]
        V = VX_orbit * I_hat[i] + VY_orbit * J_hat[i]
        return R, V

    def _error_function_for_brentq(T: float, i: int, axis_idx: int, target_value: float) -> float:
        R, _ = _state_vector_scalar(T, i)
        if np.any(np.isnan(R)):
            raise ValueError("NaN detected (non-hyperbolic or solver failed).")
        return R[axis_idx] - target_value

    def _state_vector_matrix(T_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Vektorová propagace pro hrubou detekci (pro Interval Zooming)."""
        T_points = T_matrix.shape[1];
        TIMES_FLAT = T_matrix.flatten()

        ecc_flat = np.repeat(ecc, T_points);
        A_flat = np.repeat(A, T_points);
        N_mean_flat = np.repeat(N_mean, T_points)
        M_flat = N_mean_flat * TIMES_FLAT;
        is_hyperbolic_flat = np.repeat(is_hyperbolic, T_points)

        M_flat[~is_hyperbolic_flat] = np.nan

        # Vektorizovaný H solver
        H_flat = M_flat / (ecc_flat - 1)
        for _ in range(20):
            valid = ~np.isnan(H_flat)
            if not np.any(valid): break
            H_v = H_flat[valid];
            e_v = ecc_flat[valid];
            M_v = M_flat[valid]
            f_H = e_v * np.sinh(H_v) - H_v - M_v;
            f_prime_H = e_v * np.cosh(H_v) - 1
            f_prime_H[np.abs(f_prime_H) < 1e-10] = np.inf
            H_flat[valid] = H_v - f_H / f_prime_H

        R_flat, V_flat = np.full((N * T_points, 3), np.nan), np.full((N * T_points, 3), np.nan)
        valid_indices = ~np.isnan(H_flat)

        if np.any(valid_indices):
            H_valid = H_flat[valid_indices];
            ecc_val = ecc_flat[valid_indices];
            A_val = A_flat[valid_indices];
            N_mean_val = N_mean_flat[valid_indices]

            X_orbit = A_val * (ecc_val - np.cosh(H_valid));
            Y_orbit = A_val * np.sinh(H_valid) * np.sqrt(ecc_val ** 2 - 1) / np.abs(A_val)
            dHdt = N_mean_val / (ecc_val * np.cosh(H_valid) - 1)
            VX_orbit = -A_val * np.sinh(H_valid) * dHdt;
            VY_orbit = A_val * np.cosh(H_valid) * np.sqrt(ecc_val ** 2 - 1) / np.abs(A_val) * dHdt

            # Správné broadcasting: Roztažení I_hat, J_hat a filtrace
            I_hat_flat = np.repeat(I_hat, T_points, axis=0)[valid_indices]
            J_hat_flat = np.repeat(J_hat, T_points, axis=0)[valid_indices]

            R_flat[valid_indices] = X_orbit[:, np.newaxis] * I_hat_flat + Y_orbit[:, np.newaxis] * J_hat_flat
            V_flat[valid_indices] = VX_orbit[:, np.newaxis] * I_hat_flat + VY_orbit[:, np.newaxis] * J_hat_flat

        return R_flat.reshape(N, T_points, 3), V_flat.reshape(N, T_points, 3)

    # --- 3. HLEDÁNÍ PRŮSEČÍKŮ ---

    all_crossings = []

    # --- 3.1 Kontrola T=0 (Vstupní průsečík s kontrolou směru V DOVNITŘ) ---
    is_R0_valid_crossing = np.zeros(N, dtype=bool)
    is_on_plus_S = (np.abs(r0) > S - TOL) & (r0 > 0)
    is_on_minus_S = (np.abs(r0) > S - TOL) & (r0 < 0)

    for i in range(N):
        if is_hyperbolic[i]:
            on_boundary_check = False
            for axis in range(3):
                # Směr dovnitř: +S stěna a V < -V_TOL NEBO -S stěna a V > V_TOL
                if is_on_plus_S[i, axis] and v0[i, axis] < -V_TOL:
                    on_boundary_check = True;
                    break
                if is_on_minus_S[i, axis] and v0[i, axis] > V_TOL:
                    on_boundary_check = True;
                    break

            if on_boundary_check and np.all(np.abs(r0[i]) <= S + TOL):
                is_R0_valid_crossing[i] = True

    if np.any(is_R0_valid_crossing):
        i_R0 = np.where(is_R0_valid_crossing)[0]
        R0_crossing_data = np.stack([
            i_R0, np.zeros_like(i_R0, dtype=float),
            r0[i_R0, 0], r0[i_R0, 1], r0[i_R0, 2],
            v0[i_R0, 0], v0[i_R0, 1], v0[i_R0, 2]
        ], axis=1)
        all_crossings.append(R0_crossing_data)

    # --- 3.2 Hledání T != 0 (Interval Zooming a kontrola směru V VEN) ---

    NUM_POINTS_COARSE = 2000
    TIMES_1D_COARSE = np.linspace(-T_MAX, T_MAX, NUM_POINTS_COARSE)
    TIMES_MATRIX = np.tile(TIMES_1D_COARSE, (N, 1))

    R_matrix, _ = _state_vector_matrix(TIMES_MATRIX)

    PLANES = [(0, S), (0, -S), (1, S), (1, -S), (2, S), (2, -S)]

    for axis_idx, target_value in PLANES:

        F_values = R_matrix[:, :, axis_idx] - target_value
        sign_change = np.diff(np.sign(F_values), axis=1)
        crossing_points = np.where(np.abs(sign_change) == 2)

        i_cross = crossing_points[0];
        j_cross = crossing_points[1]

        if i_cross.size == 0: continue

        t_a_coarse = TIMES_1D_COARSE[j_cross]
        t_b_coarse = TIMES_1D_COARSE[j_cross + 1]

        t_root_estimate = np.full_like(t_a_coarse, np.nan, dtype=float)
        NUM_POINTS_ZOOM = 100

        for k in range(len(i_cross)):
            i_idx = i_cross[k];
            t_a = t_a_coarse[k];
            t_b = t_b_coarse[k]

            # Sub-dělení (Zoom) intervalu [ta, tb]
            T_zoom = np.linspace(t_a, t_b, NUM_POINTS_ZOOM)
            R_zoom_list = []

            for T_val in T_zoom:
                R_zoom_list.append(_state_vector_scalar(T_val, i_idx)[0][axis_idx])

            F_zoom = np.array(R_zoom_list) - target_value
            sign_change_zoom = np.diff(np.sign(F_zoom))
            j_zoom_cross = np.where(np.abs(sign_change_zoom) == 2)[0]

            # Přesnější interval pro brentq
            if j_zoom_cross.size > 0:
                t_a_new = T_zoom[j_zoom_cross[0]];
                t_b_new = T_zoom[j_zoom_cross[0] + 1]
            else:
                t_a_new = t_a;
                t_b_new = t_b  # Použijeme hrubý interval

            try:
                t_root_estimate[k] = brentq(_error_function_for_brentq, t_a_new, t_b_new,
                                            args=(i_idx, axis_idx, target_value),
                                            xtol=BRENTQ_XTOL)
            except ValueError:
                t_root_estimate[k] = np.nan
            except Exception:
                t_root_estimate[k] = np.nan

        # Získání R, V (pro filtraci směru V)
        get_R_vectorized = np.vectorize(lambda t, i: _state_vector_scalar(t, i)[0], otypes=[float],
                                        signature='(),()->(n)')
        get_V_vectorized = np.vectorize(lambda t, i: _state_vector_scalar(t, i)[1], otypes=[float],
                                        signature='(),()->(n)')

        R_intersect = get_R_vectorized(t_root_estimate, i_cross)
        V_intersect = get_V_vectorized(t_root_estimate, i_cross)

        is_nan = np.isnan(t_root_estimate)

        # Kontrola V SMĚREM VEN
        is_correct_velocity_direction = np.full_like(is_nan, False)
        valid_idx = np.where(~is_nan)[0]
        if valid_idx.size > 0:
            V_axis_subset = V_intersect[valid_idx, axis_idx]
            if target_value > 0:  # Stěna +S (V musí být kladné)
                is_correct_velocity_direction[valid_idx] = V_axis_subset > V_TOL
            else:  # Stěna -S (V musí být záporné)
                is_correct_velocity_direction[valid_idx] = V_axis_subset < -V_TOL

        # Kontrola, že je na ploše krychle
        other_axes_mask = np.ones(3, dtype=bool);
        other_axes_mask[axis_idx] = False
        is_on_face = np.full_like(is_nan, False)
        if np.any(~is_nan):
            is_on_face[~is_nan] = np.all(np.abs(R_intersect[~is_nan][:, other_axes_mask]) <= S + TOL, axis=1)

        # Finální maska: Je na ploše AND má správný směr V AND není T=0
        is_valid_time = (np.abs(t_root_estimate) <= T_MAX) & (np.abs(t_root_estimate) > T0_TOL)
        final_valid_crossings = is_on_face & is_valid_time & (~is_nan) & is_correct_velocity_direction

        crossings_subset = np.stack([
            i_cross[final_valid_crossings],
            t_root_estimate[final_valid_crossings],
            R_intersect[final_valid_crossings, 0], R_intersect[final_valid_crossings, 1],
            R_intersect[final_valid_crossings, 2],
            V_intersect[final_valid_crossings, 0], V_intersect[final_valid_crossings, 1],
            V_intersect[final_valid_crossings, 2]
        ], axis=1)

        all_crossings.append(crossings_subset)

    # --- 4. FINÁLNÍ ALOKACE A DEDUP LIKACE (Opravená logika T=0) ---

    R_final = np.full((N, 12, 3), np.nan);
    V_final = np.full((N, 12, 3), np.nan);
    T_final = np.full((N, 12), np.inf)

    if not all_crossings: return R_final, V_final, T_final

    all_crossings_combined = np.concatenate(all_crossings, axis=0)

    # 4.1 Rozdělení na T=0 a T != 0
    is_T0 = np.abs(all_crossings_combined[:, 1]) < T0_TOL
    T0_crossings = all_crossings_combined[is_T0]
    NonT0_crossings = all_crossings_combined[~is_T0]

    # 4.2 DEDUPLIKACE POUZE T != 0 bodů
    if NonT0_crossings.shape[0] > 1:
        sort_indices = np.lexsort((NonT0_crossings[:, 1], NonT0_crossings[:, 0]))
        sorted_NonT0_crossings = NonT0_crossings[sort_indices]

        is_unique_nonT0 = np.ones(sorted_NonT0_crossings.shape[0], dtype=bool)
        TIME_TOL_DEDUP = 1e-9;
        POS_TOL_DEDUP = 1e-8

        i_diff = np.diff(sorted_NonT0_crossings[:, 0])
        t_diff = np.abs(np.diff(sorted_NonT0_crossings[:, 1]))
        r_diff = np.linalg.norm(np.diff(sorted_NonT0_crossings[:, 2:5], axis=0), axis=1)

        is_duplicate_next = (i_diff == 0) & (t_diff < TIME_TOL_DEDUP) & (r_diff < POS_TOL_DEDUP)
        is_unique_nonT0[1:] = ~is_duplicate_next

        final_NonT0_crossings = sorted_NonT0_crossings[is_unique_nonT0]
    else:
        final_NonT0_crossings = NonT0_crossings

    # 4.3 Rekombinace a finální třídění (T=0 body jdou vždy na začátek)
    final_unique_crossings = np.concatenate([T0_crossings, final_NonT0_crossings], axis=0)

    sort_indices = np.lexsort((final_unique_crossings[:, 1], final_unique_crossings[:, 0]))
    final_unique_crossings = final_unique_crossings[sort_indices]

    # 4.4 Plnění finálních matic
    unique_indices, counts = np.unique(final_unique_crossings[:, 0], return_counts=True)

    current_index = 0
    for i_idx, count in zip(unique_indices.astype(int), counts):
        start = current_index;
        end = start + min(count, 12)

        data_slice = final_unique_crossings[start:end]
        fill_indices = np.arange(data_slice.shape[0])

        T_final[i_idx, fill_indices] = data_slice[:, 1]
        R_final[i_idx, fill_indices, 0] = data_slice[:, 2]
        R_final[i_idx, fill_indices, 1] = data_slice[:, 3]
        R_final[i_idx, fill_indices, 2] = data_slice[:, 4]
        V_final[i_idx, fill_indices, 0] = data_slice[:, 5]
        V_final[i_idx, fill_indices, 1] = data_slice[:, 6]
        V_final[i_idx, fill_indices, 2] = data_slice[:, 7]

        current_index += count

    return R_final, V_final, T_final


# ======================================================================
# PŘÍKLAD POUŽITÍ A TESTOVÁNÍ
# ======================================================================

if __name__ == '__main__':
    print("Test kódu POUZE pro HYPERBOLICKÉ dráhy s Interval Zooming a V filtrací.")
    S_test = 1.0

    # Vstupní data (z Vašeho dotazu, trajektorie 1)
    r0_test = np.array([
        [-0.45065, -0.58429, 1.00000],  # Trajektorie 1: Měla by mít POUZE 2 body (T=0 Vstup a T>0 Výstup)
        [0.5, 0.5, 0.5],  # Trajektorie 2: Uvnitř
        [1.0, 0.0, 0.0]  # Trajektorie 3: Na stěně, směřuje ven (Měla by být ignorována v T=0)
    ])
    v0_test = np.array([
        [-6.39, 5.03, -1.56],  # T1: Hyperbolická, Vz < 0 (Dovnitř)
        [1.5, 0.1, 0.1],  # T2: Hyperbolická, Směřuje ven (Výstup)
        [1.5, 0.1, 0.1]  # T3: Hyperbolická, Vx > 0 (Ven), proto T=0 ignorováno
    ])

    R_cross, V_cross, T_cross = find_crossing_points_hyperbolic_only(r0_test, v0_test, S=S_test)

    print("=" * 80)
    print("VÝSLEDEK (Dráha 1 by měla mít POUZE 2 unikátní body)")
    print("=" * 80)

    for i in range(R_cross.shape[0]):
        num_found = np.sum(T_cross[i] != np.inf)
        # Výpočet excentricity pro kontrolu
        r0_mag_i = np.linalg.norm(r0_test[i]);
        v0_mag_i = np.linalg.norm(v0_test[i])
        h_i = np.cross(r0_test[i], v0_test[i]);
        e_vec_i = (np.cross(v0_test[i], h_i) / 1.0) - (r0_test[i] / r0_mag_i)
        ecc_i = np.linalg.norm(e_vec_i)

        print(f"\n--- Dráha {i + 1} (ecc={ecc_i:.4f}, hyperbolická: {ecc_i > 1.0}) ---")
        if num_found > 0:
            print(f"Nalezeno unikátních průsečíků: {num_found}")
            print("Časy (T) [s]:")
            print(T_cross[i, :num_found])
            print("Polohy R:")
            print(R_cross[i, :num_found].round(5))
        else:
            print("Nalezeno unikátních průsečíků: 0")