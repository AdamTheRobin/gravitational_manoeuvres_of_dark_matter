import numpy as np

# ====================================================================
# A. GLOBÁLNÍ KONSTANTY A NASTAVENÍ SIMULACE
# ====================================================================

A_VAL = 1.0e10             # Polovina délky hrany krychle
L_HALF = A_VAL
R_TARGET = np.array([0.0, 0.0, 0.0]) # Referenční bod je (0, 0, 0)

# Parametry Importance Sampling (Cíl q(b))
B_CENTER = 5.0e7           # Střed Lognormálního rozdělení b
MU_BETA = np.log(B_CENTER)
SIGMA_BETA = (np.log(1.0e10) - np.log(1.0e4)) / 6.0

# Parametry A-R a Cíle
N_SAMPLES_PER_JOB = 1      # POUZE jeden vzorek na dvojici (v, face)
MAX_ATTEMPTS_GEOM_SEARCH = 1_000_000 # Limit pro nalezení geometricky možného b

WALL_MAP = {
    "x+": (0, L_HALF), "x-": (0, -L_HALF),
    "y+": (1, L_HALF), "y-": (1, -L_HALF),
    "z+": (2, L_HALF), "z-": (2, -L_HALF)
}

# ====================================================================
# B. GEOMETRICKÉ A VZORKOVACÍ FUNKCE
# ====================================================================

def get_wall_params(face_name):
    """Vrací index pevné osy a indexy volných os pro danou stěnu."""
    fixed_idx, fixed_val = WALL_MAP[face_name]
    free_indices = [i for i in range(3) if i != fixed_idx]
    return fixed_idx, fixed_val, free_indices

def q_ne_norm_b(b_val):
    """Vrací nenormalizovanou hustotu q(b) pro výpočet váhy."""
    if b_val <= 0: return 1e-300
    log_b = np.log(b_val)
    exponent = -0.5 * ((log_b - MU_BETA) / SIGMA_BETA)**2
    return np.exp(exponent)

def get_quadratic_coeffs_general(u_val, b_sq, V_VEC, V_MAG2, fixed_idx, fixed_val):
    """
    Dynamicky vypočítá koeficienty A, B, C pro A*v^2 + B*v + C(u, b) = 0
    na základě souřadnic (u=iterovaná, v=řešená, fixed=pevná).
    """

    # 1. Mapování indexů
    free_indices = [i for i in range(3) if i != fixed_idx]
    u_idx = free_indices[0]
    v_idx = free_indices[1]

    # 2. Výpočet Koeficientů

    # A (koeficient v^2)
    A = V_VEC[u_idx]**2 + V_VEC[fixed_idx]**2

    # B (koeficient v)
    B = -2.0 * (V_VEC[fixed_idx] * V_VEC[v_idx] * fixed_val + V_VEC[u_idx] * V_VEC[v_idx] * u_val)

    # C (absolutní člen)
    C = (V_VEC[fixed_idx] * u_val)**2 + (V_VEC[u_idx] * fixed_val)**2 + (V_VEC[u_idx] * u_val)**2
    C -= 2.0 * V_VEC[u_idx] * V_VEC[fixed_idx] * u_val * fixed_val # Zjednodušený algebraický člen
    C -= b_sq * V_MAG2

    return A, B, C

# ====================================================================
# C. JÁDRO GENERÁTORU (FAST GEOMETRIC PASS)
# ====================================================================

def generate_r0_for_pair_fast(v_vec_zadany, face_name):
    """
    Generuje POUZE jeden vzorek r0, w, b - Vzorkuje b a poté geometricky ověřuje a řeší r0.
    """

    if face_name not in WALL_MAP: return np.array([np.nan]*3), 0.0, 0.0, f"Error: Invalid face name"
    V_MAG2 = np.sum(v_vec_zadany**2)
    if V_MAG2 == 0: return np.array([np.nan]*3), 0.0, 0.0, 'Error: V=0'

    fixed_idx, fixed_val, free_indices = get_wall_params(face_name)
    u_idx = free_indices[0]
    v_idx = free_indices[1]

    R0_test = np.zeros(3)
    R0_test[fixed_idx] = fixed_val

    attempts = 0
    while attempts < MAX_ATTEMPTS_GEOM_SEARCH:
        attempts += 1

        # Krok 1: Vzorkování b z Importance Density q(b)
        log_b_sample = np.random.normal(MU_BETA, SIGMA_BETA)
        b_sample = np.exp(log_b_sample)

        if not (1.0e6 <= b_sample <= 1.0e8):
            continue # Zamítnout b, které je mimo cílový rozsah

        # Krok 2: Náhodné vzorkování u (první volná osa)
        u_val = np.random.uniform(-L_HALF, L_HALF)

        # Krok 3: Analytické řešení pro v
        A, B, C = get_quadratic_coeffs_general(u_val, b_sample**2, v_vec_zadany, V_MAG2, fixed_idx, fixed_val)
        D = B**2 - 4.0 * A * C

        if D >= 0:
            # Geometricky možné: Vypočítáme kořeny v
            v_roots = [(-B + np.sqrt(D)) / (2.0 * A), (-B - np.sqrt(D)) / (2.0 * A)]

            # 4. Kontrola a přijetí
            v_choice = np.random.choice(v_roots) # Náhodný výběr z možných kořenů

            if -L_HALF <= v_choice <= L_HALF:

                # --- VZOREK PŘIJAT A GEOMETRICKY MOŽNÝ ---
                r0 = np.zeros(3)
                r0[fixed_idx] = fixed_val
                r0[u_idx] = u_val
                r0[v_idx] = v_choice

                # Výpočet váhy w_ne_norm = 1 / q(b)
                W_ne_norm = 1.0 / q_ne_norm_b(b_sample)

                return r0, W_ne_norm, b_sample, f'Success ({attempts} attempts)'

    return np.array([np.nan]*3), 0.0, 0.0, f'Warning: Failed after {MAX_ATTEMPTS_GEOM_SEARCH} attempts.'

# ====================================================================
# D. ZPRACOVÁNÍ VSTUPNÍCH POLÍ
# ====================================================================

def process_vector_arrays_single_sample(V_vec_array, Face_array):
    """Zpracuje pole V_vec_array a Face_array a vrátí jeden vzorek na dvojici."""

    if V_vec_array.shape[0] != Face_array.shape[0]:
        raise ValueError("Délka V_vec_array a Face_array musí být stejná (N).")

    N_jobs = V_vec_array.shape[0]
    R0_result = np.zeros((N_jobs, 3))
    W_result = np.zeros(N_jobs)
    B_result = np.zeros(N_jobs)

    print(f"Start generování jednoho vzorku pro {N_jobs} dvojic. Cíl E[b]={B_CENTER:.2e}.")

    for i in range(N_jobs):
        v_vec = V_vec_array[i]
        face_name = Face_array[i]

        r0, w, b, status = generate_r0_for_pair_fast(v_vec, face_name)

        R0_result[i] = r0
        W_result[i] = w
        B_result[i] = b

        print(f"  Dvojice {i+1}/{N_jobs} ({face_name}): B: {b:.4e}, W: {w:.4e}, Status: {status}")

    return R0_result, W_result, B_result

# ====================================================================
# E. TESTOVACÍ BLOK if __name__ == "__main__"
# ====================================================================

if __name__ == "__main__":

    print("--- START TESTOVÁNÍ ČISTÉHO CIS S GEOMETRICKÝM PRŮCHODEM ---")

    # Testovací vstupní pole (N=4)
    V_VEC_ARRAY_TEST = np.array([
        [1.5e7, 0.5e7, 1.0e7],   # 0. Z+ (Šikmá)
        [1.0e7, -1.0e7, 0.5e7],  # 1. X- (Šikmá)
        [0.1e7, 0.1e7, 0.1e7],   # 2. Y+ (Pomalá, malá b)
        [-2.0e7, 1.0e7, -3.0e7]  # 3. Z- (Rychlá)
    ])

    FACE_ARRAY_TEST = np.array(["z+", "x-", "y+", "z-"])

    R0_result, W_result, B_result = process_vector_arrays_single_sample(V_VEC_ARRAY_TEST, FACE_ARRAY_TEST)

    print("\n==============================================")
    print("FINÁLNÍ TABULKA VÝSLEDKŮ (N=4)")
    print("==============================================")
    print("Index | Stěna | R0 [x, y, z] | B_impact | W_ne_norm")
    print("---------------------------------------------------------------------------------")

    # Tisk výsledků a výpočet diagnostiky
    total_w = np.sum(W_result)
    total_samples = R0_result.shape[0]

    if total_samples > 0:
        W_normalized = W_result / total_w
        avg_b_weighted_nis = np.average(B_result, weights=W_normalized)

        for i in range(total_samples):
            face = FACE_ARRAY_TEST[i]
            r = R0_result[i]
            b = B_result[i]
            w = W_result[i]
            print(f"{i:<5} | {face:<5} | [{r[0]:.2e}, {r[1]:.2e}, {r[2]:.2e}] | {b:.4e} | {w:.4e}")

        print("\n--- NIS DIAGNOSTIKA ---")
        print(f"Průměrné B (vzorkované, E[b]_q): {np.mean(B_result):.4e}")
        print(f"Vážený E[b] (NIS odhad E[b]_p): {avg_b_weighted_nis:.4e}")