import numpy as np


# --- Vektorizovaná funkce pro výpočet všech elementů dráhy ---

def get_vector_elements_vectorized(R_VECTORS, V_VECTORS, mu, R_sphere):
    """
    Vektorizovaně vypočítá všechny konstanty dráhy a limity nu pro N vstupních párů.
    Vstup: R_VECTORS a V_VECTORS musí mít stejný tvar (N, 3).
    """
    # Klíčové: np.cross(..., axis=1) zajišťuje párování R[i] s V[i]
    r_norm = np.linalg.norm(R_VECTORS, axis=1)
    v_norm = np.linalg.norm(V_VECTORS, axis=1)
    h_vec = np.cross(R_VECTORS, V_VECTORS, axis=1)
    h_norm = np.linalg.norm(h_vec, axis=1)

    r_div_r_norm = R_VECTORS / r_norm[:, np.newaxis]
    e_vec = (np.cross(V_VECTORS, h_vec, axis=1) / mu) - r_div_r_norm
    e = np.linalg.norm(e_vec, axis=1)

    is_hyperbola = e > 1.0
    e_hyp = np.where(is_hyperbola, e, 1.0)
    p = np.where(is_hyperbola, h_norm ** 2 / mu, 0.0)

    P_hat = np.zeros_like(R_VECTORS)
    W_hat = np.zeros_like(R_VECTORS)
    P_hat[is_hyperbola] = e_vec[is_hyperbola] / e_hyp[is_hyperbola][:, np.newaxis]
    W_hat[is_hyperbola] = h_vec[is_hyperbola] / h_norm[is_hyperbola][:, np.newaxis]
    Q_hat = np.cross(W_hat, P_hat, axis=1)

    # Výpočet nu_lim
    cos_nu_lim_r = (1 / e_hyp) * (p / R_sphere - 1)
    nu_inf = np.arccos(np.clip(-1.0 / e_hyp, -1.0, 1.0))
    use_nu_inf_condition = cos_nu_lim_r < -1.0 / e_hyp
    nu_lim_R = np.arccos(np.clip(cos_nu_lim_r, -1.0, 1.0))

    nu_lim = np.where(use_nu_inf_condition, nu_inf, nu_lim_R)
    nu_lim = np.where(is_hyperbola, nu_lim, 0.0)

    return {
        'e': e, 'p': p, 'P_hat': P_hat, 'Q_hat': Q_hat,
        'nu_lim': nu_lim, 'is_hyperbola': is_hyperbola
    }


# --- Vektorizovaná funkce pro generování všech bodů ---

def generate_all_trajectory_points(elements, num_points):
    """
    Generuje body trajektorie pro všech N drah najednou,
    Vrací pole tvaru (N, num_points, 3).
    """
    N = elements['e'].shape[0]
    e, p, P_hat, Q_hat, nu_lim = (elements['e'], elements['p'], elements['P_hat'],
                                  elements['Q_hat'], elements['nu_lim'])

    # Vytvoření 2D pole (N, num_points) parametru nu pro oba segmenty

    # np.linspace vytvoří pole (num_points,) a broadcasting ho správně rozšíří
    t_interp = np.linspace(0, 1, num_points)

    # Segment 1: [-nu_lim, 0]
    nu_start_1 = -nu_lim[:, np.newaxis]  # Tvar (N, 1)
    nu_end_1 = np.zeros((N, 1))
    nu_array_1 = nu_start_1 + (nu_end_1 - nu_start_1) * t_interp  # Tvar (N, num_points)

    # Segment 2: [0, nu_lim]
    nu_start_2 = np.zeros((N, 1))
    nu_end_2 = nu_lim[:, np.newaxis]
    nu_array_2 = nu_start_2 + (nu_end_2 - nu_start_2) * t_interp  # Tvar (N, num_points)

    # Rozšíření elementů pro broadcasting: (N, 1) -> (N, num_points)
    e_b = e[:, np.newaxis]
    p_b = p[:, np.newaxis]

    # Výpočet skalární vzdálenosti r(nu)
    r_array_1 = p_b / (1 + e_b * np.cos(nu_array_1))
    r_array_2 = p_b / (1 + e_b * np.cos(nu_array_2))

    # Přetvarování pro vektorový součin: (N, num_points) -> (N, num_points, 1)
    r_array_1 = r_array_1[:, :, np.newaxis]
    r_array_2 = r_array_2[:, :, np.newaxis]

    # Rozšíření vektorů P_hat, Q_hat: (N, 3) -> (N, 1, 3)
    P_hat_b = P_hat[:, np.newaxis, :]
    Q_hat_b = Q_hat[:, np.newaxis, :]

    # Aplikace vektorového předpisu: r * [cos(nu) * P_hat + sin(nu) * Q_hat]
    # Výsledná pole: (N, num_points, 3)
    r_segments_1 = r_array_1 * (np.cos(nu_array_1)[:, :, np.newaxis] * P_hat_b +
                                np.sin(nu_array_1)[:, :, np.newaxis] * Q_hat_b)

    r_segments_2 = r_array_2 * (np.cos(nu_array_2)[:, :, np.newaxis] * P_hat_b +
                                np.sin(nu_array_2)[:, :, np.newaxis] * Q_hat_b)

    return r_segments_1, r_segments_2


# --- Hlavní funkce pro spuštění výpočtu (Vrací pouze body) ---

def calculate_all_trajectories(R_VECTORS, V_VECTORS, mu, R_sphere, num_points):
    """
    Vypočítá souřadnice všech trajektorií pro oba segmenty plně vektorizovaně.

    Vrací: Tuple (r_segments_1, r_segments_2)
        kde r_segments_1/2 je pole tvaru (N, num_points, 3).
        N = počet vstupních párů (r, v).
    """

    # Kontrola tvaru před spuštěním
    if R_VECTORS.shape != V_VECTORS.shape or R_VECTORS.ndim != 2 or R_VECTORS.shape[1] != 3:
        raise ValueError("R_VECTORS a V_VECTORS musí mít stejný tvar (N, 3).")

    # Vektorizovaný výpočet elementů
    elements = get_vector_elements_vectorized(R_VECTORS, V_VECTORS, mu, R_sphere)

    # Vektorizované generování bodů
    r_segments_1, r_segments_2 = generate_all_trajectory_points(elements, num_points)

    return r_segments_1, r_segments_2


# --- Příklad použití (kde zadáme N=10 párů, abychom viděli 10 výsledků) ---

if __name__ == '__main__':
    # Vstupní data (N=10 párů)
    MU = 3.986004418e14
    R_SPHERE = 20000e3
    NUM_POINTS = 100

    N_TRAJECTORIES = 10

    # Generování 10 náhodných, ale smysluplných R a V vektorů tvaru (10, 3)
    # Zde zajistíme, že R a V mají stejný tvar (10, 3).
    R_VECTORS = np.array([
        [7000e3 + i * 100e3, 0, 0] for i in range(N_TRAJECTORIES)
    ])
    V_VECTORS = np.array([
        [0, 12000 + i * 10, 0] for i in range(N_TRAJECTORIES)
    ])

    # Volání hlavní funkce
    r_seg1, r_seg2 = calculate_all_trajectories(R_VECTORS, V_VECTORS, MU, R_SPHERE, NUM_POINTS)

    # Ověření, že výsledek má správný tvar (10, 100, 3)
    print(f"Výsledek vrátil dvě pole pro {N_TRAJECTORIES} trajektorií.")
    print(f"Tvar r_segments_1 (Před periapsidou): {r_seg1.shape}")
    print(f"Tvar r_segments_2 (Za periapsidou): {r_seg2.shape}")

    # Očekávaný výstup: Tvar r_segments_1/2: (10, 100, 3)