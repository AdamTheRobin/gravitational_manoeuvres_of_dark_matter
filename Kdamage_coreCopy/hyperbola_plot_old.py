import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


# --- Vektorizovaná funkce pro výpočet všech elementů dráhy ---

def get_vector_elements_vectorized(R_VECTORS, V_VECTORS, mu, R_sphere):
    """
    Vektorizovaně vypočítá všechny konstanty dráhy a limity nu.
    """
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


# --- NOVÁ VEKTORIZOVANÁ FUNKCE pro generování všech bodů ---

def generate_all_trajectory_points(elements, num_points):
    """
    Generuje body trajektorie pro všech N drah najednou,
    vrací pole tvaru (N, num_points, 3).
    """
    N = elements['e'].shape[0]
    e, p, P_hat, Q_hat, nu_lim = (elements['e'], elements['p'], elements['P_hat'],
                                  elements['Q_hat'], elements['nu_lim'])

    # Vytvoření pole parametru nu pro obě segmenty (N x num_points)
    # Segment 1: Před periapsidou [-nu_lim, 0]
    nu_start_1 = -nu_lim[:, np.newaxis]
    nu_end_1 = np.zeros((N, 1))
    nu_array_1 = nu_start_1 + (nu_end_1 - nu_start_1) * np.linspace(0, 1, num_points)  # (N, num_points)

    # Segment 2: Za periapsidou [0, nu_lim]
    nu_start_2 = np.zeros((N, 1))
    nu_end_2 = nu_lim[:, np.newaxis]
    nu_array_2 = nu_start_2 + (nu_end_2 - nu_start_2) * np.linspace(0, 1, num_points)  # (N, num_points)

    # Rozšíření elementů pro broadcasting: (N, 1) -> (N, num_points)
    e_b = e[:, np.newaxis]
    p_b = p[:, np.newaxis]

    # 1. Výpočet skalární vzdálenosti r(nu) pro oba segmenty (Vektorizovaně)
    r_array_1 = p_b / (1 + e_b * np.cos(nu_array_1))
    r_array_2 = p_b / (1 + e_b * np.cos(nu_array_2))

    # Přetvarování pro vektorový součin: (N, num_points) -> (N, num_points, 1)
    r_array_1 = r_array_1[:, :, np.newaxis]
    r_array_2 = r_array_2[:, :, np.newaxis]

    # Rozšíření vektorů P_hat, Q_hat: (N, 3) -> (N, 1, 3)
    P_hat_b = P_hat[:, np.newaxis, :]
    Q_hat_b = Q_hat[:, np.newaxis, :]

    # 2. Aplikace vektorového předpisu: r * [cos(nu) * P_hat + sin(nu) * Q_hat]
    # Výsledná pole: (N, num_points, 3)
    r_segments_1 = r_array_1 * (np.cos(nu_array_1)[:, :, np.newaxis] * P_hat_b +
                                np.sin(nu_array_1)[:, :, np.newaxis] * Q_hat_b)

    r_segments_2 = r_array_2 * (np.cos(nu_array_2)[:, :, np.newaxis] * P_hat_b +
                                np.sin(nu_array_2)[:, :, np.newaxis] * Q_hat_b)

    return r_segments_1, r_segments_2


# --- Hlavní spouštěcí funkce (smyčka jen pro vykreslení) ---

def calculate_and_plot_all_trajectories(R_VECTORS, V_VECTORS, mu, R_sphere, num_points, boxSize):
    # Vektorizovaný výpočet elementů (N trajektorií najednou)
    elements = get_vector_elements_vectorized(R_VECTORS, V_VECTORS, mu, R_sphere)
    N = R_VECTORS.shape[0]

    # Vektorizované generování bodů (N trajektorií najednou)
    r_segments_1, r_segments_2 = generate_all_trajectory_points(elements, num_points)

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    scale = 1  # Konverze na km pro lepší vizualizaci

    # Vykreslení centrálního tělesa (Země) pro kontext
    R_EARTH = 6378e3 / scale
    u = np.linspace(0, 2 * np.pi, 50)
    v = np.linspace(0, np.pi, 50)
    x_e = R_EARTH * np.outer(np.cos(u), np.sin(v))
    y_e = R_EARTH * np.outer(np.sin(u), np.sin(v))
    z_e = R_EARTH * np.outer(np.ones(np.size(u)), np.cos(v))
    ax.plot_surface(x_e, y_e, z_e, color='gray', alpha=0.3)

    print("--- Vektorizované výsledky (Všechny smyčky for pro výpočty odstraněny) ---")

    # ITERACE PRO VYKRESLENÍ: Tato smyčka je nutná, aby matplotlib mohl vykreslit
    # N nezávislých čar s různými barvami a popiskami pro každý segment dráhy.

    for i in range(N):
        if not elements['is_hyperbola'][i]:
            print(f"Trajektorie {i + 1}: Není hyperbola (e={elements['e'][i]:.4f}). Přeskočeno.")
            continue

        r_p = R_VECTORS[i]

        # Vykreslení Segmentu 1 (Před periapsidou - ČERVENÁ)
        mask_1 = np.linalg.norm(r_segments_1[i, :, :], axis=-1, ord=np.inf) <= boxSize
        to_plot_1 = r_segments_2[i, mask_1, :]
        ax.plot(to_plot_1[:,0], to_plot_1[:,1], to_plot_1[:,2],
                color='red', linestyle='-', linewidth=2, label='Před periapsidou' if i == 0 else "", alpha=0.7)

        # Vykreslení Segmentu 2 (Za periapsidou - MODRÁ)
        mask_2 = np.linalg.norm(r_segments_2[i, :, :], axis=-1, ord=np.inf) <= boxSize
        to_plot_2 = r_segments_2[i, mask_2, :]
        ax.plot(to_plot_2[:,0], to_plot_2[:,1], to_plot_2[:,2],
                color='blue', linestyle='-', linewidth=2, label='Za periapsidou' if i == 0 else "", alpha=0.7)

        # Vykreslení Bod P (ZELENÁ)
        ax.scatter(r_p[0] / scale, r_p[1] / scale, r_p[2] / scale,
                   color='green', marker='o', s=50, label='Vstupní bod P' if i == 0 else "", zorder=10)

        print(f"Trajektorie {i + 1}: e={elements['e'][i]:.4f}, nu_lim={np.degrees(elements['nu_lim'][i]):.2f}°.")

    # Titulek a popisky
    ax.set_xlabel('X [km]')
    ax.set_ylabel('Y [km]')
    ax.set_zlabel('Z [km]')
    ax.set_title(f'Vektorizované trajektorie (N={N}) v R={R_sphere / scale:.0f} km', fontsize=14)

    # Nastavení rozsahu os
    max_range = np.max(np.abs(R_VECTORS)) / scale * 1.5
    max_range = max(max_range, R_sphere / scale)
    ax.set_xlim([-max_range, max_range])
    ax.set_ylim([-max_range, max_range])
    ax.set_zlim([-max_range, max_range])

    # Legenda
    from matplotlib.lines import Line2D
    custom_lines = [
        Line2D([0], [0], color='red', lw=2),
        Line2D([0], [0], color='blue', lw=2),
        Line2D([0], [0], marker='o', color='green', markerfacecolor='green', markersize=7, linestyle='None')
    ]
    ax.legend(custom_lines, ['Před periapsidou', 'Za periapsidou', 'Vstupní bod P'], loc='upper right')
    ax.set_xscale("asinh")
    ax.set_yscale("asinh")
    ax.set_zscale("asinh")
    plt.show()

if __name__ == "__main__":
    # --- Vstupní konstanty a data ---

    # Gravitační parametr [m^3/s^2].
    MU = 3.986004418e14
    # Poloměr omezující koule R [m]
    R_SPHERE = 20000e3
    # Počet diskrétních bodů pro vykreslení jedné trajektorie
    NUM_POINTS = 100

    # Ukázková data (N=2 trajektorie) ve formátu (N, 3). ZDE VLOŽ SVÁ REÁLNÁ DATA!
    R_VECTORS = np.array([
        [7000e3, 0, 0],
        [0, 0, 10000e3]
    ])
    V_VECTORS = np.array([
        [0, 12000, 0],
        [15000 / np.sqrt(2), 0, 15000 / np.sqrt(2)]
    ])


    # --- Spuštění hlavní funkce ---

    if R_VECTORS.shape[0] != V_VECTORS.shape[0]:
        print("CHYBA: Počet polohových vektorů neodpovídá počtu rychlostních vektorů.")
    else:
        calculate_and_plot_all_trajectories(R_VECTORS, V_VECTORS, MU, R_SPHERE, NUM_POINTS)