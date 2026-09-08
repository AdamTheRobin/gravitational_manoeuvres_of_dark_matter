import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def plot_hyperbola_connected_force(r1, v1, r2, mu):
    """
    Vykreslí trajektorii z r1 danou rychlostí v1 a vynutí spojení s r2.
    Vstupem jsou seznamy vektorů (N x 3).
    """

    # 1. Formátování vstupu
    r1 = np.atleast_2d(np.array(r1, dtype=float))
    v1 = np.atleast_2d(np.array(v1, dtype=float))
    r2 = np.atleast_2d(np.array(r2, dtype=float))
    N = len(r1)

    # 2. Výpočet orbitálních prvků
    r1_mag = np.linalg.norm(r1, axis=1, keepdims=True)
    v1_mag = np.linalg.norm(v1, axis=1, keepdims=True)

    h_vec = np.cross(r1, v1, axis=1)
    h_mag = np.linalg.norm(h_vec, axis=1, keepdims=True)

    # Excentricita
    rv_dot = np.sum(r1 * v1, axis=1, keepdims=True)
    term1 = (v1_mag ** 2 - mu / r1_mag) * r1
    term2 = rv_dot * v1
    e_vec = (term1 - term2) / mu
    e_mag = np.linalg.norm(e_vec, axis=1, keepdims=True)

    # Semilatus rectum
    p_vals = h_mag ** 2 / mu

    # 3. Perifokální báze
    p_hat = e_vec / e_mag
    w_hat = h_vec / h_mag
    q_hat = np.cross(w_hat, p_hat, axis=1)

    # 4. Úhly (Pravá anomálie)
    def get_nu(r, p, q):
        x = np.sum(r * p, axis=1)
        y = np.sum(r * q, axis=1)
        return np.arctan2(y, x)

    nu1 = get_nu(r1, p_hat, q_hat)
    nu2 = get_nu(r2, p_hat, q_hat)  # Úhel cílového bodu

    # 5. Logika směru (Unwrap) - aby to šlo nejkratší cestou k cíli
    diff = nu2 - nu1
    # Pokud je rozdíl větší než PI, jdi na druhou stranu
    nu2 = np.where(diff > np.pi, nu2 - 2 * np.pi, nu2)
    nu2 = np.where(diff < -np.pi, nu2 + 2 * np.pi, nu2)

    # 6. Generování bodů a VYNUCENÍ SPOJENÍ
    num_pts = 50  # Počet bodů křivky

    # Vytvoření pole úhlů (N, num_pts)
    t = np.linspace(0, 1, num_pts)
    nus = nu1[:, np.newaxis] + (nu2 - nu1)[:, np.newaxis] * t[np.newaxis, :]

    # Výpočet poloměrů fyzikální dráhy
    radii = p_vals / (1 + e_mag * np.cos(nus))

    # Dočasné souřadnice (N, num_pts, 3)
    # r_vec = radius * (cos(nu)*P + sin(nu)*Q)
    p_exp = p_hat[:, np.newaxis, :]
    q_exp = q_hat[:, np.newaxis, :]

    coords = radii[:, :, np.newaxis] * (np.cos(nus[:, :, np.newaxis]) * p_exp +
                                        np.sin(nus[:, :, np.newaxis]) * q_exp)

    # --- ZDE JE TEN FIX ---
    # Přidáme r2 na konec pole souřadnic pro každou trajektorii.
    # Tím zajistíme, že čára graficky skončí přesně v bodě r2, i když fyzika nesedí.

    # r2 má shape (N, 3) -> reshape na (N, 1, 3)
    r2_expanded = r2[:, np.newaxis, :]

    # Spojíme vypočítanou dráhu a cílový bod
    coords_connected = np.concatenate((coords, r2_expanded), axis=1)

    # 7. Plot
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    colors = plt.cm.jet(np.linspace(0, 1, N))

    for i in range(N):
        # Filtrujeme nesmyslné body (r < 0 u hyperboly)
        # Ale poslední bod (r2) chceme vždy, i kdyby výpočet selhal
        pts = coords_connected[i]

        # Validace jen pro vypočtenou část (poslední bod je natvrdo r2, ten je validní)
        calc_radii = radii[i]
        valid_mask = calc_radii > 0

        # Vezmeme validní vypočtené body + ten poslední přilepený r2
        valid_coords = pts[:-1][valid_mask]
        final_point = pts[-1].reshape(1, 3)

        plot_data = np.vstack((valid_coords, final_point))

        X = plot_data[:, 0]
        Y = plot_data[:, 1]
        Z = plot_data[:, 2]

        ax.plot(X, Y, Z, color=colors[i], label=f'Traj {i}', linewidth=2)

        # Tečky start a cíl
        ax.scatter(r1[i, 0], r1[i, 1], r1[i, 2], color='green', s=50)
        ax.scatter(r2[i, 0], r2[i, 1], r2[i, 2], color='red', marker='x', s=50)

    # Nastavení grafu
    ax.scatter(0, 0, 0, color='black', s=100, label='Centrální těleso')
    ax.set_xlabel('X');
    ax.set_ylabel('Y');
    ax.set_zlabel('Z')

    # Equal aspect ratio
    all_vals = np.vstack((r1, r2))
    max_range = np.max(np.abs(all_vals))
    ax.set_xlim(-max_range, max_range)
    ax.set_ylim(-max_range, max_range)
    ax.set_zlim(-max_range, max_range)

    plt.legend()
    plt.show()


# --- TEST ---
if __name__ == "__main__":
    mu = 398600

    # Příklad 1: Bod R2 je trochu mimo dráhu -> Kód to "dlepí"
    r1 = [7000, 0, 0]
    v1 = [0, 12, 0]
    r2 = [-6000, 15000, 2000]  # Tento bod fyzikálně přesně nesedí na dráhu [7000,0,0]+[0,12,0]

    # Příklad 2: Přesná data
    r1b = [7000, 0, 0]
    v1b = [2, 12, 1]
    r2b = [-8000, 20000, 3000]

    plot_hyperbola_connected_force([r1, r1b], [v1, v1b], [r2, r2b], mu)