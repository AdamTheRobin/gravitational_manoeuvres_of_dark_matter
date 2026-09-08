import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def get_batch_clipped_trajectories(starts, vels, mu, clip_radius, num_points=100, mode="in_potential"):
    """
    Hromadný výpočet drah ořezaných sférou.

    Vstupy:
    starts -- pole Nx3 (x, y, z)
    vels   -- pole Nx3 (vx, vy, vz)
    mu     -- gravitační parametr
    clip_radius -- poloměr sféry, uvnitř které chceme dráhu

    Vrací:
    list of numpy arrays -- Seznam, kde každá položka je pole bodů dráhy uvnitř koule.
                            Pokud dráha kouli mine, položka je None.
    """

    starts = np.array(starts)
    vels = np.array(vels)

    validity = []

    results = []

    # Iterujeme přes páry (Poloha, Rychlost)
    for i, (r_vec, v_vec) in enumerate(zip(starts, vels)):

        # 1. Velikosti
        r = np.linalg.norm(r_vec)
        v = np.linalg.norm(v_vec)

        # 2. Orbitální parametry
        h_vec = np.cross(r_vec, v_vec)
        h = np.linalg.norm(h_vec)

        if h == 0:  # Pád do centra
            results.append(None);
            continue

        # Excentricita e
        term1 = (v ** 2 - mu / r) * r_vec
        term2 = np.dot(r_vec, v_vec) * v_vec
        e_vec = (term1 - term2) / mu
        e = np.linalg.norm(e_vec)

        if e - 1 < 1e-6:
            validity.append(False)
            results.append([])
        else:
            validity.append(True)
            # Semilatus rectum p
            p = (h ** 2) / mu

            # Periapsida (nejbližší bod)
            rp = p / (1 + e)

            # 3. Test: Protneme vůbec kouli?
            if rp > clip_radius:
                # Dráha celá leží mimo kouli
                results.append(None)
                continue

            # 4. Výpočet úhlového rozsahu uvnitř koule
            # Rovnice: clip_radius = p / (1 + e * cos(nu))
            # cos(nu_lim) = (p / clip_radius - 1) / e

            cos_nu = (p / clip_radius - 1) / e

            # Ošetření pro uzavřené dráhy celé uvnitř sféry
            if cos_nu < -1.0:
                nu_limit = np.pi  # Celá elipsa
            elif cos_nu > 1.0:
                nu_limit = 0.0  # Dotyk (nemělo by nastat díky checku rp > R)
            else:
                nu_limit = np.arccos(cos_nu)

            # 5. Příprava báze pro generování bodů
            if e > 1e-6:
                vec_x = e_vec / e  # Směr k periapsidě
            else:
                vec_x = r_vec / r  # Pro kruh bereme aktuální směr

            vec_z = h_vec / h  # Normála roviny
            vec_y = np.cross(vec_z, vec_x)

            # 6. Generování bodů
            # Rozsah [-nu_limit, +nu_limit] pokryje průlet koulí
            nus = np.linspace(-nu_limit, nu_limit, num_points)

            # Vektorizovaný výpočet bodů
            dists = p / (1 + e * np.cos(nus))

            # Tvar (N, 1) pro broadcasting
            dists = dists[:, np.newaxis]
            nus = nus[:, np.newaxis]

            # Polohy v 3D: r * (cos(nu)*x + sin(nu)*y)
            # shape: (N, 3)
            points = dists * (np.cos(nus) * vec_x + np.sin(nus) * vec_y)

            results.append(points)

    return results, validity

if __name__ == "__main__":

    # --- PŘÍKLAD POUŽITÍ ---

    # 1. Vytvoříme sadu testovacích částic (Vektorový vstup)
    # Všechny startují z pozice X=5, ale v různých výškách Y a s různými rychlostmi
    N = 5
    start_positions = []
    velocities = []

    for k in range(N):
        # Různé startovní výšky
        pos = [5.0, -2.0 + k, 0.5 * k]
        # Všechny střílíme směrem k centru (zhruba)
        vel = [-1.5, -0.2 * k, 0.0]

        start_positions.append(pos)
        velocities.append(vel)

    R_sfera = 3.0
    mu_param = 4.0

    # 2. ZAVOLÁNÍ FUNKCE (Získáme čistá data)
    trajectories = get_batch_clipped_trajectories(start_positions, velocities, mu_param, R_sfera)

    # 3. VYKRESLENÍ
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    colors = plt.cm.jet(np.linspace(0, 1, N))

    # Vykreslení sféry (drátěný model)
    u, v = np.mgrid[0:2 * np.pi:30j, 0:np.pi:15j]
    x_sph = R_sfera * np.cos(u) * np.sin(v)
    y_sph = R_sfera * np.sin(u) * np.sin(v)
    z_sph = R_sfera * np.cos(v)
    ax.plot_wireframe(x_sph, y_sph, z_sph, color="gray", alpha=0.15, label=f'Ořezová sféra R={R_sfera}')

    for i, (traj, start) in enumerate(zip(trajectories, start_positions)):
        c = colors[i]

        # Startovní bod (zdroj)
        ax.scatter(start[0], start[1], start[2], color=c, marker='o', alpha=0.5)

        if traj is not None:
            # Vykreslení jen té části uvnitř koule
            ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], color=c, linewidth=2, label=f'Částice {i + 1}')

            # Vstupní a výstupní bod na sféře
            ax.scatter(traj[0, 0], traj[0, 1], traj[0, 2], color=c, s=40, marker='x')  # Vstup
            ax.scatter(traj[-1, 0], traj[-1, 1], traj[-1, 2], color=c, s=40, marker='x')  # Výstup

            # Čára od startu ke vstupu do sféry (pro vizuální spojení)
            ax.plot([start[0], traj[0, 0]], [start[1], traj[0, 1]], [start[2], traj[0, 2]],
                    color=c, linestyle='--', linewidth=0.5)
        else:
            print(f"Částice {i + 1} minula kouli.")

    ax.scatter([0], [0], [0], color='black', marker='*', s=100, label='Gravitace')
    ax.set_xlabel('X');
    ax.set_ylabel('Y');
    ax.set_zlabel('Z')
    ax.legend()

    # Nastavení měřítka podle startovních bodů
    max_val = np.max(np.abs(start_positions))
    ax.set_xlim([-max_val, max_val])
    ax.set_ylim([-max_val, max_val])
    ax.set_zlim([-max_val, max_val])

    plt.show()