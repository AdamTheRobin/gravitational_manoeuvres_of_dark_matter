import numpy as np

import numpy as np


def cube_flux_numeric(N, v0, V, L, M, n_points=100000):
    """
    Numerický výpočet toku částic přes všechny stěny krychle.

    Parametry:
        N        : hustota částic
        v0       : rychlost částic (delta-distribuce)
        V        : rychlost boxu podél x
        L        : délka strany krychle
        M        : počet částic pro výpočet času
        n_points : počet bodů pro Monte Carlo integraci úhlů
    Vrací:
        R_tot : celkový tok částic
        t     : čas, za který projde M částic
    """
    A = L ** 2  # plocha jedné stěny

    # --- Monte Carlo vzorkování izotropní sféry ---
    theta = np.arccos(1 - 2 * np.random.rand(n_points))  # 0..pi
    phi = 2 * np.pi * np.random.rand(n_points)  # 0..2pi
    sin_theta = np.sin(theta)

    # x-komponenta rychlosti částic
    vx = v0 * np.cos(theta)

    # --- FRONT stěna (+x) ---
    mask_front = (vx - V) > 0
    R_front = N * A * np.mean((vx[mask_front] - V)) * 2  # vážený Monte Carlo faktor
    # faktor 2 protože Monte Carlo vzorkuje celou sféru, tok přes front je polovina sféry

    # --- BACK stěna (-x) ---
    mask_back = (V - vx) > 0
    R_back = N * A * np.mean((V - vx[mask_back])) * 2

    # --- stěny kolmé na y/z ---
    R_y = N * A * v0 / 2
    R_z = N * A * v0 / 2

    # --- celkový tok ---
    R_tot = R_front + R_back + 2 * R_y + 2 * R_z

    # čas pro M částic
    t = M / R_tot if R_tot > 0 else float('inf')

    return R_tot, t


if __name__ == "__main__":
    L = 5000000
    N = 1000/((2*L)**3)  # částic na m^3
    v0 = 5.0  # m/s
    V = 200.0  # m/s
    M = 101001  # chceme vědět, za jak dlouho projde 10^9 částic

    R, T = cube_flux_numeric(N, v0, V, 2*L, M)
    print(f"Celkový tok: {R:.3e} částic/s")
    print(f"Čas pro průchod {M} částic: {T:.3e} s)")
