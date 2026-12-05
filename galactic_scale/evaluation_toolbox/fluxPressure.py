import numpy as np


def flux_pressure(V, U=200):
    """
    Particle flux per unit density through the six faces of a cube (sum of |u_x|+|u_y|+|u_z|,
    averaged over directions) for an isotropic beam of Galactic speed V seen from a star moving
    with speed U. Vectorised: U and V may be scalars or NumPy arrays.
    """
    U = np.asarray(U)
    V = np.asarray(V)

    # avoid division by zero at V = 0 (that branch is discarded below)
    V_safe = np.where(V == 0, 1.0, V)

    # |U| < V:  V + (V^2 + U^2) / (2V)
    subsonic_flux = V_safe + (V_safe ** 2 + U ** 2) / (2 * V_safe)

    # |U| >= V: V + |U|
    supersonic_flux = V + np.abs(U)

    flux = np.where(np.abs(U) < V, subsonic_flux, supersonic_flux)

    # V < 0 is unphysical -> zero flux
    final_flux = np.where(V < 0, 0.0, flux)

    return final_flux


if __name__ == "__main__":
    # Checks against the closed forms:
    #   U < V :  V + (V^2 + U^2) / (2V)      U >= V :  V + U
    print(flux_pressure(V=np.array([100.0, 200.0, 300.0]), U=200.0))
    # expected: [300.         400.         516.66666667]

    import matplotlib.pyplot as plt
    V_array = np.linspace(1, 544, 544)
    U_array = [0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500]
    colors = plt.cm.viridis(np.linspace(0, 1, len(U_array)))
    fig, ax = plt.subplots()
    for u, c in zip(U_array, colors):
        ax.plot(V_array, flux_pressure(V=V_array, U=u), color=c, label=f"U = {u} km/s")
        ax.scatter(u, flux_pressure(V=u, U=u), color=c, s=50)
    ax.set_xlabel("V [km/s]")
    ax.set_ylabel("flux factor [km/s]")
    ax.legend()
    plt.show()
