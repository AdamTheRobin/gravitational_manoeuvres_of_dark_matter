import numpy as np


def scaleState(r, v, t=None, *, mode: str, L: float, mu: float):
    """
    Scale the state (r, v[, t]) of the Kepler problem r'' = -mu r / |r|^3
    to and from units with length L and mu' = 1.

    Parameters
    ----------
    r, v : ndarray (..., 3)
    t : None or ndarray/scalar (...,) -- time(s)
    mode : "to"   => physical -> scaled (r_s, v_s, t_s)
           "from" => scaled -> physical (r, v, t)
    L : length scale > 0
    mu : physical gravitational parameter > 0

    Returns
    -------
    (r_out, v_out, t_out)
    """
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)
    mode = mode.lower()
    if mode not in {"to", "from"}:
        raise ValueError("mode must be 'to' or 'from'.")
    if mu is None or mu <= 0:
        raise ValueError("mu must be positive.")

    # time and velocity scales
    T = L*np.sqrt(L / mu)
    V = np.sqrt(mu / L)

    if mode == "to":
        r_out = r / L
        v_out = v / V
        t_out = None if t is None else (np.asarray(t, float) / T)
    else:
        r_out = r * L
        v_out = v * V
        t_out = None if t is None else (np.asarray(t, float) * T)

    return r_out, v_out, t_out
