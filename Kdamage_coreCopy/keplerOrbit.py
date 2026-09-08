import numpy as np

def keplerEccentricity(r, v, mu, return_vector=False, atol=1e-15):
    """
    Excentricita dráhy v Keplerově poli (-mu/r) ze stavových vektorů.

    Parametry
    ---------
    r, v : array_like (..., 3)
        Poloha a rychlost.
    mu : float
        Gravitační parametr (GM) > 0.
    return_vector : bool
        True -> vrať i excentricitní vektor e_vec.
    atol : float
        Tolerance pro numerické ořezání záporných nul apod.

    Návrat
    ------
    e : ndarray (...,)
        Excentricita (e=0 kružnice, 0<e<1 elipsa, e=1 parabola, e>1 hyperbola).
    e_vec : ndarray (..., 3)  [jen pokud return_vector=True]
        Laplace-Runge-Lenzův (excentricitní) vektor – ukazuje do periapsidy.
    """
    r = np.asarray(r, float); v = np.asarray(v, float)
    if r.shape[-1] != 3 or v.shape[-1] != 3:
        raise ValueError("r a v musí mít poslední rozměr 3 (…,3).")
    if mu <= 0:
        raise ValueError("mu musí být kladné.")

    rmag = np.linalg.norm(r, axis=-1)
    h = np.cross(r, v)                          # specifický moment hybnosti
    # LRL (excentricitní) vektor:
    e_vec = np.cross(v, h) / mu - r / rmag[..., None]
    # numerické ořezání, aby vyšla např. přesně 0 místo -1e-16 apod.
    e2 = np.sum(e_vec*e_vec, axis=-1)
    e = np.sqrt(np.clip(e2, 0.0, None))
    if return_vector:
        return e, e_vec
    return e