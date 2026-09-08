import numpy as np

def mean_anomaly_from_hyperbolic_anomaly(H, e_b):
    """
    Stabilní výpočet M = e_b*sinh(H) - H pro libovolně tvarované vstupy.
    H může být např. (N,3,2,2), e_b (N,1,1,1) nebo (N,).
    Nepoužívá žádné maskové indexování, vše přes np.where (broadcast-safe).
    """
    H = np.asarray(H, dtype=np.float64)
    e_b = np.asarray(e_b, dtype=np.float64)
    absH = np.abs(H)

    # základní výraz
    sinhH = np.sinh(np.clip(H, -20, 20))
    M_basic = e_b * sinhH - H

    # malé H: Taylorův rozvoj do H^7
    M_taylor = ((e_b - 1)*H +
                e_b*(H**3)/6 +
                e_b*(H**5)/120 +
                e_b*(H**7)/5040)

    # velké H: exp tvar (vyhne se e^{-H})
    M_large = 0.5 * e_b * np.exp(absH) * np.sign(H) - H

    # kombinace přes np.select (vektorová obdoba if-elif)
    M = np.select(
        [absH < 0.3, absH >= 20],
        [M_taylor, M_large],
        default=M_basic
    )

    return M

import numpy as np

import numpy as np

def compute_kepler_invariants(r_vec, v_vec, mu):
    """Compute orbital invariants (E, h, A, e, a, p) for any shape (...,3)."""
    r_vec = np.asarray(r_vec, dtype=float)
    v_vec = np.asarray(v_vec, dtype=float)
    mu = float(mu)

    if r_vec.shape[-1] != 3 or v_vec.shape[-1] != 3:
        raise ValueError("Poslední dimenze musí být 3 (x,y,z)")
    if r_vec.shape != v_vec.shape:
        raise ValueError(f"Shape mismatch: {r_vec.shape} vs {v_vec.shape}")

    rmag = np.linalg.norm(r_vec, axis=-1)
    vmag = np.linalg.norm(v_vec, axis=-1)
    h_vec = np.cross(r_vec, v_vec)
    h_mag = np.linalg.norm(h_vec, axis=-1)
    E = 0.5 * vmag**2 - mu / rmag
    A_vec = np.cross(v_vec, h_vec) - mu * r_vec / rmag[..., None]
    A_mag = np.linalg.norm(A_vec, axis=-1)
    e = A_mag / mu
    a = -mu / (2 * E)
    p = h_mag**2 / mu

    return dict(E=E, h_vec=h_vec, h_mag=h_mag,
                A_vec=A_vec, A_mag=A_mag,
                e=e, a=a, p=p)


def compare_invariants(r0, v0, r_vec, v_vec, mu):
    """
    Compare invariants between input (r0,v0) and output (r_vec,v_vec).
    Works for r_vec,v_vec shape (N,3) or (N,M,3).
    Returns dict of (N,M) or (N,) arrays.
    """
    r0 = np.asarray(r0, float)
    v0 = np.asarray(v0, float)
    r_vec = np.asarray(r_vec, float)
    v_vec = np.asarray(v_vec, float)
    mu = float(mu)

    # --- vstupní invariance (N,3) ---
    inv0 = compute_kepler_invariants(r0, v0, mu)
    E0 = inv0["E"][:, None]
    h0_vec = inv0["h_vec"][:, None, :]
    h0_mag = inv0["h_mag"][:, None]
    A0_vec = inv0["A_vec"][:, None, :]
    e0 = inv0["e"][:, None]

    # --- výstupní invariance ---
    inv = compute_kepler_invariants(r_vec, v_vec, mu)
    # sjednoť dimenze: (N,M,...) i když M=1
    if inv["E"].ndim == 1:
        for k in inv:
            inv[k] = inv[k][:, None]

    E, h_vec, h_mag = inv["E"], inv["h_vec"], inv["h_mag"]
    A_vec, e = inv["A_vec"], inv["e"]

    # --- rozdíly ---
    ΔE = E - E0
    Δh = h_mag - h0_mag
    Δe = e - e0

    rel_E = np.divide(ΔE, np.abs(E0), out=np.zeros_like(ΔE), where=E0 != 0)
    rel_h = np.divide(Δh, h0_mag, out=np.zeros_like(Δh), where=h0_mag != 0)
    rel_e = np.divide(Δe, e0, out=np.zeros_like(Δe), where=e0 != 0)

    # --- úhly ---
    def angle_between(v1, v2):
        v1n = v1 / np.linalg.norm(v1, axis=-1, keepdims=True)
        v2n = v2 / np.linalg.norm(v2, axis=-1, keepdims=True)
        dot = np.sum(v1n * v2n, axis=-1)
        return np.arccos(np.clip(dot, -1, 1))

    angle_h = angle_between(h0_vec, h_vec)
    angle_A = angle_between(A0_vec, A_vec)

    # odstraň falešnou dimenzi (N,1) → (N,) pro jediný bod
    def squeeze_if_single(x):
        return x[:, 0] if x.shape[1] == 1 else x

    return {
        'ΔE': squeeze_if_single(ΔE),
        'Δh': squeeze_if_single(Δh),
        'Δe': squeeze_if_single(Δe),
        'rel_E': squeeze_if_single(rel_E),
        'rel_h': squeeze_if_single(rel_h),
        'rel_e': squeeze_if_single(rel_e),
        'angle_h': squeeze_if_single(angle_h),
        'angle_A': squeeze_if_single(angle_A),
    }

