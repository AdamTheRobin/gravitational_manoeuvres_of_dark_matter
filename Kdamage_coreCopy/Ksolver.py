import numpy as np
import keplerTools

DTYPE = np.longdouble
def will_hit_star_vec(r, v, mu, R_star, atol=1e-12):
    """
    Vektorizovaně určí, jestli částice narazí do hvězdy, mine ji nebo už z ní letí.

    Parametry
    ----------
    r : (N,3) ndarray  - polohy
    v : (N,3) ndarray  - rychlosti
    mu : float          - gravitační parametr
    R_star : float      - poloměr hvězdy
    atol : float        - tolerance
    """

    r = np.asarray(r, float)
    v = np.asarray(v, float)
    rmag = np.linalg.norm(r, axis=1)
    vmag = np.linalg.norm(v, axis=1)
    v_r = np.sum(r * v, axis=1) / rmag  # radiální rychlost

    # Moment hybnosti
    h = np.cross(r, v)
    hmag = np.linalg.norm(h, axis=1)

    # Laplace-Runge-Lenz
    A = np.cross(v, h) - mu * r / rmag[:, None]
    Amag = np.linalg.norm(A, axis=1)
    eccentricity = Amag / mu

    # Specifická energie
    eps = 0.5 * vmag**2 - mu / rmag

    # Poloosa (a) a pericentrum (r_p)
    parabolic = np.isclose(eccentricity, 1.0, atol=1e-6)
    a = np.empty_like(rmag)
    rp = np.empty_like(rmag)

    # paraboly
    rp[parabolic] = hmag[parabolic]**2 / (2 * mu)
    a[parabolic] = np.inf

    # ostatní
    nonpara = ~parabolic
    a[nonpara] = -mu / (2 * eps[nonpara])
    rp[nonpara] = a[nonpara] * (1 - eccentricity[nonpara])

    # --- logika dopadu ---
    crossing = rp < R_star
    willHitStar = (v_r <= 0) & crossing
    escapedStar = (v_r > 0) & crossing
    missedStar = ~crossing
    percentages = np.sum(crossing)/len(crossing)*100
    # print(f"Crossing {np.sum(crossing)/len(crossing)*100:.2f}%, in future {np.sum(willHitStar)/np.sum(crossing)*100:.2f}%, in past {np.sum(escapedStar)/np.sum(crossing):.2f}%, e.g. {np.sum(escapedStar)} ptc.")
    status = np.full(rmag.shape, "miss", dtype=object)
    status[escapedStar] = "escaped"
    status[willHitStar] = "will_hit"
    straight_line = (eccentricity - 1.) < 1e-6

    return dict(
        status=status,
        willhit=willHitStar,
        escaped=escapedStar,
        crossing=crossing,
        r_p=rp,
        e=eccentricity,
        a=a,
        v_r=v_r,
        straight_line=straight_line
    )


import numpy as np

def find_star_crossing(r, v, R, mu, e_tol=1e-8):
    """
    Hyperbolické (e > 1+e_tol) průsečíky s koulí o poloměru R — bez Newtona.
    Na konci vybere průsečík s numericky menším časem (min(dt1, dt2)).

    Returns
    -------
    t_min : (N,)       vybraný čas (může být záporný), Inf pokud neexistuje
    r_min : (N, 3)     poloha v průsečíku s menším časem, NaN pokud neexistuje
    v_min : (N, 3)     rychlost v průsečíku s menším časem, NaN pokud neexistuje
    """
    r0 = np.asarray(r, float)
    v0 = np.asarray(v, float)
    N  = r0.shape[0]

    # invariants
    rmag = np.linalg.norm(r0, axis=1)
    hvec = np.cross(r0, v0)
    hmag = np.linalg.norm(hvec, axis=1) + 0.0
    Avec = np.cross(v0, hvec) - mu * r0 / rmag[:, None]
    Anorm = np.linalg.norm(Avec, axis=1) + 0.0

    e = Anorm / mu
    energy = 0.5*np.sum(v0*v0, axis=1) - mu/rmag
    a_signed = -mu / (2.0*energy)          # < 0 pro hyperbolu
    n = np.sqrt(mu / (-a_signed)**3)
    p = (hmag**2)/mu

    hyper = e > (1.0 + e_tol)

    # báze ê, q̂
    e_hat = np.divide(Avec, Anorm[:, None], out=np.zeros_like(Avec), where=Anorm[:, None] > 0)
    h_hat = np.divide(hvec, hmag[:, None], out=np.zeros_like(hvec), where=hmag[:, None] > 0)
    q_hat = np.cross(h_hat, e_hat)

    # ν0, H0, M0
    x0 = np.sum(r0 * e_hat, axis=1)
    y0 = np.sum(r0 * q_hat, axis=1)
    nu0 = np.arctan2(y0, x0)

    fac0 = np.sqrt(np.clip((e - 1.0)/(e + 1.0), 0.0, None))
    H0 = 2.0 * np.arctanh(np.clip(fac0 * np.tan(nu0/2.0), -0.999999999999, 0.999999999999))
    M0 = e * np.sinh(H0) - H0

    # kandidáti z r(ν)=p/(1+e cosν)=R
    with np.errstate(divide='ignore', invalid='ignore'):
        cos_nu = (p / R - 1.0) / e
    valid_geom = hyper & np.isfinite(cos_nu) & (cos_nu >= -1.0) & (cos_nu <= 1.0)

    # výstupy
    t_min = np.full(N, np.inf)
    r_min = np.full((N, 3), np.nan)
    v_min = np.full((N, 3), np.nan)
    if not np.any(valid_geom):
        return t_min, r_min, v_min

    cos_clamped = np.clip(cos_nu, -1.0, 1.0)
    nu_pair = np.stack([np.arccos(cos_clamped), -np.arccos(cos_clamped)], axis=1)  # (N,2)

    # ν -> H
    fac = np.sqrt(np.clip((e - 1.0)/(e + 1.0), 0.0, None))[:, None]               # (N,1)
    tan_half = np.tan(nu_pair/2.0)                                                # (N,2)
    arg = np.clip(fac * tan_half, -0.999999999999, 0.999999999999)
    H = 2.0 * np.arctanh(arg)                                                     # (N,2)

    # Δt
    M = e[:, None]*np.sinh(H) - H                                                 # (N,2)
    dt_pair = (M - M0[:, None]) / n[:, None]                                      # (N,2)

    # ν z H pro konzistenci a r, v
    tanv2 = np.sqrt((e[:, None] + 1.0)/(e[:, None] - 1.0)) * np.tanh(H/2.0)
    nu_ref = 2.0 * np.arctan(tanv2)                                               # (N,2)
    rmag_hit = p[:, None] / (1.0 + e[:, None]*np.cos(nu_ref))                     # (N,2)
    vfac = np.sqrt(mu / p)                                                        # (N,)

    cosnu = np.cos(nu_ref)
    sinnu = np.sin(nu_ref)

    r_hits = (rmag_hit[..., None] * cosnu[..., None]) * e_hat[:, None, :] \
           + (rmag_hit[..., None] * sinnu[..., None]) * q_hat[:, None, :]

    v_hits = vfac[:, None, None] * (
               (-sinnu[..., None]) * e_hat[:, None, :]
             + ((e[:, None] + cosnu)[..., None]) * q_hat[:, None, :]
            )

    # vyber numericky menší čas (min), s maskou validity
    rows = np.arange(N)
    # použijeme +inf na nevalidní, aby je argmin ignoroval
    dt_for_argmin = np.where(valid_geom[:, None], dt_pair, np.inf)
    idx = np.argmin(dt_for_argmin, axis=1)            # (N,)
    chosen_valid = np.isfinite(dt_for_argmin[rows, idx])

    t_min[chosen_valid] = dt_pair[rows[chosen_valid], idx[chosen_valid]]
    r_min[chosen_valid] = r_hits[rows[chosen_valid], idx[chosen_valid]]
    v_min[chosen_valid] = v_hits[rows[chosen_valid], idx[chosen_valid]]

    return t_min, r_min, v_min


def keplerCrossing3(r0, v0, mu, L):
    """
    Return all intersections of hyperbolic orbits (e>1)
    with the six planes x,y,z = ±L.

    Returns
    -------
    all_r : (N, M, 3)
        Position vectors at intersections
    all_v : (N, M, 3)
        Velocity vectors at intersections
    all_t : (N, M)
        Times since periapsis (t_minus_tau)
    """
    r0 = np.asarray(r0, float)
    v0 = np.asarray(v0, float)
    N = r0.shape[0]

    # orbital invariants
    rmag = np.linalg.norm(r0, axis=1)
    hvec = np.cross(r0, v0)
    hmag = np.linalg.norm(hvec, axis=1)
    Avec = np.cross(v0, hvec) - mu * r0 / rmag[:, None]
    e = np.linalg.norm(Avec, axis=1) / mu
    assert np.all(e > 1), "Only for hyperbolic orbits (e>1)"

    p_hat = Avec / (mu * e)[:, None]
    h_hat = hvec / hmag[:, None]
    q_hat = np.cross(h_hat, p_hat)

    energy = 0.5 * np.sum(v0 * v0, axis=1) - mu / rmag
    a = -mu / (2 * energy)  # semi-major axis (negative)
    n = np.sqrt(mu / (-a) ** 3)

    # collect results
    all_r, all_v, all_t = [], [], []

    eps = 1e-14
    axes = range(3)  # 0=x, 1=y, 2=z

    for axis in axes:
        p_comp = p_hat[:, axis]
        q_comp = q_hat[:, axis]

        for s in (+1, -1):  # +L and -L
            alpha = -a * p_comp
            beta = a * np.sqrt(e ** 2 - 1.0) * q_comp
            gamma = s * L - a * e * p_comp

            Delta = (alpha - beta) * (alpha + beta)
            D = gamma ** 2 - Delta

            # stable quadratic roots
            y1 = (gamma + np.sign(gamma) * np.sqrt(D)) / (alpha + beta + eps)
            y2 = (alpha - beta) / (gamma + np.sign(gamma) * np.sqrt(D) + eps)

            for y in [y1, y2]:
                valid = y > 0
                if not np.any(valid):
                    continue
                H = np.log(y[valid])

                e_sub = e[valid]
                h_sub = hmag[valid]
                p_sub = (h_sub ** 2) / mu

                # true anomaly
                tanv2 = np.sqrt((e_sub + 1) / (e_sub - 1)) * np.tanh(H / 2)
                nu = 2 * np.arctan(tanv2)
                r = p_sub / (1 + e_sub * np.cos(nu))

                pdir = p_hat[valid]
                qdir = q_hat[valid]

                r_vec = (r * np.cos(nu))[:, None] * pdir + (r * np.sin(nu))[:, None] * qdir
                v_vec = (mu / h_sub)[:, None] * (
                        (-np.sin(nu))[:, None] * pdir + ((e_sub + np.cos(nu)))[:, None] * qdir
                )

                M = e_sub * np.sinh(H) - H
                t_from_peri = M / n[valid]

                # expand to shape (N,3) with NaN for non-valid
                r_all = np.full((N, 3), np.nan)
                v_all = np.full((N, 3), np.nan)
                t_all = np.full(N, np.nan)
                r_all[valid] = r_vec
                v_all[valid] = v_vec
                t_all[valid] = t_from_peri

                all_r.append(r_all)
                all_v.append(v_all)
                all_t.append(t_all)

    # stack over all possible intersections (M ≤ 12)
    all_r = np.stack(all_r, axis=1)
    all_v = np.stack(all_v, axis=1)
    all_t = np.stack(all_t, axis=1)

    return all_r, all_v, all_t

def keplerCrossing2(r0, v0, mu, L):
    r0 = np.asarray(r0, float)
    v0 = np.asarray(v0, float)
    N  = r0.shape[0]

    # invariants
    rmag = np.linalg.norm(r0, axis=1)
    hvec = np.cross(r0, v0)
    hmag = np.linalg.norm(hvec, axis=1)

    # LRL a excentricita
    Avec = np.cross(v0, hvec) - mu * r0 / rmag[:, None]
    e = np.linalg.norm(Avec, axis=1) / mu             # (N,) >1

    # báze v rovině
    p_hat = Avec / (mu * e)[:, None]                  # = Avec/||Avec||
    h_hat = hvec / hmag[:, None]
    q_hat = np.cross(h_hat, p_hat)

    # prvky
    v2 = np.sum(v0*v0, axis=1)
    energy = 0.5*v2 - mu/rmag
    a = -mu/(2*energy)                                 # (N,)  a<0
    n = np.sqrt(mu/((-a)**3))                          # mean motion
    p_par = (hmag**2 / mu)                             # semilatus rectum

    # komponenty p_hat a q_hat -> (N,3)
    p_comp = p_hat[:, [0,1,2]]
    q_comp = q_hat[:, [0,1,2]]

    # --- TVÉ ZNAČKY (beze změny) ---
    S = np.array([+1.0, -1.0], dtype=float)                       # (2,)
    alpha = (-a)[:, None] * p_comp                                # (N,3)
    beta  = (a)[:, None] * np.sqrt(e**2 - 1)[:, None] * q_comp    # (N,3)
    gamma = S[None, None, :] * L - (a * e)[:, None, None] * p_comp[:, :, None]  # (N,3,2)

    # kvadratika v y = exp(H): (alpha+beta) y^2 - 2 gamma y + (alpha - beta) = 0
    Delta = (alpha - beta) * (alpha + beta)            # (N,3)
    D = gamma**2 - Delta[:, :, None]                   # (N,3,2)
    sqrtD = np.sqrt(np.maximum(D, 0.0))

    denom = (alpha + beta)[:, :, None]                 # (N,3,2)
    # bezpečné znaménko; vyhni se sign(0)=0
    sg = np.where(gamma >= 0.0, 1.0, -1.0)

    # stabilní kořeny
    denom_safe = np.where(denom != 0.0, denom, np.nan)
    y1 = (gamma + sg*sqrtD) / denom_safe

    den2 = (gamma + sg*sqrtD)
    den2_safe = np.where(den2 != 0.0, den2, np.nan)
    y2 = (alpha - beta)[:, :, None] / den2_safe

    # sloučit a validita
    y = np.stack([y1, y2], axis=3)                     # (N,3,2,2)
    valid = (y > 0.0) & (D[:, :, :, None] >= 0.0)

    # H = ln y (jen tam, kde valid)
    H = np.full_like(y, np.nan, dtype=float)
    np.log(y, out=H, where=valid)

    # stabilní přes H
    e_b = e[:, None, None, None]
    a_b = a[:, None, None, None]
    n_b = n[:, None, None, None]

    # místo r = p/(1 + e cosν) použij stabilní tvar
    # r = -a (e coshH - 1)
    coshH = 0.5*(y + 1.0/y)
    sinhH = 0.5*(y - 1.0/y)

    r = -a_b * (e_b * coshH - 1.0)

    # z H -> (cosν, sinν) bez ztrát u asymptot:
    denomK = e_b*coshH - 1.0
    cosnu = (coshH - e_b) / denomK
    sinnu = np.sqrt(e_b**2 - 1.0) * sinhH / denomK

    # směry do poslední dimenze
    pdir = p_hat[:, None, None, None, :]
    qdir = q_hat[:, None, None, None, :]

    # polohy a rychlosti
    r_vec = (r * cosnu)[..., None] * pdir + (r * sinnu)[..., None] * qdir

    fac = (mu / hmag)[:, None, None, None, None]
    v_vec = fac * ( (-sinnu)[..., None] * pdir + ((e_b + cosnu))[..., None] * qdir )

    # === ČAS OD PERIAPSIDY (požadavek) ===
    # t = (e*sinhH - H)/n
    M = e_b * sinhH - H
    t_from_peri = M / n_b

    # reshape -> (N,12,•)
    all_r = r_vec.reshape(N, 12, 3)
    all_v = v_vec.reshape(N, 12, 3)
    all_t = t_from_peri.reshape(N, 12)

    return all_r, all_v, all_t

def keplerCrossing(r0, v0, mu, L):
    """
    Return all intersections of hyperbolic orbits (e>1)
    with the six planes x,y,z = ±L, vectorized (no Python loops).

    Parameters
    ----------
    r0 : (N,3)
    v0 : (N,3)
    mu : float
    L : float

    Returns
    -------
    all_r : (N, 12, 3)
    all_v : (N, 12, 3)
    all_t : (N, 12)
    """
    r0 = np.asarray(r0, dtype=DTYPE)
    v0 = np.asarray(v0, dtype=DTYPE)
    N = r0.shape[0]

    # invariants
    rmag = np.linalg.norm(r0, axis=1)
    hvec = np.cross(r0, v0)
    hmag = np.linalg.norm(hvec, axis=1)
    Avec = np.cross(v0, hvec) - mu * r0 / rmag[:, None]
    e = np.linalg.norm(Avec, axis=1) / mu
    p_hat = Avec / (mu * e)[:, None]
    h_hat = hvec / hmag[:, None]
    q_hat = np.cross(h_hat, p_hat)

    energy = 0.5 * np.sum(v0 * v0, axis=1) - mu / rmag
    a = -mu / (2 * energy)  # (N,) negative
    n = np.sqrt(mu / (-a) ** 3)  # (N,)
    p_par = (hmag**2 / mu)  # (N,)

    # komponenty p_hat a q_hat podle os (0=x,1=y,2=z) -> (N,3)
    p_comp = p_hat[:, [0,1,2]]
    q_comp = q_hat[:, [0,1,2]]

    # připravíme dimenze: axis=3, sign=2, root=2
    # alpha,beta: (N,3)
    alpha = (-a)[:, None] * p_comp
    beta  = ( a)[:, None] * np.sqrt(e**2 - 1)[:, None] * q_comp

    # gamma: (N,3,2) pro s = +1,-1
    S = np.array([+1.0, -1.0], dtype=DTYPE)  # (2,)
    gamma = S[None, None, :] * L - (a * e)[:, None, None] * p_comp[:, :, None]

    # kvadratika ve tvaru pro y = exp(H)
    # Delta: (N,3), D: (N,3,2)
    Delta = (alpha - beta) * (alpha + beta)
    D = gamma**2 - Delta[:, :, None]
    sqrtD = np.sqrt(np.maximum(D, 0.0))
    eps = 1e-14
    denom = (alpha + beta)[:, :, None] + eps

    # číselně stabilní kořeny
    # y1 = (gamma + sign(gamma)*sqrtD) / (alpha+beta)
    y1 = (gamma + np.sign(gamma) * sqrtD) / denom
    # y2 = (alpha - beta) / (gamma + sign(gamma)*sqrtD)
    y2 = (alpha - beta)[:, :, None] / (gamma + np.sign(gamma) * sqrtD + eps)

    # stack přes dimenzi "root": ... ,2
    y = np.stack([y1, y2], axis=3)  # (N,3,2,2)

    # validita: y > 0 a D >= 0
    valid = (y > 0.0) & (D[:, :, :, None] >= 0.0)

    # H, nu, r
    H = np.full_like(y, np.nan, dtype=DTYPE)  # předvyplň NaN
    np.log(y, out=H, where=valid)  # zapíšeme jen tam, kde valid

    # (N,3,2,2)
    e_b = e[:, None, None, None]
    n_b = n[:, None, None, None]
    p_b = p_par[:, None, None, None]

    tanv2 = np.sqrt((e_b + 1.0) / (e_b - 1.0)) * np.tanh(H / 2.0)
    nu = 2.0 * np.arctan(tanv2)
    cosnu = np.cos(nu)
    sinnu = np.sin(nu)
    r = p_b / (1.0 + e_b * cosnu)  # (N,3,2,2)

    # směry p_hat, q_hat do poslední vektorové dimenze
    pdir = p_hat[:, None, None, None, :]  # (N,1,1,1,3)
    qdir = q_hat[:, None, None, None, :]  # (N,1,1,1,3)

    # pozice a rychlosti
    r_vec = (r * cosnu)[..., None] * pdir + (r * sinnu)[..., None] * qdir  # (N,3,2,2,3)
    fac = (mu / hmag)[:, None, None, None, None]  # (N,1,1,1,1)
    v_vec = fac * ( (-sinnu)[..., None] * pdir + ((e_b + cosnu))[..., None] * qdir )

    # čas od periapsidy
    M_old = e_b * np.sinh(H) - H
    M = keplerTools.mean_anomaly_from_hyperbolic_anomaly(H, e_b)
    t_from_peri = M / n_b  # (N,3,2,2)
    t_old = M_old / n_b
    deltaT = t_from_peri - t_old

    # zploštění osy/sign/root -> 12
    all_r = r_vec.reshape(N, 12, 3)
    all_v = v_vec.reshape(N, 12, 3)
    all_t = t_from_peri.reshape(N, 12)

    # tam kde y nebylo validní, už je NaN — necháme tak
    return all_r, all_v, all_t


def time_from_periapsis_hyperbolic(r0, v0, mu, tol=1e-13, max_iter=20):
    """
    Vrátí přesný čas od periapsidy (t0) pro hyperbolické dráhy
    dané r0, v0, mu. Vektorová verze pro více částic (N,3).
    Používá stabilizovanou Halleyovu iteraci (3. řád).
    """
    r0 = np.asarray(r0, dtype=DTYPE)
    v0 = np.asarray(v0, dtype=DTYPE)
    if r0.ndim == 1:
        r0 = r0[None, :]
        v0 = v0[None, :]
    N = len(r0)

    rmag = np.linalg.norm(r0, axis=1)
    vmag = np.linalg.norm(v0, axis=1)

    # --- orbitální parametry
    h = np.cross(r0, v0)
    A = np.cross(v0, h) - mu * r0 / rmag[:, None]
    evec = A / mu
    e = np.linalg.norm(evec, axis=1)
    ehat = evec / e[:, None]

    eps = 0.5 * np.sum(v0**2, axis=1) - mu / rmag
    a = -mu / (2 * eps)
    n = np.sqrt(mu / (-a)**3)
    rdot = np.sum(r0 * v0, axis=1) / rmag  # ← správně vektorově

    # --- počáteční H
    coshH = (rmag / (-a) + 1) / e
    coshH = np.clip(coshH, 1.0, None)
    H = np.arccosh(coshH)
    H *= np.sign(rdot)  # záporné H pro přibližující se

    # --- Halley iterace
    for _ in range(max_iter):
        f  = (-a) * (e * np.cosh(H) - 1) - rmag
        f1 = (-a) * e * np.sinh(H)
        f2 = (-a) * e * np.cosh(H)
        dH = (2 * f * f1) / (2 * f1**2 - f * f2 + 1e-30)
        H -= dH
        if np.all(np.abs(dH) < tol):
            break

    t0 = (e * np.sinh(H) - H) / n
    return t0

def argmin_positive(A, axis=1, tol=0.0):
    """
    Vrátí (idx, vals) nejmenšího prvku > tol po zvolené ose.
    NaN/Inf a nekladné hodnoty ignoruje.
    Předpoklad: v každé 12-tici existuje aspoň jeden prvek > tol.
    """
    A = np.asarray(A)
    ok = np.isfinite(A) & (A > tol)
    filled = np.where(ok, A, np.inf)           # nevyhovující → +inf, aby nevyhrály
    idx = filled.argmin(axis=axis)             # index minima mezi kladnými
    vals = np.take_along_axis(A, np.expand_dims(idx, axis=axis), axis=axis).squeeze(axis=axis)
    return idx, vals

import dask
import dask.array as da

import numpy as np
import dask
import dask.array as da

import numpy as np
import dask
import dask.array as da

def daskKeplerCrossing(r0_np, v0_np, mu, L,
                       chunk=100_000,
                       scheduler="threads",
                       compute_now=True):

    r0_da = da.from_array(np.asarray(r0_np, dtype=float), chunks=(chunk, 3))
    v0_da = da.from_array(np.asarray(v0_np, dtype=float), chunks=(chunk, 3))

    # --- lokální obal s opravou logu uvnitř keplerCrossing (pokud ho ještě nemáš) ---
    def _safe_kepler(rblk, vblk, mu_val, L_val):
        R, V, T = keplerCrossing(rblk, vblk, mu_val, L_val)
        return R, V, T

    def _blk_R(rblk, vblk, mu_val, L_val):
        R, V, T = _safe_kepler(rblk, vblk, mu_val, L_val)
        return R  # (n,12,3)

    def _blk_V(rblk, vblk, mu_val, L_val):
        R, V, T = _safe_kepler(rblk, vblk, mu_val, L_val)
        return V  # (n,12,3)

    def _blk_T(rblk, vblk, mu_val, L_val):
        R, V, T = _safe_kepler(rblk, vblk, mu_val, L_val)
        return T  # (n,12)

    # skutečné chunk sizes na ose N (mohou končit kratším blokem)
    n_chunks = r0_da.chunks[0]  # např. (100000, ..., 100)

    # --- POZOR: přidáváme novou osu 1 -> musíme uvést new_axis=[1] ---
    R_da = da.map_blocks(
        _blk_R, r0_da, v0_da,
        dtype=float,
        chunks=(n_chunks, (12,), (3,)),   # (N,12,3): N podle n_chunks, 12 a 3 po jednom bloku
        new_axis=[1],                     # <- klíčové!
        mu_val=mu, L_val=L,
    )

    V_da = da.map_blocks(
        _blk_V, r0_da, v0_da,
        dtype=float,
        chunks=(n_chunks, (12,), (3,)),
        new_axis=[1],
        mu_val=mu, L_val=L,
    )

    # T má tvar (N,12) – zde NEpřidáváme osy (počet dimenzí zůstává 2),
    # jen měníme velikost poslední osy 3 -> 12. Stačí správné chunks:
    T_da = da.map_blocks(
        _blk_T, r0_da, v0_da,
        dtype=float,
        chunks=(n_chunks, (12,)),
        mu_val=mu, L_val=L,
    )

    if compute_now:
        with dask.config.set(scheduler=scheduler):
            all_r, all_v, all_t = da.compute(R_da, V_da, T_da)
        return all_r, all_v, all_t
    else:
        return R_da, V_da, T_da



def pickTheSolution(r,v,mu,L, passers, useDask=True):
    import keplerOrbit
    # eccentricity = keplerOrbit.keplerEccentricity(r,v, 1.)

    if useDask:
        pos, vel, times = daskKeplerCrossing(r, v, 1, 1)
    else:
        pos, vel, times = keplerCrossing(r,v,1.,1.,)

    # comparison = keplerTools.compare_invariants(r,v, pos, vel, mu)

    initTime = time_from_periapsis_hyperbolic(r, v,1)
    endTimes = times
    endTimes -= initTime[:,np.newaxis]
    timesIdx, endTimes = argmin_positive(endTimes, tol=0.000001)

    N = len(pos)
    pos = pos[np.arange(N), timesIdx]
    vel = vel[np.arange(N), timesIdx]

    # comparisonOutput = keplerTools.compare_invariants(r,v, pos, vel, mu)

    return pos, vel, endTimes #, mean_anomaly

import numpy as np

def iho_next_hit(r0, v0, *, mu: float, R: float, tol: float = 1e-12):
    """
    IHO uvnitř homogenní koule: najde nejbližší kladný průsečík s hranicí ||r|| = R
    a vrátí čas, polohu a rychlost v MÍSTĚ PRŮSEČÍKU (vše ve fyzických jednotkách).

    Parametry
    ---------
    r0, v0 : array_like (..., 3)  – fyzická počáteční poloha/rychlost
    mu : float                    – GM homogenní koule (>0)
    R  : float                    – poloměr koule (>0)
    tol : float                   – tolerance pro degenerace

    Návrat
    ------
    t_hit, r_hit, v_hit  (tvar: (...,), (...,3), (...,3))
    """
    r0 = np.asarray(r0, float)
    v0 = np.asarray(v0, float)
    if r0.shape[-1] != 3 or v0.shape[-1] != 3:
        raise ValueError("r0 a v0 musí mít poslední rozměr 3 (…,3).")
    if not (mu > 0 and R > 0):
        raise ValueError("mu a R musí být kladné.")

    # --- škálování dovnitř (R->1, ω->1) ---
    omega = np.sqrt(mu / (R**3))
    r0s = r0 / R
    v0s = v0 / (R * omega)

    # r^2(t) = A + B cos(2t) + C sin(2t) = 1
    r2 = np.sum(r0s*r0s, axis=-1)
    v2 = np.sum(v0s*v0s, axis=-1)
    s  = np.sum(r0s*v0s, axis=-1)

    A = 0.5*(r2 + v2)
    B = 0.5*(r2 - v2)
    C = s
    D = np.sqrt(B*B + C*C)
    rhs = 1.0 - A

    t_hit_s = np.empty_like(rhs)

    mask_std = D > tol
    if np.any(mask_std):
        arg   = np.clip(rhs[mask_std] / D[mask_std], -1.0, 1.0)
        alpha = np.arccos(arg)                         # ∈ [0, π]
        phi   = np.arctan2(C[mask_std], B[mask_std])  # ∈ (-π, π]

        # 2t - phi = ± alpha (mod 2π) -> dvě větve
        t1 = 0.5*(phi + alpha)
        t2 = 0.5*(phi - alpha)

        def _wrap_pos(x, period=np.pi, eps=1e-12):
            x = np.mod(x, period)
            return np.where(x <= eps, period, x)  # (0, π]

        t1p = _wrap_pos(t1)
        t2p = _wrap_pos(t2)
        t_hit_s[mask_std] = np.minimum(t1p, t2p)

    # Degenerace: D ~ 0 (r^2 ~ konst.)
    mask_deg = ~mask_std
    if np.any(mask_deg):
        near1 = np.isclose(A[mask_deg], 1.0, atol=1e-12, rtol=0.0)
        t_hit_s[mask_deg] = np.where(near1, np.pi, np.nan)

    # Stav ve škále v čase zásahu
    ct = np.cos(t_hit_s)[..., None]
    st = np.sin(t_hit_s)[..., None]
    r_hit_s = r0s*ct + v0s*st
    v_hit_s = -r0s*st + v0s*ct

    # --- odškálování ven (fyzika) ---
    t_hit = t_hit_s / omega
    r_hit = r_hit_s * R
    v_hit = v_hit_s * (R * omega)

    return t_hit, r_hit, v_hit

