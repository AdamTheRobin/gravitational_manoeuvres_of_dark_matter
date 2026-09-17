import numpy as np
import keplerTools

DTYPE = np.longdouble
def will_hit_star_vec(position, velocity, grav_param, R_star, atol=1e-12):
    """
    Vektorizovaně určí, jestli částice narazí do hvězdy, mine ji nebo už z ní letí.

    Parametry
    ----------
    position : (N,3) ndarray  - polohy
    velocity : (N,3) ndarray  - rychlosti
    grav_param : float          - gravitační parametr
    R_star : float      - poloměr hvězdy
    atol : float        - tolerance
    """

    position = np.asarray(position, float)
    velocity = np.asarray(velocity, float)
    distance = np.linalg.norm(position, axis=1)
    speed = np.linalg.norm(velocity, axis=1)
    radial_velocity = np.sum(position * velocity, axis=1) / distance  # radiální rychlost

    # Moment hybnosti
    ang_momentum = np.cross(position, velocity)
    ang_momentum_mag = np.linalg.norm(ang_momentum, axis=1)

    # Laplace-Runge-Lenz
    lrl_vec = np.cross(velocity, ang_momentum) - grav_param * position / distance[:, None]
    A_mag = np.linalg.norm(lrl_vec, axis=1)
    eccentricity = A_mag / grav_param

    # Specifická energie
    eps = 0.5 * speed**2 - grav_param / distance

    # Poloosa (a) a pericentrum (r_p)
    parabolic = np.isclose(eccentricity, 1.0, atol=1e-6)
    semi_major = np.empty_like(distance)
    rp = np.empty_like(distance)

    # paraboly
    rp[parabolic] = ang_momentum_mag[parabolic]**2 / (2 * grav_param)
    semi_major[parabolic] = np.inf

    # ostatní
    nonpara = ~parabolic
    semi_major[nonpara] = -grav_param / (2 * eps[nonpara])
    rp[nonpara] = semi_major[nonpara] * (1 - eccentricity[nonpara])

    # --- logika dopadu ---
    crossing = rp < R_star
    willHitStar = (radial_velocity <= 0) & crossing
    escapedStar = (radial_velocity > 0) & crossing
    missedStar = ~crossing
    percentages = np.sum(crossing)/len(crossing)*100
    # print(f"Crossing {np.sum(crossing)/len(crossing)*100:.2f}%, in future {np.sum(willHitStar)/np.sum(crossing)*100:.2f}%, in past {np.sum(escapedStar)/np.sum(crossing):.2f}%, e.g. {np.sum(escapedStar)} ptc.")
    status = np.full(distance.shape, "miss", dtype=object)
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
        a=semi_major,
        v_r=radial_velocity,
        straight_line=straight_line
    )


import numpy as np

def find_star_crossing(position, velocity, R, grav_param, e_tol=1e-8):
    """
    Hyperbolické (e > 1+e_tol) průsečíky s koulí o poloměru R — bez Newtona.
    Na konci vybere průsečík s numericky menším časem (min(dt1, dt2)).

    Returns
    -------
    time_min : (N,)       vybraný čas (může být záporný), Inf pokud neexistuje
    position_min : (N, 3)     poloha v průsečíku s menším časem, NaN pokud neexistuje
    velocity_min : (N, 3)     rychlost v průsečíku s menším časem, NaN pokud neexistuje
    """
    position = np.asarray(position, float)
    velocity = np.asarray(velocity, float)
    num_particles  = position.shape[0]

    # invariants
    distance = np.linalg.norm(position, axis=1)
    ang_momentum = np.cross(position, velocity)
    ang_momentum_mag = np.linalg.norm(ang_momentum, axis=1) + 0.0
    lrl_vec = np.cross(velocity, ang_momentum) - grav_param * position / distance[:, None]
    A_mag = np.linalg.norm(lrl_vec, axis=1) + 0.0

    eccentricity = A_mag / grav_param
    energy = 0.5*np.sum(velocity*velocity, axis=1) - grav_param/distance
    semi_major_signed = -grav_param / (2.0*energy)          # < 0 pro hyperbolu
    mean_motion = np.sqrt(grav_param / (-semi_major_signed)**3)
    semi_latus_rectum = (ang_momentum_mag**2)/grav_param

    hyper = eccentricity > (1.0 + e_tol)

    # báze ê, q̂
    eccentricity_hat = np.divide(lrl_vec, A_mag[:, None], out=np.zeros_like(lrl_vec), where=A_mag[:, None] > 0)
    ang_momentum_hat = np.divide(ang_momentum, ang_momentum_mag[:, None], out=np.zeros_like(ang_momentum), where=ang_momentum_mag[:, None] > 0)
    perp_hat = np.cross(ang_momentum_hat, eccentricity_hat)

    # ν0, H0, M0
    x0 = np.sum(position * eccentricity_hat, axis=1)
    y0 = np.sum(position * perp_hat, axis=1)
    nu0 = np.arctan2(y0, x0)

    fac0 = np.sqrt(np.clip((eccentricity - 1.0)/(eccentricity + 1.0), 0.0, None))
    hyperbolic_anomaly_0 = 2.0 * np.arctanh(np.clip(fac0 * np.tan(nu0/2.0), -0.999999999999, 0.999999999999))
    mean_anomaly_0 = eccentricity * np.sinh(hyperbolic_anomaly_0) - hyperbolic_anomaly_0

    # kandidáti z r(ν)=p/(1+e cosν)=R
    with np.errstate(divide='ignore', invalid='ignore'):
        cos_nu = (semi_latus_rectum / R - 1.0) / eccentricity
    valid_geom = hyper & np.isfinite(cos_nu) & (cos_nu >= -1.0) & (cos_nu <= 1.0)

    # výstupy
    time_min = np.full(num_particles, np.inf)
    position_min = np.full((num_particles, 3), np.nan)
    velocity_min = np.full((num_particles, 3), np.nan)
    if not np.any(valid_geom):
        return time_min, position_min, velocity_min

    cos_clamped = np.clip(cos_nu, -1.0, 1.0)
    nu_pair = np.stack([np.arccos(cos_clamped), -np.arccos(cos_clamped)], axis=1)  # (N,2)

    # ν -> H
    fac = np.sqrt(np.clip((eccentricity - 1.0)/(eccentricity + 1.0), 0.0, None))[:, None]               # (N,1)
    tan_half = np.tan(nu_pair/2.0)                                                # (N,2)
    arg = np.clip(fac * tan_half, -0.999999999999, 0.999999999999)
    hyperbolic_anomaly = 2.0 * np.arctanh(arg)                                    # (N,2)

    # Δt
    mean_anomaly = eccentricity[:, None]*np.sinh(hyperbolic_anomaly) - hyperbolic_anomaly    # (N,2)
    dt_pair = (mean_anomaly - mean_anomaly_0[:, None]) / mean_motion[:, None]               # (N,2)

    # ν z H pro konzistenci a r, v
    tanv2 = np.sqrt((eccentricity[:, None] + 1.0)/(eccentricity[:, None] - 1.0)) * np.tanh(hyperbolic_anomaly/2.0)
    nu_ref = 2.0 * np.arctan(tanv2)                                               # (N,2)
    distance_hit = semi_latus_rectum[:, None] / (1.0 + eccentricity[:, None]*np.cos(nu_ref))                     # (N,2)
    vfac = np.sqrt(grav_param / semi_latus_rectum)                                                # (N,)

    cosnu = np.cos(nu_ref)
    sinnu = np.sin(nu_ref)

    position_hits = (distance_hit[..., None] * cosnu[..., None]) * eccentricity_hat[:, None, :] \
           + (distance_hit[..., None] * sinnu[..., None]) * perp_hat[:, None, :]

    velocity_hits = vfac[:, None, None] * (
               (-sinnu[..., None]) * eccentricity_hat[:, None, :]
             + ((eccentricity[:, None] + cosnu)[..., None]) * perp_hat[:, None, :]
            )

    # vyber numericky menší čas (min), s maskou validity
    rows = np.arange(num_particles)
    # použijeme +inf na nevalidní, aby je argmin ignoroval
    dt_for_argmin = np.where(valid_geom[:, None], dt_pair, np.inf)
    idx = np.argmin(dt_for_argmin, axis=1)            # (N,)
    chosen_valid = np.isfinite(dt_for_argmin[rows, idx])

    time_min[chosen_valid] = dt_pair[rows[chosen_valid], idx[chosen_valid]]
    position_min[chosen_valid] = position_hits[rows[chosen_valid], idx[chosen_valid]]
    velocity_min[chosen_valid] = velocity_hits[rows[chosen_valid], idx[chosen_valid]]

    return time_min, position_min, velocity_min


def keplerCrossing3(position_start, velocity_start, grav_param, box_half_length):
    """
    Return all intersections of hyperbolic orbits (e>1)
    with the six planes x,y,z = ±L.

    Returns
    -------
    all_positions : (N, M, 3)
        Position vectors at intersections
    all_velocities : (N, M, 3)
        Velocity vectors at intersections
    all_times : (N, M)
        Times since periapsis (t_minus_tau)
    """
    position_start = np.asarray(position_start, float)
    velocity_start = np.asarray(velocity_start, float)
    num_particles = position_start.shape[0]

    # orbital invariants
    distance = np.linalg.norm(position_start, axis=1)
    ang_momentum = np.cross(position_start, velocity_start)
    ang_momentum_mag = np.linalg.norm(ang_momentum, axis=1)
    lrl_vec = np.cross(velocity_start, ang_momentum) - grav_param * position_start / distance[:, None]
    eccentricity = np.linalg.norm(lrl_vec, axis=1) / grav_param
    assert np.all(eccentricity > 1), "Only for hyperbolic orbits (e>1)"

    eccentricity_hat = lrl_vec / (grav_param * eccentricity)[:, None]
    ang_momentum_hat = ang_momentum / ang_momentum_mag[:, None]
    perp_hat = np.cross(ang_momentum_hat, eccentricity_hat)

    energy = 0.5 * np.sum(velocity_start * velocity_start, axis=1) - grav_param / distance
    semi_major = -grav_param / (2 * energy)  # semi-major axis (negative)
    mean_motion = np.sqrt(grav_param / (-semi_major) ** 3)

    # collect results
    all_positions, all_velocities, all_times = [], [], []

    eps = 1e-14
    axes = range(3)  # 0=x, 1=y, 2=z

    for axis in axes:
        eccentricity_comp = eccentricity_hat[:, axis]
        perp_comp = perp_hat[:, axis]

        for s in (+1, -1):  # +L and -L
            alpha = -semi_major * eccentricity_comp
            beta = semi_major * np.sqrt(eccentricity ** 2 - 1.0) * perp_comp
            gamma = s * box_half_length - semi_major * eccentricity * eccentricity_comp

            Delta = (alpha - beta) * (alpha + beta)
            D = gamma ** 2 - Delta

            # stable quadratic roots
            y1 = (gamma + np.sign(gamma) * np.sqrt(D)) / (alpha + beta + eps)
            y2 = (alpha - beta) / (gamma + np.sign(gamma) * np.sqrt(D) + eps)

            for y in [y1, y2]:
                valid = y > 0
                if not np.any(valid):
                    continue
                hyperbolic_anomaly = np.log(y[valid])

                eccentricity_sub = eccentricity[valid]
                ang_momentum_mag_sub = ang_momentum_mag[valid]
                semi_latus_rectum_sub = (ang_momentum_mag_sub ** 2) / grav_param

                # true anomaly
                tanv2 = np.sqrt((eccentricity_sub + 1) / (eccentricity_sub - 1)) * np.tanh(hyperbolic_anomaly / 2)
                nu = 2 * np.arctan(tanv2)
                distance_hit = semi_latus_rectum_sub / (1 + eccentricity_sub * np.cos(nu))

                eccentricity_dir = eccentricity_hat[valid]
                perp_dir = perp_hat[valid]

                position_vec = (distance_hit * np.cos(nu))[:, None] * eccentricity_dir + (distance_hit * np.sin(nu))[:, None] * perp_dir
                velocity_vec = (grav_param / ang_momentum_mag_sub)[:, None] * (
                        (-np.sin(nu))[:, None] * eccentricity_dir + ((eccentricity_sub + np.cos(nu)))[:, None] * perp_dir
                )

                mean_anomaly = eccentricity_sub * np.sinh(hyperbolic_anomaly) - hyperbolic_anomaly
                t_from_peri = mean_anomaly / mean_motion[valid]

                # expand to shape (N,3) with NaN for non-valid
                position_all = np.full((num_particles, 3), np.nan)
                velocity_all = np.full((num_particles, 3), np.nan)
                time_all = np.full(num_particles, np.nan)
                position_all[valid] = position_vec
                velocity_all[valid] = velocity_vec
                time_all[valid] = t_from_peri

                all_positions.append(position_all)
                all_velocities.append(velocity_all)
                all_times.append(time_all)

    # stack over all possible intersections (M ≤ 12)
    all_positions = np.stack(all_positions, axis=1)
    all_velocities = np.stack(all_velocities, axis=1)
    all_times = np.stack(all_times, axis=1)

    return all_positions, all_velocities, all_times

def keplerCrossing2(position_start, velocity_start, grav_param, box_half_length):
    position_start = np.asarray(position_start, float)
    velocity_start = np.asarray(velocity_start, float)
    num_particles  = position_start.shape[0]

    # invariants
    distance = np.linalg.norm(position_start, axis=1)
    ang_momentum = np.cross(position_start, velocity_start)
    ang_momentum_mag = np.linalg.norm(ang_momentum, axis=1)

    # LRL a excentricita
    lrl_vec = np.cross(velocity_start, ang_momentum) - grav_param * position_start / distance[:, None]
    eccentricity = np.linalg.norm(lrl_vec, axis=1) / grav_param             # (N,) >1

    # báze v rovině
    eccentricity_hat = lrl_vec / (grav_param * eccentricity)[:, None]                  # = lrl_vec/||lrl_vec||
    ang_momentum_hat = ang_momentum / ang_momentum_mag[:, None]
    perp_hat = np.cross(ang_momentum_hat, eccentricity_hat)

    # prvky
    v2 = np.sum(velocity_start*velocity_start, axis=1)
    energy = 0.5*v2 - grav_param/distance
    semi_major = -grav_param/(2*energy)                                 # (N,)  a<0
    mean_motion = np.sqrt(grav_param/((-semi_major)**3))                # mean motion
    semi_latus_rectum = (ang_momentum_mag**2 / grav_param)              # semilatus rectum

    # komponenty eccentricity_hat a perp_hat -> (N,3)
    eccentricity_comp = eccentricity_hat[:, [0,1,2]]
    perp_comp = perp_hat[:, [0,1,2]]

    # --- TVÉ ZNAČKY (beze změny) ---
    S = np.array([+1.0, -1.0], dtype=float)                       # (2,)
    alpha = (-semi_major)[:, None] * eccentricity_comp                                # (N,3)
    beta  = (semi_major)[:, None] * np.sqrt(eccentricity**2 - 1)[:, None] * perp_comp # (N,3)
    gamma = S[None, None, :] * box_half_length - (semi_major * eccentricity)[:, None, None] * eccentricity_comp[:, :, None]  # (N,3,2)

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
    hyperbolic_anomaly = np.full_like(y, np.nan, dtype=float)
    np.log(y, out=hyperbolic_anomaly, where=valid)

    # stabilní přes H
    eccentricity_b = eccentricity[:, None, None, None]
    semi_major_b = semi_major[:, None, None, None]
    mean_motion_b = mean_motion[:, None, None, None]

    # místo r = p/(1 + e cosν) použij stabilní tvar
    # r = -a (e coshH - 1)
    coshH = 0.5*(y + 1.0/y)
    sinhH = 0.5*(y - 1.0/y)

    distance_hit = -semi_major_b * (eccentricity_b * coshH - 1.0)

    # z H -> (cosν, sinν) bez ztrát u asymptot:
    denomK = eccentricity_b*coshH - 1.0
    cosnu = (coshH - eccentricity_b) / denomK
    sinnu = np.sqrt(eccentricity_b**2 - 1.0) * sinhH / denomK

    # směry do poslední dimenze
    eccentricity_dir = eccentricity_hat[:, None, None, None, :]
    perp_dir = perp_hat[:, None, None, None, :]

    # polohy a rychlosti
    position_vec = (distance_hit * cosnu)[..., None] * eccentricity_dir + (distance_hit * sinnu)[..., None] * perp_dir

    fac = (grav_param / ang_momentum_mag)[:, None, None, None, None]
    velocity_vec = fac * ( (-sinnu)[..., None] * eccentricity_dir + ((eccentricity_b + cosnu))[..., None] * perp_dir )

    # === ČAS OD PERIAPSIDY (požadavek) ===
    # t = (e*sinhH - H)/n
    mean_anomaly = eccentricity_b * sinhH - hyperbolic_anomaly
    t_from_peri = mean_anomaly / mean_motion_b

    # reshape -> (N,12,•)
    all_positions = position_vec.reshape(num_particles, 12, 3)
    all_velocities = velocity_vec.reshape(num_particles, 12, 3)
    all_times = t_from_peri.reshape(num_particles, 12)

    return all_positions, all_velocities, all_times

def keplerCrossing(position_start, velocity_start, grav_param, box_half_length):
    """
    Return all intersections of hyperbolic orbits (e>1)
    with the six planes x,y,z = ±L, vectorized (no Python loops).

    Parameters
    ----------
    position_start : (N,3)
    velocity_start : (N,3)
    grav_param : float
    box_half_length : float

    Returns
    -------
    all_positions : (N, 12, 3)
    all_velocities : (N, 12, 3)
    all_times : (N, 12)
    """
    position_start = np.asarray(position_start, dtype=DTYPE)
    velocity_start = np.asarray(velocity_start, dtype=DTYPE)
    num_particles = position_start.shape[0]

    # invariants
    distance = np.linalg.norm(position_start, axis=1)
    ang_momentum = np.cross(position_start, velocity_start)
    ang_momentum_mag = np.linalg.norm(ang_momentum, axis=1)
    lrl_vec = np.cross(velocity_start, ang_momentum) - grav_param * position_start / distance[:, None]
    eccentricity = np.linalg.norm(lrl_vec, axis=1) / grav_param
    eccentricity_hat = lrl_vec / (grav_param * eccentricity)[:, None]
    ang_momentum_hat = ang_momentum / ang_momentum_mag[:, None]
    perp_hat = np.cross(ang_momentum_hat, eccentricity_hat)

    energy = 0.5 * np.sum(velocity_start * velocity_start, axis=1) - grav_param / distance
    semi_major = -grav_param / (2 * energy)  # (N,) negative
    mean_motion = np.sqrt(grav_param / (-semi_major) ** 3)  # (N,)
    semi_latus_rectum = (ang_momentum_mag**2 / grav_param)  # (N,)

    # komponenty eccentricity_hat a perp_hat podle os (0=x,1=y,2=z) -> (N,3)
    eccentricity_comp = eccentricity_hat[:, [0,1,2]]
    perp_comp = perp_hat[:, [0,1,2]]

    # připravíme dimenze: axis=3, sign=2, root=2
    # alpha,beta: (N,3)
    alpha = (-semi_major)[:, None] * eccentricity_comp
    beta  = ( semi_major)[:, None] * np.sqrt(eccentricity**2 - 1)[:, None] * perp_comp

    # gamma: (N,3,2) pro s = +1,-1
    S = np.array([+1.0, -1.0], dtype=DTYPE)  # (2,)
    gamma = S[None, None, :] * box_half_length - (semi_major * eccentricity)[:, None, None] * eccentricity_comp[:, :, None]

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
    hyperbolic_anomaly = np.full_like(y, np.nan, dtype=DTYPE)  # předvyplň NaN
    np.log(y, out=hyperbolic_anomaly, where=valid)  # zapíšeme jen tam, kde valid

    # (N,3,2,2)
    eccentricity_b = eccentricity[:, None, None, None]
    mean_motion_b = mean_motion[:, None, None, None]
    semi_latus_rectum_b = semi_latus_rectum[:, None, None, None]

    tanv2 = np.sqrt((eccentricity_b + 1.0) / (eccentricity_b - 1.0)) * np.tanh(hyperbolic_anomaly / 2.0)
    nu = 2.0 * np.arctan(tanv2)
    cosnu = np.cos(nu)
    sinnu = np.sin(nu)
    distance_hit = semi_latus_rectum_b / (1.0 + eccentricity_b * cosnu)  # (N,3,2,2)

    # směry eccentricity_hat, perp_hat do poslední vektorové dimenze
    eccentricity_dir = eccentricity_hat[:, None, None, None, :]  # (N,1,1,1,3)
    perp_dir = perp_hat[:, None, None, None, :]  # (N,1,1,1,3)

    # pozice a rychlosti
    position_vec = (distance_hit * cosnu)[..., None] * eccentricity_dir + (distance_hit * sinnu)[..., None] * perp_dir  # (N,3,2,2,3)
    fac = (grav_param / ang_momentum_mag)[:, None, None, None, None]  # (N,1,1,1,1)
    velocity_vec = fac * ( (-sinnu)[..., None] * eccentricity_dir + ((eccentricity_b + cosnu))[..., None] * perp_dir )

    # čas od periapsidy
    mean_anomaly_old = eccentricity_b * np.sinh(hyperbolic_anomaly) - hyperbolic_anomaly
    mean_anomaly = keplerTools.mean_anomaly_from_hyperbolic_anomaly(hyperbolic_anomaly, eccentricity_b)
    t_from_peri = mean_anomaly / mean_motion_b  # (N,3,2,2)
    t_old = mean_anomaly_old / mean_motion_b
    deltaT = t_from_peri - t_old

    # zploštění osy/sign/root -> 12
    all_positions = position_vec.reshape(num_particles, 12, 3)
    all_velocities = velocity_vec.reshape(num_particles, 12, 3)
    all_times = t_from_peri.reshape(num_particles, 12)

    # tam kde y nebylo validní, už je NaN — necháme tak
    return all_positions, all_velocities, all_times


def time_from_periapsis_hyperbolic(position_start, velocity_start, grav_param, tol=1e-13, max_iter=20):
    """
    Vrátí přesný čas od periapsidy (t0) pro hyperbolické dráhy
    dané r0, v0, mu. Vektorová verze pro více částic (N,3).
    Používá stabilizovanou Halleyovu iteraci (3. řád).
    """
    position_start = np.asarray(position_start, dtype=DTYPE)
    velocity_start = np.asarray(velocity_start, dtype=DTYPE)
    if position_start.ndim == 1:
        position_start = position_start[None, :]
        velocity_start = velocity_start[None, :]
    num_particles = len(position_start)

    distance = np.linalg.norm(position_start, axis=1)
    speed = np.linalg.norm(velocity_start, axis=1)

    # --- orbitální parametry
    ang_momentum = np.cross(position_start, velocity_start)
    lrl_vec = np.cross(velocity_start, ang_momentum) - grav_param * position_start / distance[:, None]
    evec = lrl_vec / grav_param
    eccentricity = np.linalg.norm(evec, axis=1)
    eccentricity_hat = evec / eccentricity[:, None]

    eps = 0.5 * np.sum(velocity_start**2, axis=1) - grav_param / distance
    semi_major = -grav_param / (2 * eps)
    mean_motion = np.sqrt(grav_param / (-semi_major)**3)
    radial_velocity = np.sum(position_start * velocity_start, axis=1) / distance  # ← správně vektorově

    # --- počáteční H
    coshH = (distance / (-semi_major) + 1) / eccentricity
    coshH = np.clip(coshH, 1.0, None)
    hyperbolic_anomaly = np.arccosh(coshH)
    hyperbolic_anomaly *= np.sign(radial_velocity)  # záporné H pro přibližující se

    # --- Halley iterace
    for _ in range(max_iter):
        f  = (-semi_major) * (eccentricity * np.cosh(hyperbolic_anomaly) - 1) - distance
        f1 = (-semi_major) * eccentricity * np.sinh(hyperbolic_anomaly)
        f2 = (-semi_major) * eccentricity * np.cosh(hyperbolic_anomaly)
        dH = (2 * f * f1) / (2 * f1**2 - f * f2 + 1e-30)
        hyperbolic_anomaly -= dH
        if np.all(np.abs(dH) < tol):
            break

    t0 = (eccentricity * np.sinh(hyperbolic_anomaly) - hyperbolic_anomaly) / mean_motion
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


def daskKeplerCrossing(position_start_np, velocity_start_np, grav_param, box_half_length,
                       chunk=100_000,
                       scheduler="threads",
                       compute_now=True):
    import dask
    import dask.array as da

    position_start_da = da.from_array(np.asarray(position_start_np, dtype=float), chunks=(chunk, 3))
    velocity_start_da = da.from_array(np.asarray(velocity_start_np, dtype=float), chunks=(chunk, 3))

    # --- lokální obal s opravou logu uvnitř keplerCrossing (pokud ho ještě nemáš) ---
    def _safe_kepler(position_block, velocity_block, grav_param_val, box_half_length_val):
        positions, velocities, times = keplerCrossing(position_block, velocity_block, grav_param_val, box_half_length_val)
        return positions, velocities, times

    def _blk_positions(position_block, velocity_block, grav_param_val, box_half_length_val):
        positions, velocities, times = _safe_kepler(position_block, velocity_block, grav_param_val, box_half_length_val)
        return positions  # (n,12,3)

    def _blk_velocities(position_block, velocity_block, grav_param_val, box_half_length_val):
        positions, velocities, times = _safe_kepler(position_block, velocity_block, grav_param_val, box_half_length_val)
        return velocities  # (n,12,3)

    def _blk_times(position_block, velocity_block, grav_param_val, box_half_length_val):
        positions, velocities, times = _safe_kepler(position_block, velocity_block, grav_param_val, box_half_length_val)
        return times  # (n,12)

    # skutečné chunk sizes na ose N (mohou končit kratším blokem)
    n_chunks = position_start_da.chunks[0]  # např. (100000, ..., 100)

    # --- POZOR: přidáváme novou osu 1 -> musíme uvést new_axis=[1] ---
    positions_da = da.map_blocks(
        _blk_positions, position_start_da, velocity_start_da,
        dtype=float,
        chunks=(n_chunks, (12,), (3,)),   # (N,12,3): N podle n_chunks, 12 a 3 po jednom bloku
        new_axis=[1],                     # <- klíčové!
        grav_param_val=grav_param, box_half_length_val=box_half_length,
    )

    velocities_da = da.map_blocks(
        _blk_velocities, position_start_da, velocity_start_da,
        dtype=float,
        chunks=(n_chunks, (12,), (3,)),
        new_axis=[1],
        grav_param_val=grav_param, box_half_length_val=box_half_length,
    )

    # T má tvar (N,12) – zde NEpřidáváme osy (počet dimenzí zůstává 2),
    # jen měníme velikost poslední osy 3 -> 12. Stačí správné chunks:
    times_da = da.map_blocks(
        _blk_times, position_start_da, velocity_start_da,
        dtype=float,
        chunks=(n_chunks, (12,)),
        grav_param_val=grav_param, box_half_length_val=box_half_length,
    )

    if compute_now:
        with dask.config.set(scheduler=scheduler):
            all_positions, all_velocities, all_times = da.compute(positions_da, velocities_da, times_da)
        return all_positions, all_velocities, all_times
    else:
        return positions_da, velocities_da, times_da



def pickTheSolution(position, velocity, grav_param, box_half_length, passers, useDask=False):
    # eccentricity = keplerOrbit.keplerEccentricity(position, velocity, 1.)

    if useDask:
        positions, velocities, times = daskKeplerCrossing(position, velocity, 1, 1)
    else:
        positions, velocities, times = keplerCrossing(position, velocity, 1., 1.,)

    # comparison = keplerTools.compare_invariants(position, velocity, position_result, velocity_result, grav_param)

    initTime = time_from_periapsis_hyperbolic(position, velocity, 1)
    endTimes = times
    endTimes -= initTime[:,np.newaxis]
    timesIdx, endTimes = argmin_positive(endTimes, tol=0.000001)

    num_particles = len(positions)
    position_result = positions[np.arange(num_particles), timesIdx]
    velocity_result = velocities[np.arange(num_particles), timesIdx]

    # comparisonOutput = keplerTools.compare_invariants(position, velocity, position_result, velocity_result, grav_param)

    return position_result, velocity_result, endTimes #, mean_anomaly

import numpy as np

def iho_next_hit(position_start, velocity_start, *, grav_param: float, R: float, tol: float = 1e-12):
    """
    IHO uvnitř homogenní koule: najde nejbližší kladný průsečík s hranicí ||r|| = R
    a vrátí čas, polohu a rychlost v MÍSTĚ PRŮSEČÍKU (vše ve fyzických jednotkách).

    Parametry
    ---------
    position_start, velocity_start : array_like (..., 3)  – fyzická počáteční poloha/rychlost
    grav_param : float             – GM homogenní koule (>0)
    R  : float                     – poloměr koule (>0)
    tol : float                    – tolerance pro degenerace

    Návrat
    ------
    t_hit, position_hit, velocity_hit  (tvar: (...,), (...,3), (...,3))
    """
    position_start = np.asarray(position_start, float)
    velocity_start = np.asarray(velocity_start, float)
    if position_start.shape[-1] != 3 or velocity_start.shape[-1] != 3:
        raise ValueError("position_start a velocity_start musí mít poslední rozměr 3 (…,3).")
    if not (grav_param > 0 and R > 0):
        raise ValueError("grav_param a R musí být kladné.")

    # --- škálování dovnitř (R->1, ω->1) ---
    omega = np.sqrt(grav_param / (R**3))
    position_start_scaled = position_start / R
    velocity_start_scaled = velocity_start / (R * omega)

    # r^2(t) = A + B cos(2t) + C sin(2t) = 1
    position_sq = np.sum(position_start_scaled*position_start_scaled, axis=-1)
    velocity_sq = np.sum(velocity_start_scaled*velocity_start_scaled, axis=-1)
    s  = np.sum(position_start_scaled*velocity_start_scaled, axis=-1)

    # r^2(t) = A + B cos(2t) + C sin(2t) = 1
    A = 0.5*(position_sq + velocity_sq)
    B = 0.5*(position_sq - velocity_sq)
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
    position_hit_scaled = position_start_scaled*ct + velocity_start_scaled*st
    velocity_hit_scaled = -position_start_scaled*st + velocity_start_scaled*ct

    # --- odškálování ven (fyzika) ---
    t_hit = t_hit_s / omega
    position_hit = position_hit_scaled * R
    velocity_hit = velocity_hit_scaled * (R * omega)

    return t_hit, position_hit, velocity_hit
