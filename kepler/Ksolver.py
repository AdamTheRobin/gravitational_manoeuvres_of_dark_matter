"""Analytic propagation of dark matter particles in the field of one star.

Outside the star the orbit is a Kepler hyperbola, inside the homogeneous star an
isotropic harmonic oscillator. All functions are vectorised over particles (N, 3).
"""
import numpy as np

import keplerTools

# extended precision for the box-crossing solver (80-bit on x86-64 Linux, float64 on Apple Silicon)
DTYPE = np.longdouble


def will_hit_star_vec(position, velocity, grav_param, R_star):
    """
    Classify particles as hitting the star, missing it, or already leaving it.

    Parameters
    ----------
    position : (N,3) ndarray -- positions
    velocity : (N,3) ndarray -- velocities
    grav_param : float -- gravitational parameter GM
    R_star : float -- stellar radius
    """

    position = np.asarray(position, float)
    velocity = np.asarray(velocity, float)
    distance = np.linalg.norm(position, axis=1)
    speed = np.linalg.norm(velocity, axis=1)
    radial_velocity = np.sum(position * velocity, axis=1) / distance

    # angular momentum
    ang_momentum = np.cross(position, velocity)
    ang_momentum_mag = np.linalg.norm(ang_momentum, axis=1)

    # Laplace-Runge-Lenz vector
    lrl_vec = np.cross(velocity, ang_momentum) - grav_param * position / distance[:, None]
    A_mag = np.linalg.norm(lrl_vec, axis=1)
    eccentricity = A_mag / grav_param

    # specific orbital energy
    eps = 0.5 * speed**2 - grav_param / distance

    # semi-major axis (a) and periapsis distance (r_p)
    parabolic = np.isclose(eccentricity, 1.0, atol=1e-6)
    semi_major = np.empty_like(distance)
    rp = np.empty_like(distance)

    # parabolic orbits
    rp[parabolic] = ang_momentum_mag[parabolic]**2 / (2 * grav_param)
    semi_major[parabolic] = np.inf

    # non-parabolic orbits
    nonpara = ~parabolic
    semi_major[nonpara] = -grav_param / (2 * eps[nonpara])
    rp[nonpara] = semi_major[nonpara] * (1 - eccentricity[nonpara])

    # --- does the orbit enter the star, and is that still ahead of the particle? ---
    crossing = rp < R_star
    willHitStar = (radial_velocity <= 0) & crossing
    escapedStar = (radial_velocity > 0) & crossing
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


def find_star_crossing(position, velocity, R, grav_param, e_tol=1e-8):
    """
    Intersections of hyperbolic orbits (e > 1 + e_tol) with the sphere of radius R, in closed form.
    Returns the intersection with the smaller time, min(dt1, dt2).

    Returns
    -------
    time_min : (N,) chosen time (may be negative), inf if there is none
    position_min : (N, 3) position at that intersection, NaN if there is none
    velocity_min : (N, 3) velocity at that intersection, NaN if there is none
    """
    position = np.asarray(position, float)
    velocity = np.asarray(velocity, float)
    num_particles = position.shape[0]

    # invariants
    distance = np.linalg.norm(position, axis=1)
    ang_momentum = np.cross(position, velocity)
    ang_momentum_mag = np.linalg.norm(ang_momentum, axis=1) + 0.0
    lrl_vec = np.cross(velocity, ang_momentum) - grav_param * position / distance[:, None]
    A_mag = np.linalg.norm(lrl_vec, axis=1) + 0.0

    eccentricity = A_mag / grav_param
    energy = 0.5*np.sum(velocity*velocity, axis=1) - grav_param/distance
    semi_major_signed = -grav_param / (2.0*energy)          # < 0 for a hyperbola
    mean_motion = np.sqrt(grav_param / (-semi_major_signed)**3)
    semi_latus_rectum = (ang_momentum_mag**2)/grav_param

    hyper = eccentricity > (1.0 + e_tol)

    # orbital-plane basis: e_hat (to periapsis), perp_hat
    eccentricity_hat = np.divide(lrl_vec, A_mag[:, None], out=np.zeros_like(lrl_vec), where=A_mag[:, None] > 0)
    ang_momentum_hat = np.divide(ang_momentum, ang_momentum_mag[:, None], out=np.zeros_like(ang_momentum),
                                 where=ang_momentum_mag[:, None] > 0)
    perp_hat = np.cross(ang_momentum_hat, eccentricity_hat)

    # initial true anomaly nu0, hyperbolic anomaly H0, mean anomaly M0
    x0 = np.sum(position * eccentricity_hat, axis=1)
    y0 = np.sum(position * perp_hat, axis=1)
    nu0 = np.arctan2(y0, x0)

    fac0 = np.sqrt(np.clip((eccentricity - 1.0)/(eccentricity + 1.0), 0.0, None))
    hyperbolic_anomaly_0 = 2.0 * np.arctanh(np.clip(fac0 * np.tan(nu0/2.0), -0.999999999999, 0.999999999999))
    mean_anomaly_0 = eccentricity * np.sinh(hyperbolic_anomaly_0) - hyperbolic_anomaly_0

    # candidates from r(nu) = p / (1 + e cos nu) = R
    with np.errstate(divide='ignore', invalid='ignore'):
        cos_nu = (semi_latus_rectum / R - 1.0) / eccentricity
    valid_geom = hyper & np.isfinite(cos_nu) & (cos_nu >= -1.0) & (cos_nu <= 1.0)

    # outputs
    time_min = np.full(num_particles, np.inf)
    position_min = np.full((num_particles, 3), np.nan)
    velocity_min = np.full((num_particles, 3), np.nan)
    if not np.any(valid_geom):
        return time_min, position_min, velocity_min

    cos_clamped = np.clip(cos_nu, -1.0, 1.0)
    nu_pair = np.stack([np.arccos(cos_clamped), -np.arccos(cos_clamped)], axis=1)  # (N,2)

    # nu -> H
    fac = np.sqrt(np.clip((eccentricity - 1.0)/(eccentricity + 1.0), 0.0, None))[:, None]   # (N,1)
    tan_half = np.tan(nu_pair/2.0)                                                       # (N,2)
    arg = np.clip(fac * tan_half, -0.999999999999, 0.999999999999)
    hyperbolic_anomaly = 2.0 * np.arctanh(arg)                                           # (N,2)

    # time from the initial point
    mean_anomaly = eccentricity[:, None]*np.sinh(hyperbolic_anomaly) - hyperbolic_anomaly   # (N,2)
    dt_pair = (mean_anomaly - mean_anomaly_0[:, None]) / mean_motion[:, None]              # (N,2)

    # nu from H (for consistency), then r and v
    tanv2 = np.sqrt((eccentricity[:, None] + 1.0)/(eccentricity[:, None] - 1.0)) * np.tanh(hyperbolic_anomaly/2.0)
    nu_ref = 2.0 * np.arctan(tanv2)                                                      # (N,2)
    distance_hit = semi_latus_rectum[:, None] / (1.0 + eccentricity[:, None]*np.cos(nu_ref))   # (N,2)
    vfac = np.sqrt(grav_param / semi_latus_rectum)                                       # (N,)

    cosnu = np.cos(nu_ref)
    sinnu = np.sin(nu_ref)

    position_hits = (distance_hit[..., None] * cosnu[..., None]) * eccentricity_hat[:, None, :] \
        + (distance_hit[..., None] * sinnu[..., None]) * perp_hat[:, None, :]

    velocity_hits = vfac[:, None, None] * (
        (-sinnu[..., None]) * eccentricity_hat[:, None, :]
        + ((eccentricity[:, None] + cosnu)[..., None]) * perp_hat[:, None, :]
    )

    # take the smaller time among the valid roots (invalid roots get +inf so that argmin ignores them)
    rows = np.arange(num_particles)
    dt_for_argmin = np.where(valid_geom[:, None], dt_pair, np.inf)
    idx = np.argmin(dt_for_argmin, axis=1)            # (N,)
    chosen_valid = np.isfinite(dt_for_argmin[rows, idx])

    time_min[chosen_valid] = dt_pair[rows[chosen_valid], idx[chosen_valid]]
    position_min[chosen_valid] = position_hits[rows[chosen_valid], idx[chosen_valid]]
    velocity_min[chosen_valid] = velocity_hits[rows[chosen_valid], idx[chosen_valid]]

    return time_min, position_min, velocity_min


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
    all_times : (N, 12) -- time since periapsis, NaN where there is no intersection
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

    # components of e_hat and perp_hat along the axes (0=x, 1=y, 2=z) -> (N,3)
    eccentricity_comp = eccentricity_hat[:, [0, 1, 2]]
    perp_comp = perp_hat[:, [0, 1, 2]]

    # array layout: axis=3, sign=2, root=2
    # alpha, beta: (N,3)
    alpha = (-semi_major)[:, None] * eccentricity_comp
    beta = (semi_major)[:, None] * np.sqrt(eccentricity**2 - 1)[:, None] * perp_comp

    # gamma: (N,3,2) for the planes +L and -L
    S = np.array([+1.0, -1.0], dtype=DTYPE)  # (2,)
    gamma = S[None, None, :] * box_half_length - (semi_major * eccentricity)[:, None, None] * eccentricity_comp[:, :, None]

    # quadratic in y = exp(H)
    # Delta: (N,3), D: (N,3,2)
    Delta = (alpha - beta) * (alpha + beta)
    D = gamma**2 - Delta[:, :, None]
    sqrtD = np.sqrt(np.maximum(D, 0.0))
    eps = 1e-14
    denom = (alpha + beta)[:, :, None] + eps

    # numerically stable roots
    # y1 = (gamma + sign(gamma)*sqrtD) / (alpha+beta)
    y1 = (gamma + np.sign(gamma) * sqrtD) / denom
    # y2 = (alpha - beta) / (gamma + sign(gamma)*sqrtD)
    y2 = (alpha - beta)[:, :, None] / (gamma + np.sign(gamma) * sqrtD + eps)

    # stack the two roots along the last axis
    y = np.stack([y1, y2], axis=3)  # (N,3,2,2)

    # valid roots: y > 0 and D >= 0
    valid = (y > 0.0) & (D[:, :, :, None] >= 0.0)

    # H, nu, r
    hyperbolic_anomaly = np.full_like(y, np.nan, dtype=DTYPE)  # NaN where invalid
    np.log(y, out=hyperbolic_anomaly, where=valid)            # log only where valid

    # (N,3,2,2)
    eccentricity_b = eccentricity[:, None, None, None]
    mean_motion_b = mean_motion[:, None, None, None]
    semi_latus_rectum_b = semi_latus_rectum[:, None, None, None]

    tanv2 = np.sqrt((eccentricity_b + 1.0) / (eccentricity_b - 1.0)) * np.tanh(hyperbolic_anomaly / 2.0)
    nu = 2.0 * np.arctan(tanv2)
    cosnu = np.cos(nu)
    sinnu = np.sin(nu)
    distance_hit = semi_latus_rectum_b / (1.0 + eccentricity_b * cosnu)  # (N,3,2,2)

    # e_hat, perp_hat broadcast to the last (vector) axis
    eccentricity_dir = eccentricity_hat[:, None, None, None, :]  # (N,1,1,1,3)
    perp_dir = perp_hat[:, None, None, None, :]  # (N,1,1,1,3)

    # positions and velocities
    position_vec = (distance_hit * cosnu)[..., None] * eccentricity_dir + (distance_hit * sinnu)[..., None] * perp_dir
    fac = (grav_param / ang_momentum_mag)[:, None, None, None, None]  # (N,1,1,1,1)
    velocity_vec = fac * ((-sinnu)[..., None] * eccentricity_dir + ((eccentricity_b + cosnu))[..., None] * perp_dir)

    # time since periapsis
    mean_anomaly = keplerTools.mean_anomaly_from_hyperbolic_anomaly(hyperbolic_anomaly, eccentricity_b)
    t_from_peri = mean_anomaly / mean_motion_b  # (N,3,2,2)

    # flatten axis/sign/root -> 12 candidates (invalid candidates stay NaN)
    all_positions = position_vec.reshape(num_particles, 12, 3)
    all_velocities = velocity_vec.reshape(num_particles, 12, 3)
    all_times = t_from_peri.reshape(num_particles, 12)

    return all_positions, all_velocities, all_times


def time_from_periapsis_hyperbolic(position_start, velocity_start, grav_param, tol=1e-13, max_iter=20):
    """
    Time since periapsis t0 of hyperbolic orbits given r0, v0 and mu,
    vectorised over particles (N, 3). Uses a safeguarded Halley iteration (third order).
    """
    position_start = np.asarray(position_start, dtype=DTYPE)
    velocity_start = np.asarray(velocity_start, dtype=DTYPE)
    if position_start.ndim == 1:
        position_start = position_start[None, :]
        velocity_start = velocity_start[None, :]

    distance = np.linalg.norm(position_start, axis=1)

    # orbital elements
    ang_momentum = np.cross(position_start, velocity_start)
    lrl_vec = np.cross(velocity_start, ang_momentum) - grav_param * position_start / distance[:, None]
    evec = lrl_vec / grav_param
    eccentricity = np.linalg.norm(evec, axis=1)

    eps = 0.5 * np.sum(velocity_start**2, axis=1) - grav_param / distance
    semi_major = -grav_param / (2 * eps)
    mean_motion = np.sqrt(grav_param / (-semi_major)**3)
    radial_velocity = np.sum(position_start * velocity_start, axis=1) / distance

    # initial guess for H
    coshH = (distance / (-semi_major) + 1) / eccentricity
    coshH = np.clip(coshH, 1.0, None)
    hyperbolic_anomaly = np.arccosh(coshH)
    hyperbolic_anomaly *= np.sign(radial_velocity)  # H < 0 on the approaching branch

    # Halley iteration
    for _ in range(max_iter):
        f = (-semi_major) * (eccentricity * np.cosh(hyperbolic_anomaly) - 1) - distance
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
    Return (idx, vals) of the smallest element > tol along `axis`.
    NaN/inf and non-positive values are ignored.
    Assumes every row contains at least one element > tol.
    """
    A = np.asarray(A)
    ok = np.isfinite(A) & (A > tol)
    filled = np.where(ok, A, np.inf)           # disqualified entries -> +inf
    idx = filled.argmin(axis=axis)             # index of the smallest positive entry
    vals = np.take_along_axis(A, np.expand_dims(idx, axis=axis), axis=axis).squeeze(axis=axis)
    return idx, vals


def pickTheSolution(position, velocity):
    """First box-face crossing in the future, for states scaled to mu = 1, L = 1.

    Returns (position, velocity, time from now) at that crossing."""
    positions, velocities, times = keplerCrossing(position, velocity, 1., 1.)

    initTime = time_from_periapsis_hyperbolic(position, velocity, 1)
    endTimes = times
    endTimes -= initTime[:, np.newaxis]
    timesIdx, endTimes = argmin_positive(endTimes, tol=0.000001)

    num_particles = len(positions)
    position_result = positions[np.arange(num_particles), timesIdx]
    velocity_result = velocities[np.arange(num_particles), timesIdx]

    return position_result, velocity_result, endTimes


def iho_next_hit(position_start, velocity_start, *, grav_param: float, R: float, tol: float = 1e-12):
    """
    Isotropic harmonic oscillator inside a homogeneous sphere: first positive crossing of ||r|| = R;
    returns time, position and velocity AT THAT CROSSING (physical units).

    Parameters
    ----------
    position_start, velocity_start : array_like (..., 3) -- physical initial position/velocity
    grav_param : float -- GM of the homogeneous sphere (> 0)
    R : float -- sphere radius (> 0)
    tol : float -- tolerance for degenerate cases

    Returns
    -------
    t_hit, position_hit, velocity_hit  (shapes (...,), (...,3), (...,3))
    """
    position_start = np.asarray(position_start, float)
    velocity_start = np.asarray(velocity_start, float)
    if position_start.shape[-1] != 3 or velocity_start.shape[-1] != 3:
        raise ValueError("position_start and velocity_start must have last dimension 3.")
    if not (grav_param > 0 and R > 0):
        raise ValueError("grav_param and R must be positive.")

    # --- scale to R = 1, omega = 1 ---
    omega = np.sqrt(grav_param / (R**3))
    position_start_scaled = position_start / R
    velocity_start_scaled = velocity_start / (R * omega)

    position_sq = np.sum(position_start_scaled*position_start_scaled, axis=-1)
    velocity_sq = np.sum(velocity_start_scaled*velocity_start_scaled, axis=-1)
    s = np.sum(position_start_scaled*velocity_start_scaled, axis=-1)

    # r^2(t) = A + B cos(2t) + C sin(2t) = 1
    A = 0.5*(position_sq + velocity_sq)
    B = 0.5*(position_sq - velocity_sq)
    C = s
    D = np.sqrt(B*B + C*C)
    rhs = 1.0 - A

    t_hit_s = np.empty_like(rhs)

    mask_std = D > tol
    if np.any(mask_std):
        arg = np.clip(rhs[mask_std] / D[mask_std], -1.0, 1.0)
        alpha = np.arccos(arg)                         # in [0, pi]
        phi = np.arctan2(C[mask_std], B[mask_std])    # in (-pi, pi]

        # 2t - phi = +-alpha (mod 2 pi) -> two branches
        t1 = 0.5*(phi + alpha)
        t2 = 0.5*(phi - alpha)

        def _wrap_pos(x, period=np.pi, eps=1e-12):
            x = np.mod(x, period)
            return np.where(x <= eps, period, x)  # (0, pi]

        t1p = _wrap_pos(t1)
        t2p = _wrap_pos(t2)
        t_hit_s[mask_std] = np.minimum(t1p, t2p)

    # degenerate case D ~ 0 (r^2 ~ const)
    mask_deg = ~mask_std
    if np.any(mask_deg):
        near1 = np.isclose(A[mask_deg], 1.0, atol=1e-12, rtol=0.0)
        t_hit_s[mask_deg] = np.where(near1, np.pi, np.nan)

    # scaled state at the crossing time
    ct = np.cos(t_hit_s)[..., None]
    st = np.sin(t_hit_s)[..., None]
    position_hit_scaled = position_start_scaled*ct + velocity_start_scaled*st
    velocity_hit_scaled = -position_start_scaled*st + velocity_start_scaled*ct

    # --- back to physical units ---
    t_hit = t_hit_s / omega
    position_hit = position_hit_scaled * R
    velocity_hit = velocity_hit_scaled * (R * omega)

    return t_hit, position_hit, velocity_hit
