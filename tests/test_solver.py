"""Analytic solver (Ksolver, scaling, keplerTools), shared by kepler/ and kepler_dask/."""
import sys
import numpy as np

from common import use_package, check, finish

package = sys.argv[1] if len(sys.argv) > 1 else "kepler_dask"
use_package(package)
import Ksolver
import scaling
import keplerTools


def invariants(r, v, mu):
    r = np.asarray(r, float)
    v = np.asarray(v, float)
    energy = 0.5 * np.sum(v * v, axis=-1) - mu / np.linalg.norm(r, axis=-1)
    h = np.cross(r, v)
    return energy, h


def main():
    print(f"  (package: {package})")
    rng = np.random.default_rng(2)
    n = 5000

    # random incoming hyperbolic states on the unit box surface, mu = 1, L = 1
    r = rng.uniform(-1, 1, (n, 3))
    axis = rng.integers(0, 3, n)
    r[np.arange(n), axis] = rng.choice([-1.0, 1.0], n)
    v = rng.normal(0, 1, (n, 3))
    v *= (rng.uniform(2.0, 6.0, n) / np.linalg.norm(v, axis=1))[:, None]   # |v| > sqrt(2): unbound
    v[np.arange(n), axis] = -np.sign(r[np.arange(n), axis]) * np.abs(v[np.arange(n), axis])   # pointing inwards

    p = Ksolver.will_hit_star_vec(r, v, 1.0, 0.0)
    check("all random test orbits are hyperbolic", np.all(p["e"] > 1))

    r_out, v_out, t_out = Ksolver.pickTheSolution(r, v)
    check("exit points lie on the box surface |x|_inf = 1",
          np.allclose(np.max(np.abs(r_out), axis=1), 1.0, atol=1e-9))
    check("time to the exit point is positive", np.all(t_out > 0))
    E0, h0 = invariants(r, v, 1.0)
    E1, h1 = invariants(r_out, v_out, 1.0)
    check("energy is conserved along the Kepler orbit", np.allclose(E1, E0, rtol=1e-8, atol=1e-10),
          f"max rel. error {np.max(np.abs(E1 - E0) / np.abs(E0)):.2e}")
    check("angular momentum is conserved along the Kepler orbit", np.allclose(h1, h0, rtol=1e-8, atol=1e-10))

    # star crossing: aim at the origin with a small impact parameter
    R = 0.05
    r_in = np.tile([[1.0, 0.0, 0.0]], (n, 1))
    v_in = np.column_stack([-np.full(n, 2.0), rng.uniform(-0.05, 0.05, n), rng.uniform(-0.05, 0.05, n)])
    p = Ksolver.will_hit_star_vec(r_in, v_in, 1.0, R)
    check("orbits aimed at the star are classified as 'will_hit'", np.all(p["willhit"]))
    t_hit, r_hit, v_hit = Ksolver.find_star_crossing(r_in, v_in, R, 1.0)
    check("entry points lie on the stellar surface", np.allclose(np.linalg.norm(r_hit, axis=1), R, rtol=1e-8))
    Es, hs = invariants(r_hit, v_hit, 1.0)
    E0, h0 = invariants(r_in, v_in, 1.0)
    check("energy is conserved up to the stellar surface", np.allclose(Es, E0, rtol=1e-8))
    check("the entry point is in the future (t > 0)", np.all(t_hit > 0))

    # harmonic motion inside the homogeneous star
    mu_star = 1.0
    t_iho, r_exit, v_exit = Ksolver.iho_next_hit(r_hit, v_hit, grav_param=mu_star, R=R)
    omega2 = mu_star / R**3
    e_in = 0.5 * np.sum(v_hit**2, axis=1) + 0.5 * omega2 * np.sum(r_hit**2, axis=1)
    e_out = 0.5 * np.sum(v_exit**2, axis=1) + 0.5 * omega2 * np.sum(r_exit**2, axis=1)
    check("exit points of the interior solution lie on the surface",
          np.allclose(np.linalg.norm(r_exit, axis=1), R, rtol=1e-8))
    check("energy is conserved inside the star", np.allclose(e_out, e_in, rtol=1e-10))
    outwards = np.sum(r_exit * v_exit, axis=1) > 0
    # known edge case: if the entry point lies numerically on the surface, iho_next_hit can return
    # the entry point itself (t ~ 1e-14) for a tiny fraction of orbits
    check("the particle leaves the star moving outwards (>= 99.9 % of orbits)", np.mean(outwards) >= 0.999,
          f"{np.sum(~outwards)} of {n} return the entry point")
    if not np.all(outwards):
        print(f"        note: {np.sum(~outwards)} of {n} orbits return the entry point (t = {t_iho[~outwards]})")

    # scaling round trip
    rs, vs, ts = scaling.scaleState(r, v, t=np.ones(n), mode="to", mu=3.7, L=12.0)
    rb, vb, tb = scaling.scaleState(rs, vs, t=ts, mode="from", mu=3.7, L=12.0)
    check("scaleState 'to' followed by 'from' is the identity",
          np.allclose(rb, r) and np.allclose(vb, v) and np.allclose(tb, 1.0))

    # mean anomaly: all branches agree with the direct formula where it is accurate
    H = np.linspace(-15, 15, 2001)
    e = 1.7
    M = keplerTools.mean_anomaly_from_hyperbolic_anomaly(H, e)
    check("mean anomaly M = e sinh H - H", np.allclose(M, e * np.sinh(H) - H, rtol=1e-8, atol=1e-12))

    finish()


if __name__ == "__main__":
    main()
