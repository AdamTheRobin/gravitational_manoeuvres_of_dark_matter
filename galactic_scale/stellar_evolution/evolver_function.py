"""Population histories N_s(t) of the stellar classes, eq. (2.8) of the paper."""
import numpy as np

import stellar_evolution.sfr as sfr
from stellar_evolution.imf import imf as IMF
from stellar_evolution.stellar_lifetime import lifetime
from evaluation_mode import galactic_time, CACHE
import function_caching.caching as caching

CSFR = sfr.cdf_exponential


def SCHnormed(m, t0, remnants=False):
    """Number density in mass of objects present at time t0 (up to normalisation).

    Stars and brown dwarfs: born between t0 - tau(m) and t0 and still alive.
    Remnants: progenitors born before t0 - tau(m), i.e. already dead; the remnant persists."""
    CSFR_prev = CSFR(t0 - lifetime(m))
    if remnants:
        return IMF(m) * (CSFR_prev - CSFR(0)) * np.heaviside(t0 - lifetime(m), 1)
    CSFR_now = CSFR(t0)
    return IMF(m) * (CSFR_now - CSFR_prev)


def key_pairs(nested: dict) -> list[tuple]:
    """{k1: {k2: value, ...}, ...} -> [(k1, k2), ...]"""
    return [(k1, k2) for k1, inner in nested.items() for k2 in inner]


@caching.cache_function(enabled=lambda: CACHE["stellar_evolution"]["evolve_stellars"])
def evolve_stellars(stellar_dict, t_num: int = 1000, m_num: int = 1000):
    result = {}
    mean_result = {}
    key_tuples = key_pairs(stellar_dict)
    t_vals = np.linspace(0.0, galactic_time, t_num + 1, endpoint=True, dtype=np.float64)
    t_centers = 0.5*(t_vals[:-1] + t_vals[1:])  # cell centres for the integrand
    dt = np.diff(t_vals)

    for evolve_type, stellar_key in key_tuples:
        mass_lower, mass_upper = stellar_dict[evolve_type][stellar_key]
        m_vals = np.linspace(mass_lower, mass_upper, m_num + 1, endpoint=True, dtype=np.float64)
        m_centers = 0.5 * (m_vals[:-1] + m_vals[1:])  # cell centres for the integrand
        dm = np.diff(m_vals)
        M, T = np.meshgrid(m_centers, t_centers, indexing='xy')  # shapes (nt, nm)
        # only WD/NS/BH are remnants (formed by dying); all stars and BD are born and stay alive
        SCH_grid = SCHnormed(M, T, remnants=(evolve_type == "remnants"))  # shape (nt, nm)
        Z = (SCH_grid[-1]*dm).sum()

        SCH_grid /= Z
        time_evolution = SCH_grid @ dm  # N(t)/N(T): integral over m (ends at 1 for the last time)
        mean_count = dt @ SCH_grid @ dm / galactic_time  # SCH_grid is already divided by Z above
        result[stellar_key] = {"time_evolution": time_evolution,
                               "t_centers": t_centers,
                               "mean_count": mean_count,
                               "mass_range": m_vals}
        mean_result[stellar_key] = mean_count
    return result, mean_result
