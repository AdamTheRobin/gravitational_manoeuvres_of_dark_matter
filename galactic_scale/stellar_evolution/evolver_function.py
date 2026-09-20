import numpy as np

import stellar_evolution.sfr as sfr
from stellar_evolution.imf import imf as IMF
from stellar_evolution.stellar_lifetime import lifetime
from evaluation_mode import galactic_time, CACHE
from stellar_evolution.stellar_masses import stellar_masses
import function_caching.caching as caching
CSFR = lambda t: sfr.CSFR_DICTIONARY["exponential"](t)

def SCHunnormed(m, t0):
    CSFR_now = CSFR(t0)
    CSFR_prev = CSFR(t0-lifetime(m))
    return IMF(m) * (CSFR_now - CSFR_prev)

def SCHnormed(m, t0, xi_integral=1, remnants=False):
    # tau_star = 10.0 * m**(-delta)
    CSFR_prev = CSFR(t0 - lifetime(m))
    if remnants:
        res = IMF(m) * (CSFR_prev-CSFR(0))/xi_integral * np.heaviside(t0-lifetime(m),1)
        return res
    else:
        CSFR_now = CSFR(t0)
        return IMF(m) * (CSFR_now - CSFR_prev) / xi_integral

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
        SCH_grid = SCHnormed(M, T, remnants=(is_remnant := evolve_type == "remnants"), xi_integral=1)  # shape (nt, nm)
        Z = (SCH_grid[-1]*dm).sum()

        SCH_grid /= Z
        time_evolution = SCH_grid @ dm  # N(t)/N(T): integral over m (ends at 1 for the last time)
        mean_count = dt @ SCH_grid @ dm / galactic_time  # SCH_grid is already divided by Z above
        print(stellar_key, "\t", mean_count)
        result[stellar_key] = { "time_evolution" : time_evolution,
                                "t_centers" : t_centers,
                                "mean_count" : mean_count,
                                "mass_range": m_vals }
        mean_result[stellar_key] = mean_count
    return result, mean_result


# Type colours, approximating the "Color" column of thesis Table 3.2
TYPE_COLORS = {
    "O": "#3b82f6", "B": "#5b9cf6", "A": "#8ab4f8", "F": "#fde68a", "G": "#fbbf24",
    "K": "#f59e0b", "M": "#ea580c", "BH": "#4b5563", "NS": "#86efac", "WD": "#d1d5db",
    "BD": "#92400e",
}


def plot_nunit_pie(result):
    """Pie of the mean unit number <N_1> (Nunit) of every evolved stellar type."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb

    keys = list(result)
    nunit = np.array([result[k]["mean_count"] for k in keys])

    fig, ax = plt.subplots(figsize=(7, 7))
    wedges, _ = ax.pie(
        nunit, colors=[TYPE_COLORS[k] for k in keys], startangle=90, counterclock=False,
        wedgeprops={"edgecolor": "white", "linewidth": 1.2},
    )
    for wedge, key, value in zip(wedges, keys, nunit):
        angle = np.deg2rad(0.5 * (wedge.theta1 + wedge.theta2))
        r, g, b = to_rgb(TYPE_COLORS[key])
        text_color = "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.5 else "black"
        ax.text(0.80 * np.cos(angle), 0.80 * np.sin(angle), f"{key}\n{value:.3f}",
                ha="center", va="center", fontsize=10, weight="bold", color=text_color)

    ax.set_title("Mean unit number $\\langle N_1\\rangle$ per stellar type\n(slice = share of the sum over types)")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    result = evolve_stellars(stellar_masses, 10000, 10000)
    plot_nunit_pie(result)
    plt.show()