"""
DM speed distributions  g(v) = 4π v² f(|v|)
=============================================
Four models, each exposed as:

    centres, probs = histogram_<name>(bin_width, v_esc)

Default parameters are loaded from dm_params.PARAMS and can be overridden
via keyword arguments.

Models
------
tMB       Truncated Maxwell-Boltzmann (standard SHM)
          g(v) ∝ v² exp(-v²/v₀²)                        for v < v_esc

alt       Lisanti / self-consistent SHM  (formerly f226)
          g(v) ∝ v² (exp((v_esc²-v²)/v₀²) - 1)^k        for v < v_esc
          Lisanti et al. 2011, Fairbairn & Schwetz 2009.

tsallis   Tsallis statistical mechanics
          g(v) ∝ v² [1 - (1-q) v²/v₀²]^{1/(1-q)}        for v < v_esc
          Radick et al. 2020 (fiducial).

empirical DM-only (ErisDark) empirical fit
          g(v) ∝ v² exp(-v/v₀) (v_esc²-v²)^p            for v < v_esc
          Radick et al. 2020 §3.3.
"""

import numpy as np
from scipy.integrate import quad

from velocity_distributions.distributions_params import PARAMS
from evaluation_mode import v_max

# ── raw (unnormalised) speed distributions ────────────────────────────────────

def _g_tMB(v, *, v0, v_esc):
    if v >= v_esc or v < 0:
        return 0.0
    return v**2 * np.exp(-(v / v0) ** 2)


def _g_alt(v, *, v0, k, v_esc):
    """Lisanti / self-consistent SHM (formerly f226)."""
    if v >= v_esc or v < 0:
        return 0.0
    arg = np.exp((v_esc**2 - v**2) / v0**2) - 1.0
    if arg <= 0:
        return 0.0
    return v**2 * arg**k


def _g_tsallis(v, *, v0, q, v_esc):
    if v >= v_esc or v < 0:
        return 0.0
    arg = 1.0 - (1.0 - q) * (v / v0) ** 2
    if arg <= 0:
        return 0.0
    return v**2 * arg ** (1.0 / (1.0 - q))


def _g_empirical(v, *, v0, p, v_esc):
    if v >= v_esc or v < 0:
        return 0.0
    return v**2 * np.exp(-v / v0) * (v_esc**2 - v**2) ** p


# ── generic histogram builder ─────────────────────────────────────────────────

def _build_histogram(g_func, bin_width, v_esc):
    """
    Integrate g_func exactly over each bin and return normalised probabilities.

    Parameters
    ----------
    g_func    : callable  v → g(v), already has model params bound
    bin_width : float     bin width [km/s]
    v_esc     : float     escape velocity [km/s]  (hard upper cutoff)

    Returns
    -------
    centres : ndarray  bin centres [km/s]
    probs   : ndarray  probability per bin  (sums to 1)
    """
    edges   = np.arange(0.0, v_esc + bin_width, bin_width)
    centres = 0.5 * (edges[:-1] + edges[1:])
    n       = len(centres)

    norm, _ = quad(g_func, 0.0, v_esc, limit=300)

    probs = np.empty(n)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        hi = min(hi, v_esc)
        val, _ = quad(g_func, lo, hi, limit=100)
        probs[i] = val / norm

    return centres, probs/bin_width


# ── public API ────────────────────────────────────────────────────────────────

def histogram_tMB(bin_width, v_esc, **kwargs):
    """
    Truncated Maxwell-Boltzmann histogram.

    Parameters
    ----------
    bin_width : float   bin width [km/s]
    v_esc     : float   escape velocity [km/s]
    v0        : float   (optional) circular speed [km/s]; default from dm_params

    Returns
    -------
    centres, probs : ndarray, ndarray
    """
    p = {**PARAMS["tMB"], **kwargs}
    g = lambda v: _g_tMB(v, v_esc=v_esc, **p)
    return _build_histogram(g, bin_width, v_esc)


def histogram_alt(bin_width, v_esc, **kwargs):
    """
    Lisanti / self-consistent SHM histogram  (formerly f226).

    Parameters
    ----------
    bin_width : float   bin width [km/s]
    v_esc     : float   escape velocity [km/s]
    v0        : float   (optional) circular speed [km/s]; default from dm_params
    k         : float   (optional) power index;           default from dm_params

    Returns
    -------
    centres, probs : ndarray, ndarray
    """
    p = {**PARAMS["alt"], **kwargs}
    g = lambda v: _g_alt(v, v_esc=v_esc, **p)
    return _build_histogram(g, bin_width, v_esc)


def histogram_tsallis(bin_width, v_esc, **kwargs):
    """
    Tsallis distribution histogram.

    Parameters
    ----------
    bin_width : float   bin width [km/s]
    v_esc     : float   escape velocity [km/s]
    v0        : float   (optional) circular speed [km/s]; default from dm_params
    q         : float   (optional) entropic index;        default from dm_params

    Returns
    -------
    centres, probs : ndarray, ndarray
    """
    p = {**PARAMS["tsallis"], **kwargs}
    g = lambda v: _g_tsallis(v, v_esc=v_esc, **p)
    return _build_histogram(g, bin_width, v_esc)


def histogram_empirical(bin_width, v_esc, **kwargs):
    """
    Empirical (ErisDark) distribution histogram.

    Parameters
    ----------
    bin_width : float   bin width [km/s]
    v_esc     : float   escape velocity [km/s]
    v0        : float   (optional) ErisDark v0 [km/s];   default from dm_params
    p         : float   (optional) power index;           default from dm_params

    Returns
    -------
    centres, probs : ndarray, ndarray
    """
    params = {**PARAMS["empirical"], **kwargs}
    g = lambda v: _g_empirical(v, v_esc=v_esc, **params)
    return _build_histogram(g, bin_width, v_esc)


# ── dispatcher ────────────────────────────────────────────────────────────────

_REGISTRY = {
    "tMB":      histogram_tMB,
    "alt":      histogram_alt,
    "tsallis":  histogram_tsallis,
    "empirical": histogram_empirical,
}


def get_histogram(name, bin_width, v_esc, **kwargs):
    """
    Return a histogram for any registered distribution.

    Parameters
    ----------
    name      : str    one of 'tMB', 'alt', 'tsallis', 'empirical'
    bin_width : float  bin width [km/s]
    v_esc     : float  escape velocity [km/s]
    **kwargs          override any default parameter from dm_params

    Returns
    -------
    centres, probs : ndarray, ndarray

    Example
    -------

    """
    if name not in _REGISTRY:
        raise ValueError(f"Unknown distribution {name!r}. Choose from: {list(_REGISTRY)}")
    return _REGISTRY[name](bin_width, v_esc, **kwargs)


# ── preview plot ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    V_ESC     = 540.0
    BIN_WIDTH = 20.0

    models = [
        ("tMB",      "Truncated Maxwell-Boltzmann",  "#4C72B0",
         r"$g(v)\propto v^2\,e^{-v^2/v_0^2}$"),
        ("alt",      "Lisanti (alt / f226)",          "#55A868",
         r"$g(v)\propto v^2\!\left(e^{(v_{\rm esc}^2-v^2)/v_0^2}-1\right)^{\!k}$"),
        ("tsallis",  "Tsallis",                       "#C44E52",
         r"$g(v)\propto v^2\left[1-(1-q)\,v^2/v_0^2\right]^{1/(1-q)}$"),
        ("empirical","Empirical (ErisDark)",           "#DD8452",
         r"$g(v)\propto v^2\,e^{-v/v_0}(v_{\rm esc}^2-v^2)^p$"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        rf"Dark Matter Speed Distributions  "
        rf"($v_{{\rm esc}}={V_ESC:.0f}$ km/s,  $\Delta v={BIN_WIDTH:.0f}$ km/s)",
        fontsize=14, y=1.01,
    )

    for ax, (name, title, color, eq) in zip(axes.flat, models):
        centres, probs = get_histogram(name, BIN_WIDTH, V_ESC)
        ax.bar(centres, probs, width=BIN_WIDTH * 0.85,
               color=color, edgecolor="white", linewidth=0.4, zorder=3)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("$v$  [km/s]", fontsize=12)
        ax.set_ylabel("Probability per bin", fontsize=11)
        ax.set_xlim(0, V_ESC + BIN_WIDTH)
        ax.tick_params(direction="in", top=True, right=True, labelsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
        ax.text(0.97, 0.97, eq, transform=ax.transAxes,
                fontsize=10, va="top", ha="right",
                bbox=dict(boxstyle="round,pad=0.45", facecolor="white",
                          edgecolor=color, alpha=0.9))

    plt.tight_layout()
    out = "dm_velocity_histograms_all4.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved: {out}")
