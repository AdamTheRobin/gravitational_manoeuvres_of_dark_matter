import numpy as np
from scipy.special import erf

__all__ = [
    "sfr_delayed_tau", "cumulative_delayed_tau",
    "sfr_lognormal", "cumulative_lognormal",
    "sfr_bursty", "cumulative_bursty",
]


# -------------------------------------------------
# (2)  delayed-τ  :  ψ(t)=ψ₀ (t/τ²) e^{-t/τ}
# -------------------------------------------------

def sfr_delayed_tau(t, psi0=1.0, tau=5.0):
    """Star-formation rate of the delayed-τ model."""
    t = np.asarray(t, dtype=float)
    return psi0 * (t / tau ** 2) * np.exp(-t / tau)


def cumulative_delayed_tau(t, psi0=1.0, tau=5.0):
    """Analytic cumulative mass for the delayed-τ model."""
    t = np.asarray(t, dtype=float)
    return tau * (tau - np.exp(-t / tau) * (tau + t)) * np.heaviside(t, 0.0)


# -------------------------------------------------
# (3)  log-normal  :  ψ(t)=ψ₀ /(t σ√{2π}) exp[-(ln t−μ)² /(2σ²)]
# -------------------------------------------------

def sfr_lognormal(t, psi0=1.0, mu=np.log(4.0), sigma=0.5):
    """Log-normal star-formation history."""
    t = np.asarray(t, dtype=float)
    psi = np.zeros_like(t)
    mask = t > 0.0
    tt = t[mask]
    psi[mask] = psi0 / (tt * sigma * np.sqrt(2.0 * np.pi)) * \
                np.exp(- (np.log(tt) - mu) ** 2 / (2.0 * sigma ** 2))
    return psi


def cumulative_lognormal(t, psi0=1.0, mu=np.log(4.0), sigma=0.5):
    """Analytic cumulative mass for the log-normal model."""
    t = np.asarray(t, dtype=float)
    cum = np.zeros_like(t)
    mask = t > 0.0
    tt = t[mask]
    z = (np.log(tt) - mu) / (sigma * np.sqrt(2.0))
    cum[mask] = psi0 * 0.5 * (1.0 + erf(z))
    return cum


# -------------------------------------------------
# (5)  Bursty SFR  =  base(t)  +  Σ_k  B_k exp[-(t-t_k)² /(2 σ_k²)]
# -------------------------------------------------

# –– základní SFR pro burst-model (default: delayed-τ) – má i analytickou kumulativu
_default_base_sfr = sfr_delayed_tau
_default_base_cum = cumulative_delayed_tau


def sfr_bursty(t, *,
               base_func=_default_base_sfr, base_kwargs=None,
               bursts=((1.0, 5.7, 0.25), (0.5, 1.9, 0.25), (0.4, 1.0, 0.25))):
    """Bursty SFR – Gaussian pulses plus underlying base SFR."""
    if base_kwargs is None:
        base_kwargs = {}
    t = np.asarray(t, dtype=float)
    sfr = base_func(t, **base_kwargs)
    for B, tk, sig in bursts:
        sfr += B * np.exp(- (t - tk) ** 2 / (2.0 * sig ** 2))
    return sfr


def cumulative_bursty(t, *,
                      base_cum_func=_default_base_cum, base_kwargs=None,
                      bursts=((1.0, 5.7, 0.25), (0.5, 1.9, 0.25), (0.4, 1.0, 0.25))):
    """Analytic cumulative mass for the bursty model."""
    if base_kwargs is None:
        base_kwargs = {}
    t = np.asarray(t, dtype=float)
    cum = base_cum_func(t, **base_kwargs)
    for B, tk, sig in bursts:
        pref = B * sig * np.sqrt(np.pi / 2.0)
        cum += pref * (erf((t - tk) / (sig * np.sqrt(2.0))) + erf(tk / (sig * np.sqrt(2.0))))
    return cum


def _safe_exp(x):
    """e^{-x} se saturací pro x<0 i x≫700"""
    x_clipped = np.clip(x, 0.0, 700.0)  # ničím od 0 do 700
    return np.exp(-x_clipped)


def cdf_infall(t):
    """Analytická CDF přísunu plynu, chráněná proti přetečení."""
    tau1, tau2, tau3 = 0.103, 4.110, 0.150
    t1, t2 = 4.085, 11.000
    A, B, C = 102.254, 7.647, 73.209
    t_in = t
    t = np.atleast_1d(t).astype(float)

    # negativní časy → 0 (nic se ještě nepřisypalo)
    t[t < 0] = 0.0

    F = np.zeros_like(t)

    # 0 – t1
    m1 = t <= t1
    F[m1] = A * tau1 * (1 - _safe_exp(t[m1] / tau1))

    # t1 – t2
    m2 = (t > t1) & (t <= t2)
    F[m2] = (A * tau1 * (1 - _safe_exp(t1 / tau1)) +
             B * tau2 * (1 - _safe_exp((t[m2] - t1) / tau2)))

    # > t2
    m3 = t > t2
    F[m3] = (A * tau1 * (1 - _safe_exp(t1 / tau1)) +
             B * tau2 * (1 - _safe_exp((t2 - t1) / tau2)) +
             C * tau3 * (1 - _safe_exp((t[m3] - t2) / tau3)))

    return F.item() if np.isscalar(t_in) else F


def cdf_exponential(t):
    """Exponenciální CDF přísunu plynu."""
    t = np.atleast_1d(t).astype(float)
    t[t < 0] = 0.0
    return (1.0 - np.exp(-t / 8.4)) / (1 - np.exp(-13.5 / 8.4))  # t > 0


def weird(t):
    t2 = 14
    b = 7.230
    return (t2 - t) / (((t2 - t) ** 2 + b ** 2) ** 2)


def weird_cum(t):
    c = 13.5
    b = 7.230
    mu = 14.0
    x0 = np.asarray(t)
    x0[x0 < 0] = 0.0
    return 1 / (2 * ((mu - c) ** 2 + b ** 2)) - 1 / (2 * ((mu - c + x0) ** 2 + b ** 2))


mu = 0.5
sigma = 1.0
C = 0.30

# https://watermark.silverchair.com/mnras0397-1286.pdf
# https://articles.adsabs.harvard.edu/pdf/2009MNRAS.397.1286A

# -------------------------------------------------
# \u26a0\ufe0f  Convenience dictionary (CSFR) – mapping model name → cumulative ψ
# -------------------------------------------------
CSFR_DICTIONARY = {
    "delayed_tau": cumulative_delayed_tau,
    "lognormal": cumulative_lognormal,
    "bursty": cumulative_bursty,
    "infall": cdf_infall,
    "exponential": cdf_exponential,
    "weird": weird_cum
}