import numpy as np



def imf(m):
    """Chabrier (2005) IMF, eq. (1): xi(m) = dn/dm = xi(log m) / (m ln 10), log = log10."""
    m = np.asarray(m, dtype=float)
    mc = 0.2      # m_c (M⊙)
    sigma = 0.55  # σ (dex)
    x = 1.35      # x, dn/dlog m ∝ m^-x  (dn/dm ∝ m^-2.35)
    A_l = 0.093   # amplitude of the lognormal part, m <= 1 M⊙
    A_h = 0.041   # amplitude of the power-law part, m > 1 M⊙
    log_norm = A_l * np.exp(-(np.log10(m) - np.log10(mc))**2 / (2.0*sigma**2))  # xi(log m), m <= 1
    powerlaw = A_h * m**(-x)                                                     # xi(log m), m > 1
    return np.where(m <= 1.0, log_norm, powerlaw) / (m*np.log(10.0))           # dn/dlog m -> dn/dm