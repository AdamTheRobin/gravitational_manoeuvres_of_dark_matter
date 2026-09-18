import numpy as np



def imf(m):
    """Chabrier IMF ξ(m)."""
    mc = 0.2  # m_c (M⊙)
    sigma = 0.55  # σ
    alpha_IMF = 2.3  # α_IMF

    kappa = (1.0 / (np.sqrt(2 * np.pi) * sigma)) \
            * np.exp(-(np.log(1.0 / mc)) ** 2 / (2.0 * sigma ** 2))  # continuity factor

    log_norm = (1.0/(m*np.sqrt(2*np.pi)*sigma)) \
               * np.exp(-np.log(m/mc)**2/(2.0*sigma**2))
    powerlaw = kappa * m**(-alpha_IMF)

    return np.where(m <= 1.0, log_norm, powerlaw)