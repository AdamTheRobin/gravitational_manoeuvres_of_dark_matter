import numpy as np

import sfr
from imf import imf as IMF
from stellar_lifetime import lifetime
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
