"""Main-sequence lifetime of single stars.

Hurley, J. R., Pols, O. R. & Tout, C. A. (2000), MNRAS 315, 543,
"Comprehensive analytic formulae for stellar evolution as a function of mass and metallicity",
Sect. 5.1, eqs. (4)-(7) and Appendix (coefficients a_n).

Notation of the paper -> names in this file
    M        initial mass [M_sun]                      -> mass
    Z        metallicity (solar: Z = 0.02)             -> metallicity
    zeta     log10(Z / 0.02)                           -> zeta
    a_n      a_n = alpha + beta zeta + gamma zeta^2 + eta zeta^3 + mu zeta^4   -> a[n]
    t_BGB    time to the base of the giant branch      -> time_base_giant_branch
    t_hook   time of the main-sequence hook            -> time_hook
    t_MS     main-sequence lifetime                    -> time_main_sequence
    x, mu    dimensionless factors of eqs. (6), (7)    -> x, mu
Times in the paper are in 10^6 yr; this module returns Gyr.
"""
import numpy as np
from scipy.optimize import brentq

from evaluation_mode import galactic_time

SOLAR_METALLICITY = 0.02   # Z_sun in Hurley et al. (2000)

# Appendix, coefficients of a_1 ... a_10; columns: alpha, beta, gamma, eta, mu
HURLEY_COEFFICIENTS = np.array([
    [1.593890e+03,  2.053038e+03,  1.231226e+03,  2.327785e+02, 0.0],   # a_1
    [2.706708e+03,  1.483131e+03,  5.772723e+02,  7.411230e+01, 0.0],   # a_2
    [1.466143e+02, -1.048442e+02, -6.795374e+01, -1.391127e+01, 0.0],   # a_3
    [4.141960e-02,  4.564888e-02,  2.958542e-02,  5.571483e-03, 0.0],   # a_4
    [3.426349e-01,  0.0,           0.0,           0.0,          0.0],   # a_5
    [1.949814e+01,  1.758178e+00, -6.008212e+00, -4.470533e+00, 0.0],   # a_6
    [4.903830e+00,  0.0,           0.0,           0.0,          0.0],   # a_7
    [5.212154e-02,  3.166411e-02, -2.750074e-03, -2.271549e-03, 0.0],   # a_8
    [1.312179e+00, -3.294936e-01,  9.231860e-02,  2.610989e-02, 0.0],   # a_9
    [8.073972e-01,  0.0,           0.0,           0.0,          0.0],   # a_10
])


def hurley_coefficients(metallicity=SOLAR_METALLICITY):
    zeta = np.log10(np.asarray(metallicity, dtype=float) / 0.02)
    zeta_powers = zeta[..., None] ** np.arange(5)                     # (..., 5): 1, zeta, ..., zeta^4
    a = np.moveaxis(zeta_powers @ HURLEY_COEFFICIENTS.T, -1, 0)       # (10, ...)
    return np.concatenate([np.full((1,) + zeta.shape, np.nan), a])    # index shift: a[n] = a_n


def main_sequence_lifetime(mass, metallicity=SOLAR_METALLICITY):
    mass = np.asarray(mass, dtype=float)
    zeta = np.log10(np.asarray(metallicity, dtype=float) / 0.02)
    a = hurley_coefficients(metallicity)

    time_base_giant_branch = ((a[1] + a[2] * mass**4 + a[3] * mass**5.5 + mass**7)
                              / (a[4] * mass**2 + a[5] * mass**7))                        # eq. (4), t_BGB [Myr]
    x = np.clip(0.95 - 0.03 * (zeta + 0.30103), 0.95, 0.99)                               # eq. (6)
    mu = np.maximum(0.5, 1.0 - 0.01 * np.maximum(a[6] / mass**a[7], a[8] + a[9] / mass**a[10]))  # eq. (7)
    time_hook = mu * time_base_giant_branch                                               # t_hook
    time_main_sequence = np.maximum(time_hook, x * time_base_giant_branch)                # eq. (5), t_MS [Myr]
    return time_main_sequence * 1e-3

lifetime = main_sequence_lifetime

# initial mass whose main-sequence lifetime equals the age of the Galaxy
turnoff_mass = brentq(lambda m: main_sequence_lifetime(m) - galactic_time, 0.01, 100, xtol=1e-14)