from evaluation_mode import galactic_time      # T_MW [Gyr]
import numpy as np
star_formation_gamma = 0.119   # gamma [Gyr^-1]; Aumer & Binney (2009), MNRAS 397, 1286, Tab. 2 (thin disc without low-metallicity tail, Delta[Fe/H] = 0)


def cumulative_star_formation_exponential(time):
    """Psi(t) = int_0^t psi dt' / int_0^T_MW psi dt' = (1 - e^{-gamma t}) / (1 - e^{-gamma T_MW}),  Psi(t < 0) = 0.

    t is the time since the formation of the Galaxy [Gyr] (not lookback time), psi(t) = exp(-gamma t)."""
    time = np.clip(np.asarray(time, dtype=float), 0.0, None)
    return np.expm1(-star_formation_gamma * time) / np.expm1(-star_formation_gamma * galactic_time)


cdf_exponential = cumulative_star_formation_exponential