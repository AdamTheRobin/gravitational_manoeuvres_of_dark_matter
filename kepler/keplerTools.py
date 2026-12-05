import numpy as np


def mean_anomaly_from_hyperbolic_anomaly(H, e_b):
    """
    Numerically stable M = e sinh(H) - H for arrays of any shape,
    e.g. H of shape (N,3,2,2) with e_b of shape (N,1,1,1), or (N,).
    No boolean-mask indexing; the branch is chosen element-wise with np.select (broadcast-safe).
    """
    H = np.asarray(H, dtype=np.float64)
    e_b = np.asarray(e_b, dtype=np.float64)
    absH = np.abs(H)

    # direct formula
    sinhH = np.sinh(np.clip(H, -20, 20))
    M_basic = e_b * sinhH - H

    # small |H|: Taylor series up to H^7
    M_taylor = ((e_b - 1)*H +
                e_b*(H**3)/6 +
                e_b*(H**5)/120 +
                e_b*(H**7)/5040)

    # large |H|: exponential form (avoids e^{-H})
    M_large = 0.5 * e_b * np.exp(absH) * np.sign(H) - H

    M = np.select(
        [absH < 0.3, absH >= 20],
        [M_taylor, M_large],
        default=M_basic
    )

    return M
