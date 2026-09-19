import numpy as np

def lifetime(m):
    """
    Vrací přibližnou dobu životnosti hlavní posloupnosti (v Gyr)
    podle přibližného předpisu:
      - 10 * m^(-2.5) pro m < 1 M_solar
      - 10 * m^(-3.5) pro m >= 1 M_solar
    """
    m = np.asarray(m)
    # return np.where( 1. >= m, 10 * m**(-2.5), 10 * m**(-3.5))
    return m**(-2.5)