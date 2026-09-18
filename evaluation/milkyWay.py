import sys
sys.path.append('../')
from damage_core.constants import const, clever_conv
from damage_core.constants import results, sayit

import numpy as np
Rs       = const["MW"]["DM scale parameter"]["pc"]
Rvir     = const["MW"]["virial radius"]["pc"]
DMrho0   = const["MW"]["DM rho0"]["kg pc^-3"]
concentration = const["MW"]["DM concentration"]["-"]
starDensity = const["MW"]["star density"]["pc^-3"]
starRadiusParameter = const["MW"]["star radius parameter"]["pc"]

def DarkMatterMass():
    # return 4 * np.pi * DMrho0 * Rs ** 3 * (
     #            np.log((Rs + Rvir) / Rs) - (Rvir / (Rvir + Rs)))
    return 4 * np.pi * DMrho0 * (Rvir**3) / (concentration**3) * (np.log(1+concentration)-(concentration/(concentration+1)))

results["subres"]["dark matter mass"] = {"kg" : DarkMatterMass()}
clever_conv(results["subres"]["dark matter mass"], "kg", "kg->M⊙")

print(format(results["subres"]["dark matter mass"]["M⊙"], ".1"))
# usayit(results["subres"]["dark matter mass"], "M⊙")

NFW = lambda r : DMrho0 / (r / Rs * ((1. + r / Rs) ** 2))
starDistribution = lambda r : starDensity * np.exp(-r / starRadiusParameter)
