"""
Recoil spectrum of a nucleus in beta decay for pure V, A, S, T interactions.

The key observable is the electron-neutrino angular correlation coefficient a,
which determines the shape of the recoil energy spectrum:

  dΓ/dT_N ∝ ∫ p_e E_e E_ν [1 + a·cos(θ_eν)] dE_e

where cos(θ_eν) = (2M T_N - p_e² - E_ν²) / (2 p_e E_ν)

Correlation coefficients (pure interactions):
  V (Vector, Fermi):        a = +1
  A (Axial-vector, GT):     a = -1/3
  S (Scalar, Fermi-type):   a = -1
  T (Tensor, GT-type):      a = +1/3
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

# ── Physical parameters ──────────────────────────────────────────────────────
m_e   = 0.511       # MeV  electron mass
Q     = 1.0         # MeV  endpoint (Q-value, kinetic energy released)
M_N   = 10_000.0    # MeV  nuclear mass  (~A=10 nucleus)

# e-ν correlation coefficients for each pure interaction type
INTERACTIONS = {
    'V  (Vector,  a=+1)':    +1.0,
    'A  (Axial,   a=−1/3)':  -1/3,
    'S  (Scalar,  a=−1)':    -1.0,
    'T  (Tensor,  a=+1/3)':  +1/3,
}

COLORS = ['#2196F3', '#F44336', '#4CAF50', '#FF9800']
LINEWIDTHS = [2.2, 3.2, 2.2, 2.2]

# SM V−A mixture parameters
# For a nucleus with Fermi matrix element M_F and GT matrix element M_GT,
# the mixing ratio is  ρ = (C_A / C_V) · (M_GT / M_F)
# and the correlation coefficient is:
#   a_SM = (1 − ρ²) / (1 + 3ρ²)   [using λ = g_A/g_V = C_A/C_V]
#
# Example: neutron decay  λ = g_A/g_V ≈ 1.2756,  M_F=1, M_GT=√3
#   ρ = λ·√3,  a_n = (1 − 3λ²)/(1 + 3λ²) ≈ −0.105
#
# We show three SM cases to illustrate the range:
SM_CASES = [
    # (label, rho)   rho = lambda * (M_GT / M_F)
    ('SM: neutron  (ρ=λ√3,  a≈−0.105)',    1.2756 * 3**0.5),  # neutron
]

def a_SM(rho: float) -> float:
    """e-ν correlation for SM V-A with mixing ratio ρ."""
    return (1.0 - rho**2) / (1.0 + 3.0 * rho**2)

# ── Spectrum calculation ─────────────────────────────────────────────────────

def dGamma_dTN(T_N: float, a: float) -> float:
    """
    dΓ/dT_N (arbitrary units) for recoil energy T_N and correlation coeff a.

    Integration variable: electron total energy E_e.
    Energy conservation:  E_e + E_ν + T_N = Q + m_e  (non-relativistic recoil)
    """
    E_e_max = Q + m_e - T_N
    if E_e_max <= m_e:
        return 0.0

    def integrand(E_e: float) -> float:
        p_e = np.sqrt(max(E_e**2 - m_e**2, 0.0))
        if p_e == 0:
            return 0.0

        E_nu = Q + m_e - E_e - T_N
        if E_nu <= 0:
            return 0.0

        # cos θ_{eν} from 3-momentum conservation
        denom = 2.0 * p_e * E_nu
        cos_theta = (2.0 * M_N * T_N - p_e**2 - E_nu**2) / denom

        if abs(cos_theta) > 1.0:
            return 0.0

        return p_e * E_e * E_nu * (1.0 + a * cos_theta)

    result, _ = quad(integrand, m_e, E_e_max, limit=200)
    return max(result, 0.0)


# ── Grid ─────────────────────────────────────────────────────────────────────
# Maximum recoil ~ (p_e_max + E_ν_max)² / (2 M_N), upper bound ≈ (Q+m_e)²/(2M_N)
T_N_max_est = (Q + m_e)**2 / (2.0 * M_N)
T_N_vals    = np.linspace(0.0, T_N_max_est * 0.999, 400)  # keV × 1000 internally

spectra = {}
for label, a in INTERACTIONS.items():
    print(f"Computing {label} ...", flush=True)
    spectra[label] = np.array([dGamma_dTN(T, a) for T in T_N_vals])

sm_spectra = {}
for label, rho in SM_CASES:
    a = a_SM(rho)
    print(f"Computing {label}  (a={a:.4f}) ...", flush=True)
    sm_spectra[label] = (a, np.array([dGamma_dTN(T, a) for T in T_N_vals]))


# ── Normalise to unit area ────────────────────────────────────────────────────
def normalise(spec_dict):
    for key in spec_dict:
        val = spec_dict[key]
        arr = val[1] if isinstance(val, tuple) else val
        total = np.trapz(arr, T_N_vals)
        if total > 0:
            arr /= total

normalise(spectra)
normalise(sm_spectra)


# ── Plot ──────────────────────────────────────────────────────────────────────
T_keV = T_N_vals * 1e3  # MeV → keV

fig, ax = plt.subplots(figsize=(8, 5.5))
fig.suptitle(
    r'Recoil spectrum $\mathrm{d}\Gamma/\mathrm{d}T_N$ — pure V, A, S, T  +  SM (V−A) mix'
    f'\n(Q = {Q*1000:.0f} keV,  $m_e$ = {m_e*1000:.0f} keV,  $M_N$ = {M_N/1000:.0f} GeV)',
    fontsize=11
)

# Pure interaction curves (solid, thicker)
for (label, a), color, lw in zip(INTERACTIONS.items(), COLORS, LINEWIDTHS):
    ax.plot(T_keV, spectra[label], label=label, color=color, lw=lw)

# SM V-A mixture curves (dashed, thinner)
SM_COLORS  = ['#7B1FA2']
SM_DASHES  = [(6, 3)]
for (label, (a, spec)), color, dash in zip(sm_spectra.items(), SM_COLORS, SM_DASHES):
    ax.plot(T_keV, spec,
            label=f'{label}',
            color=color, lw=1.6, ls=(0, dash), alpha=0.85)

ax.set_xlabel(r'Recoil kinetic energy $T_N$  [keV]', fontsize=12)
ax.set_ylabel(r'$\mathrm{d}\Gamma/\mathrm{d}T_N$  (normalised)', fontsize=12)

ax.legend(fontsize=8.5, loc='upper right')

ax.set_xlim(0, T_keV[-1])
ax.set_ylim(bottom=0)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('recoil_spectrum_beta.pdf', dpi=150, bbox_inches='tight')
plt.savefig('recoil_spectrum_beta.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: recoil_spectrum_beta.pdf / .png")


# ── Print summary table ───────────────────────────────────────────────────────
print("\n── e-ν correlation summary ──────────────────────────")
print(f"  {'Interaction':<44}  {'a':>7}  {'<T_N> [keV]':>12}")

for (label, a), color in zip(INTERACTIONS.items(), COLORS):
    mean = np.trapz(T_keV * spectra[label], T_keV)
    print(f"  {label:<44}  {a:>+7.4f}  {mean:>12.4f}")

print()
for label, (a, spec) in sm_spectra.items():
    mean = np.trapz(T_keV * spec, T_keV)
    print(f"  {label:<44}  {a:>+7.4f}  {mean:>12.4f}")
