"""
Michel parameter spectrum for muon decay  μ⁺ → e⁺ νₑ ν̄_μ

The general decay rate (integrated over neutrino directions) is:

  dΓ/dx ∝ x² [ 3(1-x) + (2ρ/3)(4x-3) + 12η(m_e/m_μ)(1-x)/x ]

where  x = 2E_e / m_μ ∈ [0, 1]

Michel parameters and their SM values:
  ρ  — shape of energy spectrum                  SM: 3/4
  η  — Fierz interference (scalar/tensor mix)    SM: 0
  ξ  — forward-backward asymmetry (polar)        SM: 1
  δ  — shape of angular asymmetry vs energy      SM: 3/4

  Full angular distribution:
  d²Γ/dx dΩ ∝ x² { [3(1-x) + (2ρ/3)(4x-3) + 12η(m_e/m_μ)(1-x)/x]
                  + P_μ cosθ · ξ [(1-x) + (2δ/3)(4x-3)] }
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── Constants ──────────────────────────────────────────────────────────────
m_mu = 105.66   # MeV
m_e  = 0.511    # MeV
r    = m_e / m_mu          # ≈ 0.00484
x    = np.linspace(1e-3, 1.0, 800)

# ── Spectrum functions ──────────────────────────────────────────────────────

def spectrum(x, rho=0.75, eta=0.0):
    """Energy spectrum dΓ/dx (unnormalised, massless limit + η Fierz term)."""
    f = x**2 * (3*(1-x) + (2*rho/3)*(4*x - 3) + 12*eta*r*(1-x)/x)
    return np.maximum(f, 0.0)

def angular(x, xi=1.0, delta=0.75, P_mu=1.0):
    """
    Angular-asymmetry factor A(x):  dΓ/dx ∝ spectrum(x) + P_mu cosθ · x² A(x)
    Integrated d²Γ/dx dcosθ over cosθ in [-1,1] gives spectrum(x).
    Here we return the asymmetry weight A(x) = ξ[(1-x) + (2δ/3)(4x-3)].
    """
    return P_mu * xi * ((1-x) + (2*delta/3)*(4*x - 3))

def normalise(spec):
    dx = x[1] - x[0]
    return spec / (np.sum(spec) * dx)

# ── SM reference ────────────────────────────────────────────────────────────
SM = dict(rho=0.75, eta=0.0, xi=1.0, delta=0.75)

# ── Plot ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))
fig.suptitle(r'Michel spectrum — muon decay $\mu^+\!\to e^+\nu_e\bar\nu_\mu$',
             fontsize=12)

rho_vals = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
cmap_rho = plt.cm.plasma(np.linspace(0.1, 0.9, len(rho_vals)))

for rho, color in zip(rho_vals, cmap_rho):
    lw  = 2.8 if rho == 0.75 else 1.6
    ls  = '-'  if rho == 0.75 else '--'
    lab = rf'$\rho={rho}$' + ('  (SM)' if rho == 0.75 else '')
    s   = normalise(spectrum(x, rho=rho))
    ax.plot(x, s, color=color, lw=lw, ls=ls, label=lab)

ax.set_xlabel(r'$x = 2E_e/m_\mu$', fontsize=12)
ax.set_ylabel(r'$\mathrm{d}\Gamma/\mathrm{d}x$  (normalised)', fontsize=12)
ax.legend(fontsize=9, title=r'Michel $\rho$', title_fontsize=9)
ax.set_xlim(0, 1)
ax.set_ylim(bottom=0)
ax.grid(True, alpha=0.3)

plt.savefig('michel_parameters.pdf', dpi=150, bbox_inches='tight')
plt.savefig('michel_parameters.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: michel_parameters.pdf / .png")
