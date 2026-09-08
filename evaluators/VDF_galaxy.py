import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

# ── Parameters ───────────────────────────────────────────────────────────────
v0_T = 220.0   # Tsallis: circular speed [km/s]
v0_E = 100.0   # Empirical: DM-only (ErisDark) best-fit v0 [km/s]  (Radick+2020 §3.3)
vesc = 540.0   # escape velocity [km/s]
q    = 0.836   # Tsallis entropic index  (fiducial, Radick et al. 2020)
p    = 1.5     # empirical power index   (DM-only ErisDark, Radick et al. 2020)

BIN  = 20      # bin width [km/s]

# ── Unnormalised speed distributions  g(v) = 4π v² f(|v|) ───────────────────
# The v² factor is the spherical Jacobian from d³v → 4π v² dv

def g_tsallis(v):
    arg = 1.0 - (1.0 - q) * (v / v0_T)**2
    if arg <= 0:
        return 0.0
    return v**2 * arg ** (1.0 / (1.0 - q))      # v² × [1-(1-q)v²/v₀²]^{1/(1-q)}

def g_empirical(v):
    arg = vesc**2 - v**2
    if arg <= 0:
        return 0.0
    return v**2 * np.exp(-v / v0_E) * arg**p     # v² × exp(-v/v₀) × (v_esc²-v²)^p

# ── Normalisation ─────────────────────────────────────────────────────────────
norm_T, _ = quad(g_tsallis,   0, vesc, limit=200)
norm_E, _ = quad(g_empirical, 0, vesc, limit=200)

# ── Bin probabilities (exact integration over each bin) ──────────────────────
edges   = np.arange(0, vesc + BIN, BIN)
centres = 0.5 * (edges[:-1] + edges[1:])
n_bins  = len(centres)

prob_T = np.zeros(n_bins)
prob_E = np.zeros(n_bins)

for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
    hi = min(hi, vesc)
    prob_T[i], _ = quad(g_tsallis,   lo, hi, limit=100)
    prob_E[i], _ = quad(g_empirical, lo, hi, limit=100)

prob_T /= norm_T
prob_E /= norm_E

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
fig.suptitle(
    rf"Dark Matter Speed Distributions  "
    rf"($v_{{\rm esc}} = {vesc}$ km/s,  $\Delta v = {BIN}$ km/s)",
    fontsize=13, y=1.02
)

col = {"T": "#4C72B0", "E": "#DD8452"}

# ── Tsallis ───────────────────────────────────────────────────────────────────
ax = axes[0]
ax.bar(centres, prob_T, width=BIN * 0.85,
       color=col["T"], edgecolor="white", linewidth=0.4, zorder=3)
ax.set_xlabel("$v$  [km/s]", fontsize=13)
ax.set_ylabel("Probability per bin", fontsize=12)
ax.set_title("Tsallis Model", fontsize=13, fontweight="bold")
ax.set_xlim(0, vesc + BIN)
ax.tick_params(direction="in", top=True, right=True, labelsize=11)
ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)

# equation box
eq_T = (
    r"$g(v) \propto v^2 \left[1 - (1-q)\,\frac{v^2}{v_0^2}\right]^{\!\frac{1}{1-q}}$"
    "\n"
    rf"$|v| < v_{{\rm esc}},\quad q = {q},\quad v_0 = {v0_T}$ km/s"
)
ax.text(0.97, 0.97, eq_T, transform=ax.transAxes,
        fontsize=11, va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white",
                  edgecolor=col["T"], alpha=0.9))

# ── Empirical ─────────────────────────────────────────────────────────────────
ax = axes[1]
ax.bar(centres, prob_E, width=BIN * 0.85,
       color=col["E"], edgecolor="white", linewidth=0.4, zorder=3)
ax.set_xlabel("$v$  [km/s]", fontsize=13)
ax.set_ylabel("Probability per bin", fontsize=12)
ax.set_title("Empirical Model", fontsize=13, fontweight="bold")
ax.set_xlim(0, vesc + BIN)
ax.tick_params(direction="in", top=True, right=True, labelsize=11)
ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)

# equation box
eq_E = (
    r"$g(v) \propto v^2\,e^{-v/v_0}\left(v_{\rm esc}^2 - v^2\right)^{p}$"
    "\n"
    rf"$|v| < v_{{\rm esc}},\quad p = {p},\quad v_0 = {v0_E}$ km/s"
)
ax.text(0.97, 0.97, eq_E, transform=ax.transAxes,
        fontsize=11, va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white",
                  edgecolor=col["E"], alpha=0.9))

plt.tight_layout()
plt.savefig("dm_velocity_histograms.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: dm_velocity_histograms.png")
