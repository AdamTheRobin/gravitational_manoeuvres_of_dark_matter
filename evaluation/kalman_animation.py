"""
Kalman filtr – hyperbolická dráha (EKF, gravitační model)
Panely:
  1. Hlavní 2-D trajektorie + inset zoom predikce
  2. ZOOM – 2D Gaussiány
  3. 3D sféra – pouze směr LRL vektoru ê
  4. Vývoj konzervovaných veličin e, E, b, L s errory
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.collections import LineCollection
from matplotlib.patches import Ellipse
from mpl_toolkits.mplot3d import Axes3D          # noqa: F401

np.random.seed(7)

# ── Orbitální parametry ────────────────────────────────────────────────────
GM   = 8.0
r_p  = 1.5
e_c  = 2.0
v_p  = np.sqrt(GM / r_p * (1 + e_c))

def gravity(s):
    x, y, vx, vy = s
    r3 = (x**2 + y**2)**1.5 + 1e-12
    return np.array([vx, vy, -GM*x/r3, -GM*y/r3])

def rk4(s, dt):
    k1 = gravity(s)
    k2 = gravity(s + 0.5*dt*k1)
    k3 = gravity(s + 0.5*dt*k2)
    k4 = gravity(s + dt*k3)
    return s + dt*(k1 + 2*k2 + 2*k3 + k4)/6

def F_jac(s, dt):
    x, y = s[0], s[1]
    r2 = x**2 + y**2 + 1e-12;  r5 = r2**2.5
    Jxx = GM*(3*x**2-r2)/r5;   Jyy = GM*(3*y**2-r2)/r5;  Jxy = 3*GM*x*y/r5
    J = np.array([[0,0,1,0],[0,0,0,1],[Jxx,Jxy,0,0],[Jxy,Jyy,0,0]])
    return np.eye(4) + dt*J

# ── Trajektorie ────────────────────────────────────────────────────────────
dt = 0.08;  half = 55
s0 = np.array([0.0, r_p, -v_p, 0.0])   # periapsis na +y ose → hyperbola pootočená 90°
back = [s0]; s = s0.copy()
for _ in range(half): s = rk4(s, -dt); back.append(s)
back = back[::-1]
fwd = []; s = s0.copy()
for _ in range(half): s = rk4(s, dt); fwd.append(s)
true_states = np.array(back + fwd);  n_steps = len(true_states)
x_true = true_states[:,0];  y_true = true_states[:,1]

R_x = 1.4;  R_y = 0.25          # anizotropní šum: velký v x, malý v y
R_mat = np.diag([R_x**2, R_y**2])
z = true_states[:,:2] + np.column_stack([
    np.random.normal(0, R_x, n_steps),
    np.random.normal(0, R_y, n_steps),
])

# ── EKF ───────────────────────────────────────────────────────────────────
Q_mat = (0.008)**2 * np.eye(4)
H     = np.array([[1,0,0,0],[0,1,0,0]])
est = np.zeros((n_steps,4));  P_est = np.zeros((n_steps,4,4))
prior_mu = np.zeros((n_steps,4));  prior_P = np.zeros((n_steps,4,4))
xk = true_states[0] + np.array([0.8, 0.8, 0.3, 0.3])
Pk = np.eye(4) * 3.0
for i in range(n_steps):
    xp = rk4(xk, dt);  Fk = F_jac(xk, dt);  Pp = Fk @ Pk @ Fk.T + Q_mat
    prior_mu[i] = xp;  prior_P[i] = Pp
    S = H @ Pp @ H.T + R_mat;  K = Pp @ H.T @ np.linalg.inv(S)
    xk = xp + K @ (z[i] - H @ xp);  Pk = (np.eye(4) - K @ H) @ Pp
    est[i] = xk;  P_est[i] = Pk

# ── Konzervované veličiny + chyby (numerický Jacobián) ────────────────────
def conserved(s):
    x, y, vx, vy = s
    r  = np.sqrt(x**2 + y**2) + 1e-12
    Lv = x*vy - y*vx
    E  = 0.5*(vx**2+vy**2) - GM/r
    ex = vy*Lv/GM - x/r;  ey = -vx*Lv/GM - y/r
    emod = np.sqrt(ex**2+ey**2)
    # semi-minor axis: b = |L|/sqrt(2|E|) for hyperbola
    b = abs(Lv)/np.sqrt(2*abs(E)+1e-12) if E < 0 else abs(Lv)/np.sqrt(2*abs(E)+1e-12)
    return np.array([emod, E, b, abs(Lv)]), np.array([ex, ey])

def conserved_sigma(s, P4):
    eps = 1e-5
    f0, _ = conserved(s)
    J = np.zeros((4,4))
    for k in range(4):
        sp = s.copy(); sp[k] += eps
        fp, _ = conserved(sp)
        J[:,k] = (fp - f0) / eps
    cov_q = J @ P4 @ J.T
    return f0, np.sqrt(np.maximum(np.diag(cov_q), 0))

# Pre-compute for all steps
q_hist    = np.zeros((n_steps, 4))   # [e, E, b, L]
q_sig     = np.zeros((n_steps, 4))
e_vec_hist = np.zeros((n_steps, 2))

for i in range(n_steps):
    q_hist[i], q_sig[i] = conserved_sigma(est[i], P_est[i])
    _, e_vec_hist[i]    = conserved(est[i])

# True (constant) values
q_true, _ = conserved(true_states[half])   # at periapsis

# ── Pre-compute likelihood a NIS ──────────────────────────────────────────
# NIS = v^T S^{-1} v  (Normalized Innovation Squared) — chi2(2) pro správný filtr
# Log-likelihood = -0.5*(NIS + log|S| + 2*log(2π))
nis_hist   = np.zeros(n_steps)
loglik_cum = np.zeros(n_steps)
lsq_hist   = np.zeros(n_steps)   # raw least-squares: ||v||²

_loglik_sum = 0.0
for i in range(n_steps):
    xp  = prior_mu[i]
    Pp  = prior_P[i]
    v   = z[i] - (H @ xp)         # innovation (2,)
    S   = H @ Pp @ H.T + R_mat    # innovation covariance (2,2)
    Sinv = np.linalg.inv(S)
    nis = float(v @ Sinv @ v)
    lsq = float(v @ v)
    sign, logdet = np.linalg.slogdet(S)
    ll  = -0.5 * (nis + logdet + 2 * np.log(2 * np.pi))
    nis_hist[i]   = nis
    lsq_hist[i]   = lsq
    _loglik_sum  += ll
    loglik_cum[i] = _loglik_sum

from scipy.stats import chi2 as scipy_chi2
nis_chi2_lo = scipy_chi2.ppf(0.025, df=2)
nis_chi2_hi = scipy_chi2.ppf(0.975, df=2)

HORIZON = 35

def predict_future(i):
    """Vrátí střední trajektorii a plnou 2D kovarianci na každém kroku."""
    s = est[i].copy();  P = P_est[i].copy()
    xs, ys, covs = [], [], []
    for _ in range(HORIZON):
        s = rk4(s, dt);  Fk = F_jac(s, dt);  P = Fk @ P @ Fk.T + Q_mat
        xs.append(s[0]); ys.append(s[1])
        covs.append(P[:2, :2].copy())
    return np.array(xs), np.array(ys), covs

def cov_ellipse_params(cov2, n_std=2):
    """Vrátí (šířka, výška, úhel_deg) pro elipsu nejistoty."""
    vals, vecs = np.linalg.eigh(cov2)
    order = vals.argsort()[::-1]; vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(*vecs[:,0][::-1]))
    w = 2 * n_std * np.sqrt(max(vals[0], 1e-9))
    h = 2 * n_std * np.sqrt(max(vals[1], 1e-9))
    return w, h, angle

# ── Figura ────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 10), facecolor="#0f1117")
fig.suptitle("Kalmanův filtr – hyperbolická dráha  (EKF)",
             color="white", fontsize=14, fontweight="bold", y=0.99)

# Řádek 1: trajektorie+zoom  |  2D Gaussiány
# Řádek 2: skaláry 2×2       |  kružnice LRL
gs = GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35,
              left=0.05, right=0.97, top=0.95, bottom=0.06,
              width_ratios=[2.2, 1])

ax1  = fig.add_subplot(gs[0, 0])   # trajektorie
ax_z = fig.add_subplot(gs[0, 1])   # 2D Gaussiány
ax_s = fig.add_subplot(gs[1, 1])   # kružnice LRL

# 2×2 skaláry v gs[1,0]
gs_c = GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[1, 0], hspace=0.55, wspace=0.40)
ax_ce = fig.add_subplot(gs_c[0, 0])
ax_cE = fig.add_subplot(gs_c[0, 1])
ax_cb = fig.add_subplot(gs_c[1, 0])
ax_cL = fig.add_subplot(gs_c[1, 1])

for ax in [ax1, ax_z, ax_s, ax_ce, ax_cE, ax_cb, ax_cL]:
    ax.set_facecolor("#1a1d27")
    ax.tick_params(colors="gray", labelsize=7)
    for sp in ax.spines.values(): sp.set_edgecolor("#444")

# ── Inset zoom – skutečný zoom přes indicate_inset_zoom ───────────────────
ax_ins = ax1.inset_axes([0.60, 0.60, 0.38, 0.38])
ax_ins.set_facecolor("#0d1117")
ax_ins.tick_params(colors="gray", labelsize=6)
ax_ins.set_title("Zoom aktuálního kroku", color="#ffe082", fontsize=7, pad=2)
# Inicializuj prázdný zoom indicator (bude aktualizován v animate)
_zoom_indicator = ax1.indicate_inset_zoom(ax_ins, edgecolor="#ffe082", lw=1.3, alpha=0.7)

# ── Hlavní 2D ─────────────────────────────────────────────────────────────
pad = 1.5
ax1.set_xlim(x_true.min()-pad, x_true.max()+pad + HORIZON*dt*1.5)
ax1.set_ylim(y_true.min()-pad*2, y_true.max()+pad*2)
ax1.set_aspect("equal")
ax1.set_xlabel("x", color="gray", fontsize=10)
ax1.set_ylabel("y", color="gray", fontsize=10)
ax1.set_title("Hyperbolická dráha – EKF", color="white", fontsize=11)

ax1.plot(0, 0, "*", color="yellow", ms=14, zorder=10, label="Těžiště")
ax1.plot(x_true, y_true, color="#4fc3f7", lw=1.4, alpha=0.35, label="Skutečná dráha")
for ns, al in [(1, 0.12), (2, 0.05)]:
    ax1.fill(np.concatenate([x_true+ns*R_x, x_true[::-1]-ns*R_x]),
             np.concatenate([y_true+ns*R_y, y_true[::-1]-ns*R_y]),
             color="#ef9a9a", alpha=al, zorder=1)
ax1.scatter(z[:,0], z[:,1], s=8, color="#ef9a9a", alpha=0.35, zorder=2,
            label=f"Měření N(0, diag({R_x}², {R_y}²))")

est_line,     = ax1.plot([], [], color="#a5d6a7", lw=2.0, zorder=5, label="EKF odhad")
prior_line_p, = ax1.plot([], [], color="#ffe082", lw=1.2, ls="--", zorder=4, label="Prior x⁻")
fut_line,     = ax1.plot([], [], color="#ffe082", lw=1.3, ls=":", zorder=4, label="Předpověď →")
# Elipsy predikce — nakreslíme ELLIPSE_N elips podél trajektorie
ELLIPSE_N = 7
fut_ells   = [Ellipse((0,0), 0, 0, fc="#ffe082", ec="#ffe082", alpha=0.12,
                       zorder=3, lw=0.8) for _ in range(ELLIPSE_N)]
fut_ells_i = [Ellipse((0,0), 0, 0, fc="#ffe082", ec="#ffe082", alpha=0.15,
                       zorder=3, lw=0.8) for _ in range(ELLIPSE_N)]
for e in fut_ells:   ax1.add_patch(e)
for e in fut_ells_i: ax_ins.add_patch(e)

def make_ell(ax, fc, alpha, zorder):
    e = Ellipse((0,0),1,1, fc=fc, ec=fc, alpha=alpha, zorder=zorder, lw=1.2)
    ax.add_patch(e); return e

prior_ell = make_ell(ax1, "#ffe082", 0.15, 6)
post_ell  = make_ell(ax1, "#a5d6a7", 0.25, 7)

meas_dot,  = ax1.plot([], [], "x",  color="#ef9a9a", ms=10, markeredgewidth=2.5, zorder=8)
prior_dot, = ax1.plot([], [], "o",  color="#ffe082", ms=7,  zorder=8)
post_dot,  = ax1.plot([], [], "D",  color="#a5d6a7", ms=7,  zorder=9)

meas_col_x = ax1.add_collection(LineCollection([], colors="#ef9a9a", lw=1.1, alpha=0.45, zorder=6))
meas_col_y = ax1.add_collection(LineCollection([], colors="#ef9a9a", lw=1.1, alpha=0.45, zorder=6))

step_text = ax1.text(0.02, 0.97, "", transform=ax1.transAxes, color="white", fontsize=9,
                     va="top", bbox=dict(boxstyle="round,pad=0.3", fc="#222", ec="#555"))
eq_text   = ax1.text(0.02, 0.82, "", transform=ax1.transAxes, color="#ffe082", fontsize=8,
                     va="top", family="monospace",
                     bbox=dict(boxstyle="round,pad=0.3", fc="#222", ec="#555"))

# Časový progress bar (axes-fraction souřadnice přes Line2D)
tau_arr = np.linspace(-1.6, 1.6, n_steps)
from matplotlib.lines import Line2D
_pb_y = 0.012
time_bar_bg = ax1.add_line(Line2D([0, 1], [_pb_y, _pb_y], lw=5, color="#333",
                                   transform=ax1.transAxes, zorder=12,
                                   solid_capstyle="butt"))
time_bar    = ax1.add_line(Line2D([0, 0], [_pb_y, _pb_y], lw=5, color="#4fc3f7",
                                   transform=ax1.transAxes, zorder=13,
                                   solid_capstyle="butt"))
time_text   = ax1.text(0.50, _pb_y + 0.02, "", transform=ax1.transAxes, color="white",
                        fontsize=8, ha="center", va="bottom", zorder=14)
ax1.legend(loc="lower right", fontsize=7, facecolor="#222", edgecolor="#555",
           labelcolor="white", ncol=2)

# ── Inset artists — úplná kopie obsahu ax1 ────────────────────────────────
# Statické: skutečná dráha + Gaussovský tubus šumu
ax_ins.plot(x_true, y_true, color="#4fc3f7", lw=1.2, alpha=0.35)
for ns, al in [(1, 0.14), (2, 0.06)]:
    ax_ins.fill(
        np.concatenate([x_true + ns*R_x, x_true[::-1] - ns*R_x]),
        np.concatenate([y_true + ns*R_y, y_true[::-1] - ns*R_y]),
        color="#ef9a9a", alpha=al, zorder=1)
# Statické měření (všechna)
ax_ins.scatter(z[:,0], z[:,1], s=6, color="#ef9a9a", alpha=0.30, zorder=2)
ax_ins.plot(0, 0, "*", color="yellow", ms=8, zorder=10)

# Dynamické: odhad + prior + predikce + errorbary + markery
ins_est,   = ax_ins.plot([], [], color="#a5d6a7", lw=1.8, zorder=5)
ins_prior_l,= ax_ins.plot([], [], color="#ffe082", lw=1.0, ls="--", zorder=4)
ins_fut,   = ax_ins.plot([], [], color="#ffe082", lw=1.3, ls=":", zorder=4)
ins_fut_line, = ax_ins.plot([], [], color="#ffe082", lw=1.3, ls=":", zorder=4)
ins_post,  = ax_ins.plot([], [], "D", color="#a5d6a7", ms=6, zorder=7)
ins_meas,  = ax_ins.plot([], [], "x", color="#ef9a9a", ms=8, markeredgewidth=2, zorder=7)
ins_prior_dot, = ax_ins.plot([], [], "o", color="#ffe082", ms=6, zorder=6)
ins_prior_e = make_ell(ax_ins, "#ffe082", 0.20, 5)
ins_post_e  = make_ell(ax_ins, "#a5d6a7", 0.30, 6)
ins_mx = ax_ins.add_collection(LineCollection([], colors="#ef9a9a", lw=1.0, alpha=0.5, zorder=4))
ins_my = ax_ins.add_collection(LineCollection([], colors="#ef9a9a", lw=1.0, alpha=0.5, zorder=4))

# ── ZOOM 2D Gaussiány — contourf (tvar dle kovariace = sploštělé) ──────────
ax_z.set_title("ZOOM – 2D Gaussiány", color="white", fontsize=10)
ax_z.set_xlabel("x", color="gray", fontsize=9); ax_z.set_ylabel("y", color="gray", fontsize=9)
ax_z.set_aspect("equal")
_Ng  = 80
_lvls = [0.05, 0.2, 0.5, 0.85, 1.01]
_dummy = np.zeros((_Ng, _Ng)); _gl = np.linspace(-1, 1, _Ng)
_GX, _GY = np.meshgrid(_gl, _gl)
cf_prior = ax_z.contourf(_GX, _GY, _dummy, levels=_lvls, cmap="YlOrBr", alpha=0.0)
cf_meas  = ax_z.contourf(_GX, _GY, _dummy, levels=_lvls, cmap="Reds",   alpha=0.0)
cf_post  = ax_z.contourf(_GX, _GY, _dummy, levels=_lvls, cmap="Greens", alpha=0.0)

prior_dot_z, = ax_z.plot([], [], "o", color="#ffe082", ms=6, zorder=7)
meas_dot_z,  = ax_z.plot([], [], "x", color="#ef9a9a", ms=8, markeredgewidth=2, zorder=7)
post_dot_z,  = ax_z.plot([], [], "D", color="#a5d6a7", ms=6, zorder=8)
true_dot_z,  = ax_z.plot([], [], "*", color="#4fc3f7", ms=13, zorder=10)

from matplotlib.patches import Patch
ax_z.legend(handles=[
    Patch(fc="#ffe082", alpha=0.7, label="Prior"),
    Patch(fc="#ef9a9a", alpha=0.7, label="Měření"),
    Patch(fc="#a5d6a7", alpha=0.8, label="Posterior"),
    plt.Line2D([],[], marker="*", color="#4fc3f7", ms=9, ls="none", label="x_true"),
], fontsize=7, facecolor="#222", edgecolor="#555", labelcolor="white",
   loc="upper left", framealpha=0.9)

phase_z = ax_z.text(0.98, 0.97, "", transform=ax_z.transAxes, color="white", fontsize=8,
                    va="top", ha="right", bbox=dict(boxstyle="round,pad=0.25", fc="#333", ec="#666"))

# ── 2D kruh – ê v orbitální rovině (L je podél z → pohled shora) ──────────
# ── Likelihood & NIS panel ────────────────────────────────────────────────
# Horní: NIS s chi2(2) 95% pásmem
# Dolní: kumulativní log-likelihood
gs_lik = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 1], hspace=0.50)
ax_nis = fig.add_subplot(gs_lik[0])   # NIS
ax_ll  = fig.add_subplot(gs_lik[1])   # log-likelihood
for ax in [ax_nis, ax_ll]:
    ax.set_facecolor("#1a1d27")
    ax.tick_params(colors="gray", labelsize=7)
    for sp in ax.spines.values(): sp.set_edgecolor("#444")

ax_nis.set_title("NIS  (Normalized Innovation Squared)", color="white", fontsize=9)
ax_nis.set_xlabel("krok", color="gray", fontsize=7)
ax_nis.set_ylabel("v̂ᵀS⁻¹v̂", color="gray", fontsize=8)
ax_nis.set_xlim(0, n_steps)
_nis_max = np.percentile(nis_hist, 99) * 1.3
ax_nis.set_ylim(0, max(_nis_max, nis_chi2_hi * 2))
ax_nis.axhline(nis_chi2_lo, color="#80cbc4", lw=1.2, ls="--", alpha=0.7,
               label=f"χ²(2) 2.5% = {nis_chi2_lo:.1f}")
ax_nis.axhline(nis_chi2_hi, color="#80cbc4", lw=1.2, ls="--", alpha=0.7,
               label=f"χ²(2) 97.5% = {nis_chi2_hi:.1f}")
ax_nis.fill_between([0, n_steps], nis_chi2_lo, nis_chi2_hi,
                    color="#80cbc4", alpha=0.08)
ax_nis.legend(fontsize=6.5, facecolor="#222", edgecolor="#555", labelcolor="white",
              loc="upper right", framealpha=0.9)
nis_line,  = ax_nis.plot([], [], color="#ffe082", lw=1.5)
nis_dot,   = ax_nis.plot([], [], "o", color="#ffe082", ms=5, zorder=5)
lsq_line,  = ax_nis.plot([], [], color="#ef9a9a", lw=1.2, ls=":", alpha=0.7,
                          label="LSQ  ||v||²")
ax_nis.legend(fontsize=6.5, facecolor="#222", edgecolor="#555", labelcolor="white",
              loc="upper right", framealpha=0.9)

ax_ll.set_title("Kumulativní log-likelihood", color="white", fontsize=9)
ax_ll.set_xlabel("krok", color="gray", fontsize=7)
ax_ll.set_ylabel("Σ log p(z|model)", color="gray", fontsize=7)
ax_ll.set_xlim(0, n_steps)
ax_ll.set_ylim(loglik_cum.min()*1.05, loglik_cum.max()*0.95)
ll_line,  = ax_ll.plot([], [], color="#ce93d8", lw=1.8)
ll_dot,   = ax_ll.plot([], [], "o", color="#ce93d8", ms=5, zorder=5)

# ── Konzervované veličiny – 2×2, residuál − pravda, symlog ────────────────
q_labels   = ["e  (excentricita)", "E  (energie)", "b  (semi-minor)", "L  (moment hyb.)"]
q_colors   = ["#ffe082", "#ef9a9a", "#80cbc4", "#ce93d8"]
q_axes_all = [ax_ce, ax_cE, ax_cb, ax_cL]
q_lines = []; q_fills = []

for k, (ax_q, lb, col) in enumerate(zip(q_axes_all, q_labels, q_colors)):
    residuals = q_hist[:, k] - q_true[k]
    sigs      = q_sig[:, k]
    absmax    = max(np.abs(residuals - 2*sigs).max(), np.abs(residuals + 2*sigs).max(), 1e-6)
    linthresh = max(sigs.min() * 0.3, absmax * 0.01, 1e-6)
    ax_q.set_xlim(0, n_steps)
    ax_q.set_yscale("symlog", linthresh=linthresh)
    ax_q.set_ylim(-absmax * 1.4, absmax * 1.4)
    ax_q.set_title(lb, color=col, fontsize=8, pad=2)
    ax_q.set_xlabel("krok", color="gray", fontsize=7)
    ax_q.axhline(0, color=col, lw=0.9, ls="--", alpha=0.5)
    line, = ax_q.plot([], [], color=col, lw=1.6)
    fill  = ax_q.fill_between([], [], [], color=col, alpha=0.20)
    q_lines.append(line); q_fills.append(fill)

q_axes = q_axes_all

steps_arr = np.arange(n_steps)

# ── Helpers ────────────────────────────────────────────────────────────────
def update_ellipse(ell, mu, cov4, n_std=2):
    cov2 = cov4[:2,:2]
    vals, vecs = np.linalg.eigh(cov2)
    order = vals.argsort()[::-1]; vals,vecs = vals[order], vecs[:,order]
    ell.set_center(mu)
    ell.width  = 2*n_std*np.sqrt(max(vals[0],1e-9))
    ell.height = 2*n_std*np.sqrt(max(vals[1],1e-9))
    ell.angle  = np.degrees(np.arctan2(*vecs[:,0][::-1]))

def update_zoom_2d(i, sub_step):
    global cf_prior, cf_meas, cf_post
    mu_pr = prior_mu[i,:2]; cov_pr = prior_P[i][:2,:2]
    mu_z  = z[i];           cov_z  = R_mat
    mu_po = est[i,:2];      cov_po = P_est[i][:2,:2]

    cx, cy = x_true[i], y_true[i]
    spread = max(np.sqrt(cov_pr[0,0]), np.sqrt(cov_pr[1,1]),
                 np.sqrt(cov_z[0,0]),
                 abs(mu_pr[0]-cx), abs(mu_pr[1]-cy),
                 abs(mu_z[0]-cx),  abs(mu_z[1]-cy)) * 1.6 + 0.4
    ax_z.set_xlim(cx-spread, cx+spread)
    ax_z.set_ylim(cy-spread, cy+spread)

    gx = np.linspace(cx-spread, cx+spread, _Ng)
    gy = np.linspace(cy-spread, cy+spread, _Ng)
    GX, GY = np.meshgrid(gx, gy)
    pos = np.dstack([GX, GY])

    def g2d(mu, cov):
        diff = pos - mu
        inv  = np.linalg.inv(cov + 1e-9*np.eye(2))
        return np.exp(-0.5 * np.einsum('...i,ij,...j->...', diff, inv, diff))

    zp = g2d(mu_pr, cov_pr)
    zm = g2d(mu_z,  cov_z)
    zo = g2d(mu_po, cov_po)

    cf_prior.remove(); cf_meas.remove(); cf_post.remove()
    cf_prior = ax_z.contourf(GX, GY, zp, levels=_lvls, cmap="YlOrBr", alpha=0.45)
    cf_meas  = ax_z.contourf(GX, GY, zm, levels=_lvls, cmap="Reds",   alpha=0.45)
    cf_post  = ax_z.contourf(GX, GY, zo, levels=_lvls, cmap="Greens",
                              alpha=0.55 if sub_step==1 else 0.0)

    prior_dot_z.set_data([mu_pr[0]], [mu_pr[1]])
    meas_dot_z.set_data([mu_z[0]],  [mu_z[1]])
    post_dot_z.set_data([mu_po[0]], [mu_po[1]])
    post_dot_z.set_alpha(1.0 if sub_step==1 else 0.0)
    true_dot_z.set_data([cx], [cy])
    phase_z.set_text("① PREDIKCE" if sub_step==0 else "② AKTUALIZACE\n← překryv = posterior")

def update_likelihood(i):
    nis_line.set_data(steps_arr[:i+1], nis_hist[:i+1])
    lsq_line.set_data(steps_arr[:i+1], lsq_hist[:i+1])
    nis_dot.set_data([i], [nis_hist[i]])
    ll_line.set_data(steps_arr[:i+1], loglik_cum[:i+1])
    ll_dot.set_data([i], [loglik_cum[i]])

def update_conserved(i):
    global q_fills
    for k, (ax_q, ql, qf, col) in enumerate(zip(q_axes, q_lines, q_fills, q_colors)):
        resid = q_hist[:i+1, k] - q_true[k]
        sig   = q_sig[:i+1, k]
        ql.set_data(steps_arr[:i+1], resid)
        qf.remove()
        q_fills[k] = ax_q.fill_between(
            steps_arr[:i+1], resid - sig, resid + sig, color=col, alpha=0.20)

def update_inset(i, sub_step, fx, fy, fcovs):
    global ins_mx, ins_my

    # Centre on posterior, tight square window
    cx = est[i, 0];  cy = est[i, 1]
    hw = max(np.sqrt(P_est[i,0,0]), np.sqrt(P_est[i,1,1])) * 5 + 0.2
    hw = max(hw, 0.2)
    ax_ins.set_xlim(cx - hw, cx + hw)
    ax_ins.set_ylim(cy - hw, cy + hw)
    ax_ins.set_aspect("equal")

    # Estimated trajectory & prior line (full history)
    ins_est.set_data(est[:i+1, 0], est[:i+1, 1])
    ins_prior_l.set_data(prior_mu[:i+1, 0], prior_mu[:i+1, 1])

    # Future prediction line (elipsy jsou sdílené fut_ells_i)
    ins_fut_line.set_data(fx, fy)
    ins_fut.set_data(fx, fy)

    # Measurement errorbars (shrinking)
    ins_mx.remove(); ins_my.remove()
    if i > 0:
        sx_s = [[[z[j,0]-np.sqrt(P_est[j,0,0]), z[j,1]],
                  [z[j,0]+np.sqrt(P_est[j,0,0]), z[j,1]]] for j in range(i)]
        sy_s = [[[z[j,0], z[j,1]-np.sqrt(P_est[j,1,1])],
                  [z[j,0], z[j,1]+np.sqrt(P_est[j,1,1])]] for j in range(i)]
        ins_mx = ax_ins.add_collection(LineCollection(sx_s, colors="#ef9a9a", lw=0.9, alpha=0.45))
        ins_my = ax_ins.add_collection(LineCollection(sy_s, colors="#ef9a9a", lw=0.9, alpha=0.45))
    else:
        ins_mx = ax_ins.add_collection(LineCollection([], colors="#ef9a9a"))
        ins_my = ax_ins.add_collection(LineCollection([], colors="#ef9a9a"))

    # Current-step markers & ellipses
    ins_prior_dot.set_data([prior_mu[i,0]], [prior_mu[i,1]])
    update_ellipse(ins_prior_e, prior_mu[i,:2], prior_P[i])
    ins_prior_e.set_visible(True)

    if sub_step == 1:
        ins_meas.set_data([z[i,0]], [z[i,1]])
        ins_post.set_data([est[i,0]], [est[i,1]])
        update_ellipse(ins_post_e, est[i,:2], P_est[i])
        ins_post_e.set_visible(True)
    else:
        ins_meas.set_data([], [])
        ins_post.set_data([], [])
        ins_post_e.set_visible(False)

# ── Animace ────────────────────────────────────────────────────────────────
PAUSE = 4

def animate(frame):
    global meas_col_x, meas_col_y

    i        = min(frame // (PAUSE*2), n_steps-1)
    sub_step = (frame // PAUSE) % 2

    est_line.set_data(est[:i+1,0], est[:i+1,1])
    prior_line_p.set_data(prior_mu[:i+1,0], prior_mu[:i+1,1])

    fx, fy, fcovs = predict_future(i)
    fut_line.set_data(fx, fy)
    # Elipsy podél predikované trajektorie
    idxs = np.linspace(0, HORIZON-1, ELLIPSE_N, dtype=int)
    for k, (ell, ell_i) in enumerate(zip(fut_ells, fut_ells_i)):
        j = idxs[k]
        w, h, ang = cov_ellipse_params(fcovs[j], n_std=2)
        for e, ax_e in [(ell, ax1), (ell_i, ax_ins)]:
            e.set_center((fx[j], fy[j]))
            e.width = w; e.height = h; e.angle = ang

    meas_col_x.remove(); meas_col_y.remove()
    if i > 0:
        sx_s = [[[z[j,0]-np.sqrt(P_est[j,0,0]),z[j,1]],[z[j,0]+np.sqrt(P_est[j,0,0]),z[j,1]]] for j in range(i)]
        sy_s = [[[z[j,0],z[j,1]-np.sqrt(P_est[j,1,1])],[z[j,0],z[j,1]+np.sqrt(P_est[j,1,1])]] for j in range(i)]
        meas_col_x = ax1.add_collection(LineCollection(sx_s, colors="#ef9a9a", lw=1.1, alpha=0.45, zorder=6))
        meas_col_y = ax1.add_collection(LineCollection(sy_s, colors="#ef9a9a", lw=1.1, alpha=0.45, zorder=6))
    else:
        meas_col_x = ax1.add_collection(LineCollection([], colors="#ef9a9a"))
        meas_col_y = ax1.add_collection(LineCollection([], colors="#ef9a9a"))

    if sub_step == 0:
        prior_dot.set_data([prior_mu[i,0]], [prior_mu[i,1]])
        meas_dot.set_data([], []); post_dot.set_data([], [])
        update_ellipse(prior_ell, prior_mu[i,:2], prior_P[i])
        post_ell.set_visible(False)
        step_text.set_text(f"Krok {i+1}/{n_steps}  →  PREDIKCE")
        eq_text.set_text(f"x⁻=({prior_mu[i,0]:+.2f},{prior_mu[i,1]:+.2f})\n"
                         f"√P_xx={np.sqrt(prior_P[i,0,0]):.3f}")
    else:
        prior_dot.set_data([prior_mu[i,0]], [prior_mu[i,1]])
        meas_dot.set_data([z[i,0]], [z[i,1]])
        post_dot.set_data([est[i,0]], [est[i,1]])
        update_ellipse(prior_ell, prior_mu[i,:2], prior_P[i])
        post_ell.set_visible(True)
        update_ellipse(post_ell, est[i,:2], P_est[i])
        step_text.set_text(f"Krok {i+1}/{n_steps}  →  AKTUALIZACE")
        eq_text.set_text(f"x̂=({est[i,0]:+.2f},{est[i,1]:+.2f})\n"
                         f"√P_xx={np.sqrt(P_est[i,0,0]):.3f}")

    # Progress bar + čas τ
    frac = (i + 1) / n_steps
    time_bar.set_xdata([0, frac]); time_bar.set_ydata([_pb_y, _pb_y])
    tau_i = tau_arr[i]
    phase = "predikce" if sub_step == 0 else "aktualizace"
    time_text.set_text(f"τ = {tau_i:+.2f}   krok {i+1}/{n_steps}   [{phase}]")

    update_zoom_2d(i, sub_step)
    update_likelihood(i)
    update_conserved(i)
    update_inset(i, sub_step, fx, fy, fcovs)
    return []


anim = FuncAnimation(fig, animate, frames=n_steps*PAUSE*2,
                     interval=80, blit=False, repeat=True)

plt.savefig("/Users/macadam/Documents/GitHub/DaMaGE/evaluation/kalman_preview.png",
            dpi=110, bbox_inches="tight", facecolor=fig.get_facecolor())
print("Náhled uložen.")
plt.show()
