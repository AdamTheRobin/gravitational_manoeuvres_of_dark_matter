"""
Animation of basis vectors and dual basis in 2D.

Basis: e₁ tilts from 0° to ~65°, e₂ stays vertical.
Dual basis: e¹, e² always satisfy  ⟨eⁱ, eⱼ⟩ = δⁱⱼ
Geometric key: e¹ ⊥ e₂  and  e² ⊥ e₁
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Arc, FancyArrowPatch
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe

# ── colours ──────────────────────────────────────────────────────────────────
C1   = "#c0392b"   # dark red   – e₁
C2   = "#1a5276"   # dark blue  – e₂
C1D  = "#e74c3c"   # red        – e¹ (dual)
C2D  = "#2980b9"   # blue       – e² (dual)
CGRD = "#7f8c8d"   # grid / axes


# ── helpers ───────────────────────────────────────────────────────────────────
def compute(theta):
    """Return e1, e2, e1_dual, e2_dual for a given tilt angle theta."""
    e1 = np.array([np.cos(theta), np.sin(theta)])
    e2 = np.array([0.0, 1.0])
    B = np.column_stack([e1, e2])
    Binv = np.linalg.inv(B)
    return e1, e2, Binv[0], Binv[1]   # dual rows of B⁻¹


def arrow(ax, vec, color, label, lw=2.8, ls="-", alpha=1.0):
    """Draw an arrow from origin to vec with a label."""
    ax.annotate(
        "", xy=vec, xytext=(0, 0),
        arrowprops=dict(arrowstyle="->", color=color, lw=lw,
                        linestyle=ls, alpha=alpha, mutation_scale=20),
    )
    n = np.linalg.norm(vec)
    if n > 1e-9:
        off = 0.13 * vec / n
        ax.text(*(vec + off), label, color=color, fontsize=15,
                fontweight="bold", ha="center", va="center", alpha=alpha,
                path_effects=[pe.withStroke(linewidth=3, foreground="white")])


def right_angle(ax, v1, v2, size=0.065, color="purple", alpha=0.65):
    """Small square marker showing v1 ⊥ v2."""
    if np.linalg.norm(v1) < 1e-9 or np.linalg.norm(v2) < 1e-9:
        return
    u1 = v1 / np.linalg.norm(v1)
    u2 = v2 / np.linalg.norm(v2)
    pts = np.array([u1, u1 + u2, u2]) * size
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=1.2, alpha=alpha)


def oblique_grid(ax, e1, e2, n=5, alpha=0.12):
    """Faint coordinate grid in the oblique basis."""
    for k in range(-1, n + 1):
        start1 = k * e1 - 1 * e2
        end1   = k * e1 + (n + 1) * e2
        ax.plot([start1[0], end1[0]], [start1[1], end1[1]],
                color=C1, lw=0.7, alpha=alpha)
        start2 = k * e2 - 1 * e1
        end2   = k * e2 + (n + 1) * e1
        ax.plot([start2[0], end2[0]], [start2[1], end2[1]],
                color=C2, lw=0.7, alpha=alpha)


def dot_table(ax, e1, e2, e1d, e2d):
    """Render the Kronecker-delta dot-product table."""
    ax.clear()
    ax.set_xlim(0, 3)
    ax.set_ylim(-0.5, 3.8)
    ax.axis("off")

    ax.text(1.5, 3.55, r"$\langle\, \mathbf{e}^i,\, \mathbf{e}_j\,\rangle = \delta^i_{\ j}$",
            ha="center", fontsize=14, fontweight="bold")

    # column / row headers
    for j, (lbl, col) in enumerate([(r"$\mathbf{e}_1$", C1), (r"$\mathbf{e}_2$", C2)]):
        ax.text(1.2 + j * 1.1, 2.85, lbl, ha="center", fontsize=14,
                color=col, fontweight="bold")
    for i, (lbl, col) in enumerate([(r"$\mathbf{e}^1$", C1D), (r"$\mathbf{e}^2$", C2D)]):
        ax.text(0.3, 2.0 - i * 1.1, lbl, ha="center", fontsize=14,
                color=col, fontweight="bold")

    vecs_dual = [e1d, e2d]
    vecs_bas  = [e1, e2]
    for i in range(2):
        for j in range(2):
            val = np.dot(vecs_dual[i], vecs_bas[j])
            exp = 1.0 if i == j else 0.0
            ok  = abs(val - exp) < 0.01
            fc  = "#d5f5e3" if ok else "#fdecea"
            ec  = "#27ae60" if ok else "#e74c3c"
            tc  = "#1e8449" if ok else "#c0392b"
            ax.text(1.2 + j * 1.1, 2.0 - i * 1.1, f"{val:+.2f}",
                    ha="center", va="center", fontsize=13, color=tc,
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.35", fc=fc, ec=ec, lw=1.5))

    ax.text(1.5, -0.25,
            r"$\mathbf{e}^1 \perp \mathbf{e}_2$   a   $\mathbf{e}^2 \perp \mathbf{e}_1$",
            ha="center", fontsize=11, color="purple", style="italic")


# ── animation ─────────────────────────────────────────────────────────────────
def make():
    fig = plt.figure(figsize=(13, 7.5))
    fig.patch.set_facecolor("#f8f9fa")

    ax1 = fig.add_axes([0.03, 0.08, 0.60, 0.84])   # geometric panel
    ax2 = fig.add_axes([0.66, 0.10, 0.32, 0.78])   # table panel

    N          = 160
    THETA_MAX  = np.radians(62)

    def theta_of(frame):
        t = frame / N
        if t < 0.10:
            return 0.0
        if t < 0.50:
            return THETA_MAX * (t - 0.10) / 0.40
        if t < 0.68:
            return THETA_MAX
        if t < 0.90:
            return THETA_MAX * (1 - (t - 0.68) / 0.22)
        return 0.0

    legend_elements = [
        Line2D([0], [0], color=C1,  lw=2.5,           label=r"$\mathbf{e}_1$  (báze)"),
        Line2D([0], [0], color=C2,  lw=2.5,           label=r"$\mathbf{e}_2$  (báze)"),
        Line2D([0], [0], color=C1D, lw=2, ls="--",    label=r"$\mathbf{e}^1$  (duál)"),
        Line2D([0], [0], color=C2D, lw=2, ls="--",    label=r"$\mathbf{e}^2$  (duál)"),
        Line2D([0], [0], color="purple", lw=1.2,      label=r"pravý úhel"),
    ]

    def animate(frame):
        ax1.clear()
        theta = theta_of(frame)
        e1, e2, e1d, e2d = compute(theta)

        # ── axes setup ──
        ax1.set_facecolor("#f8f9fa")
        ax1.set_xlim(-0.4, 2.6)
        ax1.set_ylim(-0.55, 2.4)
        ax1.set_aspect("equal")
        ax1.grid(True, alpha=0.15, ls="--", color=CGRD)
        ax1.axhline(0, color=CGRD, lw=0.8, alpha=0.5)
        ax1.axvline(0, color=CGRD, lw=0.8, alpha=0.5)
        ax1.set_xlabel("x", fontsize=12, color=CGRD)
        ax1.set_ylabel("y", fontsize=12, color=CGRD)
        ax1.tick_params(colors=CGRD)
        for spine in ax1.spines.values():
            spine.set_color(CGRD)

        # ── oblique grid ──
        oblique_grid(ax1, e1, e2, alpha=0.10)

        # ── basis vectors ──
        arrow(ax1, e1,  C1,  r"$\mathbf{e}_1$",  lw=3.2)
        arrow(ax1, e2,  C2,  r"$\mathbf{e}_2$",  lw=3.2)

        # ── dual basis vectors ──
        arrow(ax1, e1d, C1D, r"$\mathbf{e}^1$",  lw=2.2, ls="--", alpha=0.9)
        arrow(ax1, e2d, C2D, r"$\mathbf{e}^2$",  lw=2.2, ls="--", alpha=0.9)

        # ── perpendicularity markers ──
        right_angle(ax1, e2,  e1d)   # e¹ ⊥ e₂
        right_angle(ax1, e1,  e2d)   # e² ⊥ e₁

        # ── angle arc for θ ──
        if theta > 0.02:
            arc = Arc((0, 0), 0.35, 0.35, angle=0,
                      theta1=0, theta2=np.degrees(theta),
                      color=C1, lw=1.5, alpha=0.8)
            ax1.add_patch(arc)
            mid = theta / 2
            ax1.text(0.24 * np.cos(mid), 0.24 * np.sin(mid),
                     f"θ={np.degrees(theta):.0f}°",
                     fontsize=9, color=C1, ha="center")

        # ── state label ──
        if theta < 0.03:
            msg = "Ortonormální báze\ne¹ = e₁,  e² = e₂"
        elif theta < THETA_MAX * 0.97:
            msg = "Báze se natáčí …\nduální báze se přizpůsobuje"
        else:
            msg = "Kosá báze\nduální vektory\nnakloněny do opačné strany"

        ax1.text(0.015, 0.015, msg, transform=ax1.transAxes,
                 fontsize=10, va="bottom", ha="left",
                 bbox=dict(boxstyle="round,pad=0.4", fc="#ffffdd", ec="#cccc66",
                           alpha=0.90))

        # ── title + legend ──
        ax1.set_title("Bazické vektory a duální báze ve 2D",
                      fontsize=14, fontweight="bold", pad=8)
        ax1.legend(handles=legend_elements, loc="upper right", fontsize=10.5,
                   framealpha=0.9)

        # ── dot product table ──
        dot_table(ax2, e1, e2, e1d, e2d)

    anim = animation.FuncAnimation(fig, animate, frames=N, interval=55, blit=False)
    return fig, anim


fig, anim = make()

out = "/Users/macadam/Documents/GitHub/DaMaGE/evaluation/dual_basis.gif"
print("Ukládám animaci …")
anim.save(out, writer="pillow", fps=22, dpi=120)
print(f"Hotovo → {out}")
plt.close()
