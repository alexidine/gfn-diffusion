"""Figure for the grounding note, section 8: the toy fixtures' potentials, in kT above the start A.

Potentials are imported from the code that defines them (analysis/nsde_toys/ground_truth.py for the 1D family,
analysis/nsde_toys/ground_truth_2d.py for the ring R and the three-hole H), so the figure cannot drift from them.
Marked points are the stationary points quoted in the Stage 0 record (docs/results/nsde-stage0-exact-2d-2026-12-05.md
:21-26) and in SCRATCH/nsde_design_dec04/tests.md section 1.1.

    OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 python make_fixtures_fig.py      # writes fixtures.png next to this file
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "..", "..", "analysis", "nsde_toys")))
import ground_truth as g1  # noqa: E402
from ground_truth_2d import TOYS, potential  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]   # sequential blue, light -> dark = low -> high barrier
LEVELS = np.arange(0, 21, 2.0)                       # kT above A, contour fills clipped at 20 kT

# beta-axis ladder rungs (barrier_ladder.py: h = a = 1, eps = 1.25 / beta); beta values from the rung grids' json
RUNGS = [(5.0, "6.31 kT"), (8.716568955877806, "10 kT"), (13.72873565867877, "15 kT"), (18.734403306122452, "20 kT")]


def panel_1d(ax):
    x = np.linspace(-1.55, 1.55, 2001)
    for (beta, lab), col in zip(RUNGS, RAMP):
        g1.set_potential(beta=beta, well_h=1.0, well_a=1.0, tilt=1.25 / beta)
        lo, hi, top = g1.stationary_points()
        y = beta * (g1.U(x) - g1.U(lo))
        ax.plot(x, y, color=col, lw=2)
        ax.text(top + 0.16, beta * (g1.U(top) - g1.U(lo)) + 0.2, lab, color=INK, fontsize=8, va="bottom")
    g1.set_potential()                                 # back to the base rung for the markers
    lo, hi, top = g1.stationary_points()
    ax.axvspan(top, 1.55, color=GRID, zorder=0)
    ax.text(1.0, 22.5, "B", color=INK2, fontsize=9, ha="center")
    ax.plot([lo], [0], "o", color=INK, ms=4)
    ax.text(lo, -2.2, "A", color=INK, fontsize=9, ha="center")
    ax.set_xlim(-1.55, 1.55); ax.set_ylim(-3.5, 25)
    ax.set_xlabel("x"); ax.set_ylabel(r"$\beta\,(U(x)-U(A))$  (kT)")
    ax.set_title(r"1D well and $\beta$-axis ladder", fontsize=9, color=INK)


def panel_2d(ax, toy, A, B, marks, cut_x, title):
    cfg = TOYS[toy]
    (x0, x1), (y0, y1) = cfg["box"]
    X, Y = np.meshgrid(np.linspace(x0, x1, 401), np.linspace(y0, y1, 401), indexing="ij")
    pot = potential(toy)
    U = pot(X, Y)[0]
    UA = pot(np.array(A[0]), np.array(A[1]))[0]
    E = np.clip(cfg["beta"] * (U - UA), None, LEVELS[-1])
    cs = ax.contourf(X, Y, E, levels=LEVELS, cmap="Blues_r", extend="neither")
    ax.contour(X, Y, E, levels=LEVELS, colors="white", linewidths=0.4)
    ax.axvline(cut_x, color=INK2, lw=1, ls="--")
    for (px, py), lab in [(A, "A"), (B, "B")] + marks:
        e = cfg["beta"] * (pot(np.array(px), np.array(py))[0] - UA)
        ink = "#ffffff" if e < 6 else INK                 # white text where the fill is dark
        ax.plot([px], [py], "o", color="#ffffff", mec=INK, ms=4, mew=0.8)
        ax.text(px + 0.07, py + 0.07, lab, color=ink, fontsize=8)
    ax.set_aspect("equal"); ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title(title, fontsize=9, color=INK)
    return cs


def main():
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.9), constrained_layout=True)
    panel_1d(axs[0])
    panel_2d(axs[1], "R", A=(-1.012, 0.0), B=(0.987, 0.0),
             marks=[((0.125, 0.886), "pass"), ((0.125, -0.886), "pass")], cut_x=0.118,
             title=r"ring R ($\beta$ = 3)")
    cs = panel_2d(axs[2], "H", A=(-1.048, -0.042), B=(1.048, -0.042),
                  marks=[((-0.617, 1.103), "s"), ((0.617, 1.103), "s"), ((0.0, 1.537), "m"), ((0.0, -0.316), "p")],
                  cut_x=0.002, title=r"three-hole H ($\beta$ = 3)")
    cb = fig.colorbar(cs, ax=axs[1:], shrink=0.85, pad=0.01)
    cb.set_label(r"$\beta\,(U-U(A))$  (kT; clipped at 20)", color=INK2)
    for ax in axs:
        ax.tick_params(colors=INK2, labelsize=8)
        for s in ax.spines.values():
            s.set_color("#c2c2c2")
    fig.savefig(os.path.join(HERE, "fixtures.png"), dpi=150)


if __name__ == "__main__":
    main()
