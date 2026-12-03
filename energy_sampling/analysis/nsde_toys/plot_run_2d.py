"""Curves, drift maps and arrow maps for half_bridge_2d.py runs.

Usage: python plot_run_2d.py <run1.json> [<run2.json> ...] --labels "a,b" --out <folder>
Writes
  curves.png  forward loss, residual spread by path source, B fraction, KL to the round's target, and the
              direction of the bias near the barrier (|s - s_saddle| < 0.5): angle of its principal axis and
              the share of |u|^2 orthogonal to e, learned against the exact u* on the same points
  helper.png  helper error against the exact physical reversal, helper regression loss (as plot_run.py)
  drift.png   u.e (top) and u.f (bottom) over (s, t) at y = 0: exact u* next to each run's learned u,
              one colour scale per row
  arrows.png  u at t = 1 over the (x1, x2) plane: exact, and each run's learned u over the exact in grey,
              same arrow scale throughout, on contours of U
"""
import argparse
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import half_bridge_2d as hb  # noqa: E402
from plot_run import AXIS, DIVERGING, INK, INK2, SERIES, roll, round_marks, style  # noqa: E402


def load_net(run, path, T):
    ra = run["args"]
    net = hb.Net(ra["width"], ra["depth"], T, ra.get("tfeat", 0), ra.get("act", "silu"))
    net.load_state_dict(torch.load(path.replace(".json", ".pt"), map_location="cpu")["fwd"])
    return net.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    labels = args.labels.split(",")
    runs = [json.load(open(p)) for p in args.runs]
    os.makedirs(args.out, exist_ok=True)
    R0 = runs[0]["args"]
    geo = {(r["args"].get("angle", 30.0), r["args"].get("kappa", 4.0)) for r in runs}
    assert len(geo) == 1, f"runs on different systems (angle, kappa): {sorted(geo)}"
    hb.set_geometry(R0.get("angle", 30.0), R0.get("kappa", 4.0))
    ang0, kap = hb.GEO["angle"], hb.GEO["kappa"]
    csched = runs[0].get("c_sched")
    S = R0["fwd_steps"]
    nR = len(csched) if csched else R0["rounds"]
    grid = runs[0]["grid"]
    gt = hb.GT(R0["gt"], torch.device("cpu"))
    sysname = f"2D rotated well (e at {ang0:g}°, κ = {kap:g}, β = {hb.BETA:g}, T = {gt.T:g}, dt = {gt.dt:g})"

    # ------------------------------------------------------------------ curves.png
    fig, axs = plt.subplots(6, 1, figsize=(10, 15), sharex=True)
    for i, (run, lab) in enumerate(zip(runs, labels)):
        c = SERIES[i]
        cv = run["curves"]
        x, y = roll(cv["fwd_loss"], 25)
        axs[0].plot(np.arange(len(cv["fwd_loss"])), cv["fwd_loss"], color=c, lw=0.5, alpha=0.25)
        axs[0].plot(x, y, color=c, lw=1.6, label=lab)
        x, y = roll(cv["fwd_std_off"], 25)
        axs[1].plot(x, y, color=c, lw=1.6, label=f"{lab}: data half")
        x, y = roll(cv["fwd_std_on"], 25)
        axs[1].plot(x, y, color=c, lw=1.6, ls="--", label=f"{lab}: on-policy half")
        pr = cv["probes"]
        st = [p["step"] for p in pr]
        axs[2].plot(st, [p["B_frac"] for p in pr], color=c, lw=1.6, marker="o", ms=3, label=lab)
        axs[3].plot(st, [p["KL_to_target"] for p in pr], color=c, lw=1.6, marker="o", ms=3, label=lab)
        axs[4].plot(st, [p["angle_deg"] for p in pr], color=c, lw=1.6, marker="o", ms=3, label=f"{lab}: learned u")
        axs[5].plot(st, [p["orth_frac"] for p in pr], color=c, lw=1.6, marker="o", ms=3, label=f"{lab}: learned u")
        if i == 0:
            axs[4].plot(st, [p["angle_deg_exact"] for p in pr], color=INK, lw=1.2, ls="--", marker="x", ms=4,
                        label="exact u* on the same points")
            axs[5].plot(st, [max(p["orth_frac_exact"], 1e-6) if p["orth_frac_exact"] == p["orth_frac_exact"]
                             else float("nan") for p in pr], color=INK, lw=1.2, ls="--", marker="x", ms=4,
                        label="exact u* on the same points (clipped at 1e-6)")

    def a_key(c):
        return "a1" if c == "inf" else f"a{float(c) / (1 + float(c)):g}"
    tgt = [grid.get(f"{a_key(csched[r - 1])}_rhoB", float("nan")) if csched else
           (grid["a0.5_rhoB"] if r < nR else grid["a1_rhoB"]) for r in range(1, nR + 1)]
    for r, t in enumerate(tgt):
        axs[2].hlines(t, r * S, (r + 1) * S, color=INK, lw=1.2, ls="--",
                      label="target ρ_c(B) on the grid" if r == 0 else None)
    axs[4].axhline(ang0, color=AXIS, lw=0.8)
    axs[0].set_yscale("log")
    axs[0].set_ylabel("forward loss:\nbatch variance of δ (nats²)")
    axs[1].set_yscale("log")
    axs[1].set_ylabel("std of δ within each\nhalf of the batch (nats)")
    axs[2].set_yscale("log")
    axs[2].set_ylabel("fraction of forward\npaths ending in B (s > s‡)")
    axs[3].set_yscale("log")
    axs[3].set_ylabel("KL to this round's\nexact drift u*_c (nats)")
    axs[4].set_ylim(-90, 90)
    axs[4].set_yticks([-90, -60, -30, 0, 30, 60, 90])
    axs[4].set_ylabel("principal axis of u near\nthe barrier (degrees)")
    axs[5].set_yscale("log")
    axs[5].set_ylabel("share of |u|² along f\nnear the barrier")
    axs[5].set_xlabel(f"forward training step ({S} per round; probes on the {R0['n_refresh']} paths drawn every "
                      f"{R0['refresh_every']} steps and on the {R0['n_fit']} paths at each round end)")
    for ax in axs:
        style(ax)
        round_marks(ax, nR, S)
        ax.legend(fontsize=7, frameon=False, loc="upper right")
    round_marks(axs[0], nR, S, label=True, csched=csched)
    fig.suptitle(f"Forward training, {sysname}, one seed per run; lines: 25-step means",
                 fontsize=10, color=INK, y=0.995)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "curves.png"), dpi=130)
    plt.close(fig)

    # ------------------------------------------------------------------ helper.png
    if not any(run["curves"]["helper_probes"] for run in runs):
        print("no helper refits in these runs (--helper_exact 1): helper.png not written")
    else:
        fig, axs = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        H = R0["helper_steps"]
        for i, (run, lab) in enumerate(zip(runs, labels)):
            c = SERIES[i]
            cv = run["curves"]
            hp = cv["helper_probes"]
            axs[0].plot([p["step"] for p in hp], [p["helper_err"] for p in hp], color=c, lw=1.6, marker="o", ms=3,
                        label=lab)
            x, y = roll(np.asarray(cv["helper_loss"]) - 1.0, 200)
            axs[1].plot(x, y, color=c, lw=1.6, label=lab)
        axs[1].axhline(0.0, color=INK, lw=1.0, ls="--", label="noise floor of the one-step regression")
        axs[0].set_yscale("log")
        axs[0].set_ylabel("helper error vs exact reversal\n(β/4)E∫|Δ drift|²dt (nats)")
        axs[1].set_ylabel("helper regression loss − 1\n(per component; 200-step mean)")
        axs[1].set_xlabel(f"helper fit step ({H} per refit; {nR - 1} refits)")
        for ax in axs:
            style(ax)
            round_marks(ax, nR - 1, H)
            ax.legend(fontsize=7, frameon=False, loc="upper right")
        fig.suptitle("Helper refits: error measured on 512 forward paths of that round, against the exact physical reversal",
                     fontsize=10, color=INK, y=0.995)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "helper.png"), dpi=130)
        plt.close(fig)

    # ------------------------------------------------------------------ drift.png: (s, t) maps at y = 0
    N = int(round(gt.T / gt.dt))
    sg = gt.x.numpy()
    ss = sg[(sg > -1.6) & (sg < 1.5)][::2]
    kk = np.arange(0, N, 4)
    tg = kk * gt.dt
    Ss = torch.tensor(ss)[None, :].expand(len(kk), -1)
    X = hb.from_sy(Ss, torch.zeros_like(Ss))
    Tt = torch.tensor(tg)[:, None].expand(-1, len(ss))
    with torch.no_grad():
        ue, uf = hb.to_sy(gt.ustar("ustar_a1", X, torch.tensor(kk)[:, None]))
        panels = [("exact minimum-bias drift u*", ue.numpy(), uf.numpy())]
        nets = []
        for run, lab, path in zip(runs, labels, args.runs):
            net = load_net(run, path, gt.T)
            nets.append(net)
            le, lf = hb.to_sy(net(X, Tt))
            panels.append((f"learned u: {lab}", le.numpy(), lf.numpy()))
    vmax_e = 2.5
    learned_f = np.concatenate([np.abs(p[2]).ravel() for p in panels[1:]]) if len(panels) > 1 else np.zeros(1)
    vmax_f = float(max(0.1, np.round(np.quantile(learned_f, 0.99), 1)))
    ncol = len(panels)
    fig, axs = plt.subplots(2, ncol, figsize=(4.2 * ncol, 8.4), sharex=True, sharey=True, squeeze=False)
    for j, (title, Ze, Zf) in enumerate(panels):
        for row, (Z, vm, comp) in enumerate(((Ze, vmax_e, "u·e"), (Zf, vmax_f, "u·f"))):
            ax = axs[row, j]
            im = ax.pcolormesh(ss, tg, np.clip(Z, -vm, vm), cmap=DIVERGING, vmin=-vm, vmax=vm, shading="auto")
            ax.axvline(gt.xs, color=INK2, lw=0.8, ls=":")
            ax.axvline(gt.A, color=INK2, lw=0.8, ls="--")
            ax.set_title(f"{comp}, {title}", fontsize=9, color=INK)
            style(ax)
            ax.grid(False)
            if row == 1:
                ax.set_xlabel("s = e·x at y = 0")
            if j == 0:
                ax.set_ylabel("time t")
            if j == ncol - 1:
                cb = fig.colorbar(im, ax=axs[row, :].tolist(), shrink=0.85, pad=0.01)
                cb.set_label(f"{comp} (clipped at ±{vm:g}); red = toward +{'e (B)' if row == 0 else 'f'}",
                             color=INK2, fontsize=8)
    fig.suptitle(f"Bias drift over (s, t) on the line y = 0, {sysname}\nexact against the final c = ∞ forward; "
                 f"top: component along e, bottom: along f; dashed: start A, dotted: barrier top",
                 fontsize=10, color=INK, y=1.0)
    fig.savefig(os.path.join(args.out, "drift.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------ arrows.png: u at t = 1 on the plane
    k1 = int(round(1.0 / gt.dt))
    s_lo, s_hi, y_lim = -1.7, 1.6, 0.6
    corners = hb.from_sy(torch.tensor([s_lo, s_lo, s_hi, s_hi]), torch.tensor([-y_lim, y_lim, -y_lim, y_lim])).numpy()
    lo, hi = corners.min(0) - 0.1, corners.max(0) + 0.1
    ng = 30
    g1, g2 = np.linspace(lo[0], hi[0], ng), np.linspace(lo[1], hi[1], ng)
    G1, G2 = np.meshgrid(g1, g2)
    P = torch.tensor(np.stack([G1, G2], -1))
    sP, yP = hb.to_sy(P)
    keep = ((sP >= s_lo) & (sP <= s_hi) & (yP.abs() <= y_lim)).numpy()
    kP = torch.full(sP.shape, k1, dtype=torch.long)
    with torch.no_grad():
        Ux = gt.ustar("ustar_a1", P, kP).numpy()
        Ul = [net(P, torch.full(sP.shape, k1 * gt.dt)).numpy() for net in nets]
    spacing = min(g1[1] - g1[0], g2[1] - g2[0])
    umax = float(np.max(np.linalg.norm(Ux[keep], axis=-1)))
    sc = umax / (1.5 * spacing)
    f1, f2 = np.meshgrid(np.linspace(lo[0], hi[0], 300), np.linspace(lo[1], hi[1], 300))
    UU = hb.U(torch.tensor(np.stack([f1, f2], -1))).numpy()
    Avec = hb.from_sy(torch.tensor(gt.A), torch.tensor(0.0)).numpy()
    bar = hb.from_sy(torch.tensor([gt.xs, gt.xs]), torch.tensor([-y_lim, y_lim])).numpy()
    eax = hb.from_sy(torch.tensor([s_lo, s_hi]), torch.tensor([0.0, 0.0])).numpy()
    fig, axs = plt.subplots(1, ncol, figsize=(5.2 * ncol, 4.6), sharex=True, sharey=True, squeeze=False)
    axs = axs[0]
    for j, ax in enumerate(axs):
        ax.contour(f1, f2, UU, levels=np.linspace(-0.25, 3.0, 14), colors=AXIS, linewidths=0.6)
        ax.plot(eax[:, 0], eax[:, 1], color=INK2, lw=0.7, ls="--")
        ax.plot(bar[:, 0], bar[:, 1], color=INK2, lw=0.9, ls=":")
        ax.plot(*Avec, "o", color=INK, ms=4)
        if j == 0:
            ax.quiver(G1[keep], G2[keep], Ux[..., 0][keep], Ux[..., 1][keep], angles="xy", scale_units="xy",
                      scale=sc, color=INK, width=0.004)
            ax.set_title("exact minimum-bias drift u* at t = 1", fontsize=9, color=INK)
        else:
            ax.quiver(G1[keep], G2[keep], Ux[..., 0][keep], Ux[..., 1][keep], angles="xy", scale_units="xy",
                      scale=sc, color=AXIS, width=0.004, label="exact u*")
            L = Ul[j - 1]
            ax.quiver(G1[keep], G2[keep], L[..., 0][keep], L[..., 1][keep], angles="xy", scale_units="xy",
                      scale=sc, color=SERIES[(j - 1) % len(SERIES)], width=0.004, label="learned u")
            ax.set_title(f"learned u at t = 1: {labels[j - 1]} (grey: exact)", fontsize=9, color=INK)
            ax.legend(fontsize=7, frameon=False, loc="upper left")
        ax.set_aspect("equal")
        ax.set_xlabel("x1")
        style(ax)
        ax.grid(False)
    axs[0].set_ylabel("x2")
    fig.suptitle(f"Bias drift on the plane at t = 1, {sysname}\narrows to one scale: 1.5 grid cells = "
                 f"|u| = {umax:.2f} (the largest exact arrow); contours of U every 0.25; dot: A; dashed: e axis; "
                 f"dotted: barrier s = s‡", fontsize=10, color=INK, y=1.02)
    fig.savefig(os.path.join(args.out, "arrows.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
