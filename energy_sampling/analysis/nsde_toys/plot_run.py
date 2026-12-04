"""Curves and drift maps for half_bridge_1d.py runs.

Usage: python plot_run.py <run1.json> [<run2.json> ...] --labels "a,b" --out <folder>
Writes curves.png (forward loss, residual spread by path source, B fraction, KL to the round's target),
helper.png (helper error against the grid reversal, helper regression loss) and drift.png (exact
minimum-bias drift u*(x,t) next to each run's learned u(x,t), same colour scale).  The system line, the drift-map
window (-1.6 a, 1.5 a) and its colour range (2.5 h / a) come from the first run's grid potential (beta, h, a, eps);
at the default potential they are the values used before the family existed.
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import half_bridge_1d as hb  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DIVERGING = LinearSegmentedColormap.from_list("bgr", ["#1757ac", "#84b9f3", "#efefef", "#f18a59", "#b3261e"])


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.label.set_color(INK2)
    ax.xaxis.label.set_color(INK2)


def roll(y, w):
    y = np.asarray(y, float)
    if len(y) < w:
        return np.arange(len(y)), y
    k = np.ones(w) / w
    return np.arange(w - 1, len(y)), np.convolve(y, k, mode="valid")


def round_marks(ax, rounds, steps_per_round, label=False, csched=None):
    for r in range(1, rounds):
        ax.axvline(r * steps_per_round, color=AXIS, lw=0.8, ls=":")
    if label:
        for r in range(1, rounds + 1):
            cr = csched[r - 1] if csched else ("inf" if r == rounds else "1")
            cr = "∞" if cr == "inf" else f"{float(cr):g}"
            ax.text((r - 0.5) * steps_per_round, 1.02, f"round {r}\nc = {cr}",
                    transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7, color=INK2)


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
    csched = runs[0].get("c_sched")
    S = R0["fwd_steps"]
    nR = len(csched) if csched else R0["rounds"]
    grid = runs[0]["grid"]
    with np.load(R0["gt"]) as d0:
        pot, T0, dt0 = hb.grid_potential(d0), float(d0["T"]), float(d0["dt"])
    m_, e_ = f"{dt0:e}".split("e")                 # dt as 2e-3, the form the titles always used
    dts = f"{m_.rstrip('0').rstrip('.')}e{int(e_)}"
    sysname = (f"1D asymmetric well (β = {pot['beta']:g}" if pot == hb.DEFAULT_POTENTIAL else
               f"1D double well h((x/a)² − 1)² + εx (h = {pot['well_h']:.4g}, a = {pot['well_a']:.4g}, "
               f"ε = {pot['tilt']:.4g}, β = {pot['beta']:.4g}") + f", T = {T0:g}, dt = {dts})"

    # ------------------------------------------------------------------ curves.png
    fig, axs = plt.subplots(4, 1, figsize=(10, 11), sharex=True)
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
    # targets for the B fraction: rho_c(B) on the grid, per round
    def a_key(c):
        return "a1" if c == "inf" else f"a{float(c) / (1 + float(c)):g}"
    tgt = [grid.get(f"{a_key(csched[r - 1])}_rhoB", float("nan")) if csched else
           (grid["a0.5_rhoB"] if r < nR else grid["a1_rhoB"]) for r in range(1, nR + 1)]
    for r, t in enumerate(tgt):
        axs[2].hlines(t, r * S, (r + 1) * S, color=INK, lw=1.2, ls="--",
                      label="target ρ_c(B) on the grid" if r == 0 else None)
    axs[0].set_yscale("log")
    axs[0].set_ylabel("forward loss:\nbatch variance of δ (nats²)")
    axs[1].set_yscale("log")
    axs[1].set_ylabel("std of δ within each\nhalf of the batch (nats)")
    axs[2].set_yscale("log")
    axs[2].set_ylabel("fraction of forward\npaths ending in B")
    axs[3].set_yscale("log")
    axs[3].set_ylabel("KL to this round's\nexact drift u*_c (nats)")
    axs[3].set_xlabel(f"forward training step ({S} per round; probes on the paths drawn at each pool refresh and at round end)")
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
    axs[0].set_ylabel("helper error vs grid reversal\n(β/4)E∫|Δ drift|²dt (nats)")
    axs[1].set_ylabel("helper regression loss − 1\n(200-step mean)")
    axs[1].set_xlabel("helper fit step (2000 per refit; 6 refits)")
    for ax in axs:
        style(ax)
        round_marks(ax, nR - 1, H)
        ax.legend(fontsize=7, frameon=False, loc="upper right")
    fig.suptitle("Helper refits: error measured on 512 forward paths of that round, against the grid's physical reversal",
                 fontsize=10, color=INK, y=0.995)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "helper.png"), dpi=130)
    plt.close(fig)

    # ------------------------------------------------------------------ drift.png
    d = np.load(R0["gt"])
    xg, tg = d["x"], d["tgrid"][:-1]
    m = (xg > -1.6 * pot["well_a"]) & (xg < 1.5 * pot["well_a"])
    xx = xg[m]
    panels = [("exact minimum-bias drift u*(x, t)", d["ustar_a1"][:-1, m])]
    for run, lab, path in zip(runs, labels, args.runs):
        ra = run["args"]
        net = hb.Net(ra["width"], ra["depth"], float(d["T"]), ra.get("tfeat", 0), ra.get("act", "silu"))
        net.load_state_dict(torch.load(path.replace(".json", ".pt"), map_location="cpu")["fwd"])
        X = torch.tensor(xx)[None, :].expand(len(tg), -1)
        Tt = torch.tensor(tg)[:, None].expand(-1, len(xx))
        with torch.no_grad():
            panels.append((f"learned u(x, t): {lab}", net(X, Tt).numpy()))
    vmax = 2.5 * pot["well_h"] / pot["well_a"]
    fig, axs = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.2), sharey=True)
    for ax, (title, Z) in zip(axs, panels):
        im = ax.pcolormesh(xx, tg, np.clip(Z, -vmax, vmax), cmap=DIVERGING, vmin=-vmax, vmax=vmax, shading="auto")
        ax.axvline(float(d["x_saddle"]), color=INK2, lw=0.8, ls=":")
        ax.axvline(float(d["A"]), color=INK2, lw=0.8, ls="--")
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xlabel("x  (dashed: start A; dotted: barrier top)")
        style(ax)
        ax.grid(False)
    axs[0].set_ylabel("time t")
    cb = fig.colorbar(im, ax=axs, shrink=0.85, pad=0.01)
    cb.set_label("bias drift (x units per unit time); red = toward B (+x)", color=INK2, fontsize=8)
    fig.suptitle(f"Bias drift over (x, t): exact (grid) against the final c = ∞ forward of each run; colour clipped at "
                 f"±{vmax:.3g}",
                 fontsize=10, color=INK, y=0.99)
    fig.savefig(os.path.join(args.out, "drift.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
