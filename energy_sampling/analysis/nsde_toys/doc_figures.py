"""Figures for the technical write-up of the start-conditioned half-bridge toys (waves 1-9).

Usage: python doc_figures.py [--out <folder>] [--device cuda] [--n 20000]
Reads the run jsons and checkpoints under SCRATCH/nsde_toys/out and the grid ground truth; writes PNGs and
numbers.json (every value a caption quotes) to --out.

Five representative 1D runs, all seed 0, 2k forward steps x 7 rounds, helper noising, 5.79e7 training force calls:
  default c schedule, Brownian pin   w1_dec02/steps2k_s0      (c = 1 in rounds 1-6, c = inf in round 7)
  default c schedule, OU pin         w3_dec02/J_ou_s0
  certificate, Brownian pin          w3_dec02/cert_bb_ref_s0  (c = inf every round + certificate, lambda = 1)
  certificate, OU pin                w3_dec02/cert_ou_s0
  certificate, exact helper          w3_dec02/cert_exact_s0
plus the exact control u* run through the same sampler.  Fresh draws use --n paths per model with a fixed seed;
they are new samples, not the runs' own evaluation paths, so B fractions differ from the jsons by sampling noise.
"""
import argparse
import glob
import json
import math
import os
import subprocess
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, LogNorm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import half_bridge_1d as hb  # noqa: E402
import g_readout  # noqa: E402
import record_tables as rt  # noqa: E402

ROOT = "C:/Users/mikem/Projects/mxt_gfn/gfn_diffusion/energy_sampling/SCRATCH/nsde_toys/out"
GT_PATH = ROOT + "/gt_adw_b5_T2.npz"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DIVERGING = LinearSegmentedColormap.from_list("bgr", ["#1757ac", "#84b9f3", "#efefef", "#f18a59", "#b3261e"])
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cfe3fa", "#84b9f3", "#257de0", "#0b3d82"])
REP = [("default c schedule, Brownian pin", "w1_dec02/steps2k_s0"),
       ("default c schedule, OU pin", "w3_dec02/J_ou_s0"),
       ("certificate, Brownian pin", "w3_dec02/cert_bb_ref_s0"),
       ("certificate, OU pin", "w3_dec02/cert_ou_s0"),
       ("certificate, exact helper", "w3_dec02/cert_exact_s0")]
EXACT_LABEL = "exact control u*"
NUM = {}


def style(ax, grid=True):
    ax.grid(grid, color=GRID, lw=0.6) if grid else ax.grid(False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.label.set_color(INK2)
    ax.xaxis.label.set_color(INK2)
    ax.title.set_color(INK)


def roll(y, w):
    y = np.asarray(y, float)
    if len(y) < w:
        return np.arange(len(y)), y
    return np.arange(w - 1, len(y)), np.convolve(y, np.ones(w) / w, mode="valid")


def save(fig, out, name):
    p = os.path.join(out, name)
    fig.savefig(p, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", p, flush=True)


# ---------------------------------------------------------------------------------------------- loading and draws
class Model:
    def __init__(self, stem, dev, gt):
        self.stem = stem
        self.js = json.load(open(f"{ROOT}/{stem}.json"))
        a = dict(self.js["args"])
        if a.get("pin") is None:          # wave-1 runs predate --pin; they used the Brownian pin
            a["pin"] = "bb"
        self.a = SimpleNamespace(**a)
        self.R = hb.Run(gt, self.a)
        ck = torch.load(f"{ROOT}/{stem}.pt", map_location=dev)
        T = gt.T
        self.fwd = hb.Net(a["width"], a["depth"], T, a.get("tfeat", 0), a.get("act", "silu")).to(dev)
        self.fwd.load_state_dict(ck["fwd"])
        if a.get("helper_exact"):
            self.helper = hb.ExactHelper(self.R).to(dev)
        else:
            hw = a["width"] if a.get("helper_width", -1) < 0 else a["helper_width"]
            hd = a["depth"] if a.get("helper_depth", -1) < 0 else a["helper_depth"]
            self.helper = hb.Net(hw, hd, T, a.get("tfeat", 0), a.get("act", "silu")).to(dev)
            self.helper.load_state_dict(ck["helper"])
        self.gnet = None
        if a.get("cert", 0) > 0 and "gnet" in ck:
            self.gnet = hb.Net1().to(dev)
            self.gnet.load_state_dict(ck["gnet"])

    def u(self, x, t):
        with torch.no_grad():
            return self.fwd(x, t)


def draws(R, step, tab, n, gt, edges, kstride):
    """n forward paths from A under drift step; returns endpoint, log w = log P_phys - log P_F, the B fraction
    at every time, and histograms of x_t on edges at every kstride-th step."""
    xs, bs = R.sample_forward(step, n)
    D, _ = R.D_nograd(tab, xs, bs)
    inB_t = (xs > gt.xs).double().mean(0)
    ks = list(range(kstride, R.N + 1, kstride))
    H = np.stack([np.histogram(xs[:, k].cpu().numpy(), bins=edges)[0] for k in ks]) / n
    out = dict(xT=xs[:, -1].cpu().numpy(), logw=(-D).cpu().numpy(), B_t=inB_t.cpu().numpy(), H=H, ks=np.array(ks))
    del xs, bs
    return out


def grid_marginals(d, edges, ks):
    """Node masses of physics p_t(.|A) and of the exact target q_t (a = 1) binned on edges at the steps ks."""
    x, pi, logr, logH = d["x"], d["pi"], d["logr"], d["logH_a1"]
    iA = int(np.argmin(np.abs(x - float(d["A"]))))
    P, Q = [], []
    for k in ks:
        r = np.where(np.isfinite(logr[k]), np.exp(np.nan_to_num(logr[k], nan=-np.inf)), 0.0)
        p = r * pi
        q = p * np.exp(logH[k] - logH[0, iA])
        P.append(np.histogram(x, bins=edges, weights=p)[0])
        Q.append(np.histogram(x, bins=edges, weights=q)[0])
    return np.array(P), np.array(Q)


# ---------------------------------------------------------------------------------------------- figures
def round_lines(ax, nR, S, top_labels=False, csched=None):
    for r in range(1, nR):
        ax.axvline(r * S, color=AXIS, lw=0.8, ls=":")
    if top_labels:
        for r in range(1, nR + 1):
            ax.text((r - 0.5) * S, 1.01, f"round {r}", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=7, color=INK2)


def fig_losses(models, out, grid):
    S, nR = 2000, 7
    fig, axs = plt.subplots(4, 1, figsize=(11, 12.5), sharex=True)
    for i, (lab, m) in enumerate(models):
        cv = m.js["curves"]
        c = SERIES[i]
        # fwd_loss records the whole objective (Var delta + cert * certificate loss); plot Var delta alone
        lv = np.asarray(cv["fwd_loss"], float)
        if cv["cert_loss"]:
            lv = lv - m.js["args"]["cert"] * np.asarray(cv["cert_loss"], float)
        x, y = roll(lv, 100)
        axs[0].plot(x, y, color=c, lw=1.4, label=lab)
        NUM.setdefault("var_delta_median_last500", {})[lab] = [float(np.median(lv[(r + 1) * S - 500:(r + 1) * S]))
                                                               for r in range(nR)]
        if cv["cert_loss"]:
            cl_ = np.asarray(cv["cert_loss"], float)
            NUM.setdefault("cert_median_last500", {})[lab] = [float(np.median(cl_[(r + 1) * S - 500:(r + 1) * S]))
                                                              for r in range(nR)]
        NUM.setdefault("var_delta_first100_mean", {})[lab] = float(lv[:100].mean())
        if cv["cert_loss"]:
            x, y = roll(cv["cert_loss"], 100)
            axs[1].plot(x, y, color=c, lw=1.4, label=lab)
        if lab in ("default c schedule, Brownian pin", "certificate, OU pin", "certificate, exact helper"):
            x, y = roll(cv["fwd_std_off"], 100)
            axs[2].plot(x, y, color=c, lw=1.4, label=f"{lab}: data (noised) half")
            x, y = roll(cv["fwd_std_on"], 100)
            axs[2].plot(x, y, color=c, lw=1.4, ls="--", label=f"{lab}: on-policy half")
        pr = cv["probes"]
        axs[3].plot([p["step"] for p in pr], [p["B_frac"] for p in pr], color=c, lw=1.2, marker="o", ms=2.5, label=lab)
    axs[3].axhline(grid["piB"], color=INK, lw=1.1, ls="--", label=f"π(B) = {grid['piB']:.4f} (target at c = ∞)")
    axs[3].axhline(grid["a0.5_rhoB"], color=INK2, lw=1.0, ls=":",
                   label=f"ρ_a(B) = {grid['a0.5_rhoB']:.4f} (target at c = 1, a = 0.5: default c schedule rounds 1-6)")
    for ax in axs:
        ax.set_yscale("log")
        style(ax)
        round_lines(ax, nR, S)
        ax.legend(fontsize=7, frameon=False, loc="upper right", ncol=1)
    axs[3].legend(fontsize=7, frameon=False, loc="lower right", ncol=2)
    round_lines(axs[0], nR, S, top_labels=True)
    axs[0].set_ylabel("log-variance loss: batch variance\nof δ (nats², 100-step mean)")
    axs[1].set_ylabel("certificate loss: mean of\n(log w − g(x_T))² (nats², 100-step mean)")
    axs[2].set_ylabel("std of δ within each half\nof the minibatch (nats)")
    axs[3].set_ylabel("fraction of forward paths ending in B\n(512-path refresh probes; 4,096 at round ends)")
    axs[3].set_xlabel("forward optimiser step (2,000 per round; the helper is refitted between rounds)")
    fig.suptitle("Forward training of five 1D runs (seed 0, 2k steps × 7 rounds, same budget 5.79e7 force calls)",
                 fontsize=10.5, color=INK, y=0.995)
    fig.tight_layout()
    save(fig, out, "fig01_losses.png")


def fig_rounds(models, out, grid):
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.2))
    for i, (lab, m) in enumerate(models):
        c = SERIES[i]
        rs = m.js["rounds"]
        X = [r["calls_train"] for r in rs]
        axs[0, 0].plot(X, [r["B_frac"] for r in rs], color=c, marker="o", ms=3.5, lw=1.4, label=lab)
        axs[0, 1].plot(X, [r["KL_to_target"] for r in rs], color=c, marker="o", ms=3.5, lw=1.4)
        axs[1, 0].plot(X, [r["bias_cost"] for r in rs], color=c, marker="o", ms=3.5, lw=1.4)
        if not m.js["args"].get("helper_exact"):
            hb_ = [r["helper_err_before"] for r in rs]
            ha = [r.get("helper_err_after", np.nan) for r in rs]
            axs[1, 1].plot(X, hb_, color=c, marker="o", ms=3.5, lw=1.4)
            axs[1, 1].plot(X, ha, color=c, marker="s", ms=3.5, lw=1.0, ls="--")
    axs[0, 0].axhline(grid["piB"], color=INK, ls="--", lw=1, label="π(B) (c = ∞)")
    axs[0, 0].axhline(grid["a0.5_rhoB"], color=INK2, ls=":", lw=1, label="ρ_a(B) at c = 1 (a = 0.5)")
    axs[1, 0].axhline(grid["KL_pi_pT"], color=INK, ls="--", lw=1,
                      label=f"minimum bias cost KL(π‖p_T) = {grid['KL_pi_pT']:.4f} (c = ∞)")
    axs[1, 0].axhline(grid["a0.5_KL_rho_pT"], color=INK2, ls=":", lw=1,
                      label=f"minimum at c = 1: {grid['a0.5_KL_rho_pT']:.4f}")
    axs[0, 1].axhline(0.05, color=INK, ls="--", lw=1, label="0.05 nats (scorecard KL threshold)")
    axs[1, 1].plot([], [], color=INK2, marker="o", lw=1.4, label="before the refit (helper of the previous round)")
    axs[1, 1].plot([], [], color=INK2, marker="s", lw=1.0, ls="--", label="after the refit on this round's paths")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h[:5], l[:5], loc="lower center", ncol=5, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.03))
    for ax in axs.flat:
        ax.set_yscale("log")
        ax.set_xlabel("training force calls (cumulative, end of each round)")
        style(ax)
        hh, ll = ax.get_legend_handles_labels()
        keep = [(a, b) for a, b in zip(hh, ll) if b not in l[:5]]
        if keep:
            ax.legend(*zip(*keep), fontsize=6.5, frameon=False, loc="lower left" if ax is axs[1, 1] else "best")
    axs[0, 0].set_ylabel("fraction of 4,096 forward\npaths ending in B")
    axs[0, 1].set_ylabel("KL to this round's exact drift\nu*_c (nats; c = 1 or ∞)")
    axs[1, 0].set_ylabel("bias cost (β/4) E∫|u|² dt (nats)")
    axs[1, 1].set_ylabel("helper error vs physical reversal\n(β/4) E∫|Δ|² dt (nats)")
    fig.suptitle("Readouts at the end of each round (4,096 fresh forward paths), against training cost; seed 0",
                 fontsize=10.5, color=INK)
    fig.tight_layout()
    save(fig, out, "fig02_rounds.png")


def fig_helper(models, out):
    fig, axs = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    H = 2000
    for i, (lab, m) in enumerate(models):
        if m.js["args"].get("helper_exact"):
            continue
        cv = m.js["curves"]
        hp = cv["helper_probes"]
        axs[0].plot([p["step"] for p in hp], [p["helper_err"] for p in hp], color=SERIES[i], lw=1.4, marker="o",
                    ms=2.5, label=lab)
        x, y = roll(np.asarray(cv["helper_loss"]) - 1.0, 200)
        axs[1].plot(x, y, color=SERIES[i], lw=1.4, label=lab)
    axs[1].axhline(0, color=INK, ls="--", lw=1, label="noise floor of the one-step regression (loss = 1)")
    axs[0].set_yscale("log")
    axs[0].set_ylabel("helper error vs physical\nreversal (nats, 512 paths)")
    axs[1].set_ylabel("helper regression loss − 1\n(200-step mean)")
    axs[1].set_xlabel("helper optimiser step (2,000 per refit, 6 refits: after rounds 1-6)")
    for ax in axs:
        style(ax)
        round_lines(ax, 6, H)
        ax.legend(fontsize=7, frameon=False, loc="upper right")
    fig.suptitle("Helper refits by one-step maximum likelihood on each round's 4,096 end-of-round forward paths",
                 fontsize=10.5, color=INK)
    fig.tight_layout()
    save(fig, out, "fig03_helper.png")


def fig_endpoint(D, out, d, edges):
    x, pi, pT, xs = d["x"], d["pi"], d["pT"], float(d["x_saddle"])
    w = edges[1] - edges[0]
    piH = np.histogram(x, bins=edges, weights=pi)[0]
    pTH = np.histogram(x, bins=edges, weights=pT)[0]
    mid = 0.5 * (edges[1:] + edges[:-1])
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    axs[0].plot(mid, piH / w, color=INK, lw=2.2, label="target π(x)")
    axs[0].plot(mid, pTH / w, color=INK2, lw=1.4, ls=":", label="physics p_T(x|A)")
    for i, (lab, dd) in enumerate(D):
        h = np.histogram(dd["xT"], bins=edges)[0] / len(dd["xT"])
        col = SERIES[i] if lab != EXACT_LABEL else "#999999"
        axs[0].plot(mid, np.where(h > 0, h / w, np.nan), color=col, lw=1.1, drawstyle="steps-mid",
                    label=f"{lab}: B = {np.mean(dd['xT'] > xs):.4f}")
    e2 = edges[::2]
    m2 = 0.5 * (e2[1:] + e2[:-1])
    pi2 = np.histogram(x, bins=e2, weights=pi)[0]
    ok = pi2 > 2e-4
    for i, (lab, dd) in enumerate(D):
        if lab not in ("default c schedule, Brownian pin", "certificate, OU pin", EXACT_LABEL):
            continue
        col = SERIES[i] if lab != EXACT_LABEL else "#888888"
        h2 = np.histogram(dd["xT"], bins=e2)[0] / len(dd["xT"])
        axs[1].plot(m2, np.where(ok, h2 / np.maximum(pi2, 1e-300), np.nan), color=col, lw=1.3,
                    drawstyle="steps-mid", label=lab)
    nn = len(D[0][1]["xT"])
    se = np.sqrt(pi2 * (1 - pi2) / nn) / np.maximum(pi2, 1e-300)
    axs[1].fill_between(m2[ok], 1 - 2 * se[ok], 1 + 2 * se[ok], color="#dddddd", step="mid",
                        label=f"±2 SE of a bin ({nn:,} paths)")
    axs[1].axhline(1, color=INK, lw=1)
    axs[0].set_yscale("log")
    axs[0].set_ylim(1e-5, 5)
    axs[1].set_ylim(0, 2.2)
    axs[0].set_ylabel("density of X_T")
    axs[1].set_ylabel(f"histogram / π per bin (bin width {e2[1] - e2[0]:g};\nbins with π mass > 2e-4)")
    for ax, bw in zip(axs, (w, e2[1] - e2[0])):
        ax.axvline(xs, color=INK2, ls=":", lw=0.8)
        ax.set_xlabel(f"x_T (bin width {bw:g}; dotted: barrier top, B to its right)")
        style(ax)
        ax.legend(fontsize=6.5, frameon=False)
    fig.suptitle(f"Endpoint distribution of the final forward, {nn:,} fresh paths per model, against the target π",
                 fontsize=10.5, color=INK)
    fig.tight_layout()
    save(fig, out, "fig04_endpoint.png")


def fig_marginals(D, out, d, edges, ks, P, Q):
    mid = 0.5 * (edges[1:] + edges[:-1])
    w = edges[1] - edges[0]
    t = ks * float(d["dt"])
    pick = {lab: dd for lab, dd in D}
    panels = [("physics p_t(x|A) (grid)", P / w), ("exact target q_t(x) (grid)", Q / w),
              ("certificate, OU pin (2e4 paths)", pick["certificate, OU pin"]["H"] / w),
              ("default c schedule, Brownian pin (2e4 paths)", pick["default c schedule, Brownian pin"]["H"] / w)]
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.4), sharey=True)
    norm = LogNorm(vmin=1e-3, vmax=5)
    for ax, (title, Z) in zip(axs, panels):
        im = ax.pcolormesh(mid, t, np.where(Z > 0, Z, np.nan), norm=norm, cmap=SEQ, shading="auto")
        ax.axvline(float(d["x_saddle"]), color=INK2, lw=0.8, ls=":")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("x")
        style(ax, grid=False)
    axs[0].set_ylabel("time t")
    cb = fig.colorbar(im, ax=axs, shrink=0.9, pad=0.01)
    cb.set_label("density of X_t (log scale)", color=INK2, fontsize=8)
    fig.suptitle("Time marginals from A: physics, the exact minimum-bias target, and two learned forwards "
                 "(dotted: barrier top)", fontsize=10.5, color=INK, y=1.02)
    save(fig, out, "fig05_marginals.png")

    # mass in B over time
    fig, ax = plt.subplots(1, 1, figsize=(9, 4.4))
    x, xs = d["x"], float(d["x_saddle"])
    # B mass from the grid nodes themselves (x > x_saddle, as for the learned paths), not from the plotting bins
    pi, logr, logH = d["pi"], d["logr"], d["logH_a1"]
    iA = int(np.argmin(np.abs(x - float(d["A"]))))
    nodeB = x > xs
    PB, QB = [], []
    for k in ks:
        p = np.where(np.isfinite(logr[k]), np.exp(np.nan_to_num(logr[k], nan=-np.inf)), 0.0) * pi
        PB.append(p[nodeB].sum())
        QB.append((p * np.exp(logH[k] - logH[0, iA]))[nodeB].sum())
    PB, QB = np.array(PB), np.array(QB)
    ax.plot(t, QB, color=INK, lw=2.2, label="exact target Q(X_t ∈ B) (grid)")
    ax.plot(t, PB, color=INK2, lw=1.4, ls=":", label="physics P(X_t ∈ B | A) (grid)")
    tt = np.arange(len(D[0][1]["B_t"])) * float(d["dt"])
    for i, (lab, dd) in enumerate(D):
        if lab == EXACT_LABEL:
            continue
        ax.plot(tt, dd["B_t"], color=SERIES[i], lw=1.2, label=lab)
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 0.3)
    ax.set_xlabel("time t")
    ax.set_ylabel("mass in B at time t")
    style(ax)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_title("When the mass crosses: share of paths in B over time (learned: 2e4 fresh paths each)", fontsize=10)
    save(fig, out, "fig06_B_over_time.png")
    NUM["B_t_exact_at"] = {f"{tv:g}": float(QB[np.argmin(np.abs(t - tv))]) for tv in (0.5, 1.0, 1.5, 2.0)}
    NUM["B_t_physics_at"] = {f"{tv:g}": float(PB[np.argmin(np.abs(t - tv))]) for tv in (0.5, 1.0, 1.5, 2.0)}
    NUM["B_t_learned_over_exact"] = {lab: {f"{tv:g}": float(dd["B_t"][int(round(tv / float(d["dt"])))] /
                                                         QB[np.argmin(np.abs(t - tv))]) for tv in (0.5, 0.75, 1.0, 1.5)}
                                     for lab, dd in D if lab != EXACT_LABEL}


def fig_logw(D, models, out, d, dev):
    x, pi, pT, xs = d["x"], d["pi"], d["pT"], float(d["x_saddle"])
    ref = np.log(pT / pi)
    order = ["default c schedule, Brownian pin", "certificate, Brownian pin", "certificate, OU pin",
             "certificate, exact helper", EXACT_LABEL]
    pick = {lab: dd for lab, dd in D}
    mods = {lab: m for lab, m in models}
    fig, axs = plt.subplots(1, 5, figsize=(19, 4.3), sharey=True)
    rng = np.random.default_rng(0)
    NUM["logw_spread"] = {}
    for ax, lab in zip(axs, order):
        dd = pick[lab]
        i = rng.choice(len(dd["xT"]), 4000, replace=False)
        col = SERIES[[l for l, _ in REP].index(lab)] if lab != EXACT_LABEL else "#888888"
        ax.scatter(dd["xT"][i], dd["logw"][i], s=2, color=col, alpha=0.35, lw=0)
        m = (x > -1.9) & (x < 1.6) & (pi > 1e-7)
        # the exact relation at the optimum: log w = log p_T(x_T|A) - log pi(x_T) (+ log Z, = 0 at c = inf)
        ax.plot(x[m], ref[m], color=INK, lw=1.4, label="log(p_T(x|A)/π(x)) (grid)")
        if lab in mods and mods[lab].gnet is not None:
            with torch.no_grad():
                g = mods[lab].gnet(torch.tensor(x[m], device=dev)).cpu().numpy()
                gi = mods[lab].gnet(torch.tensor(dd["xT"], device=dev)).cpu().numpy()
            cst = np.mean(dd["logw"] - gi)
            ax.plot(x[m], g + cst, color="#b3261e", lw=1.2, ls="--", label="g(x) + best constant")
        # spread of log w about its endpoint mean: 40 quantile bins, as the trainer's readout
        q = np.quantile(dd["xT"], np.linspace(0, 1, 41))
        b = np.clip(np.searchsorted(q[1:-1], dd["xT"], side="right"), 0, 39)
        mu = np.bincount(b, weights=dd["logw"], minlength=40) / np.maximum(np.bincount(b, minlength=40), 1)
        spr = float(np.std(dd["logw"] - mu[b]))
        # residual about the grid relation itself (no binning): log w - log(p_T/pi)(x_T), constant removed
        res = dd["logw"] - np.interp(dd["xT"], x, ref)
        rms = float(np.std(res))
        q99 = float(np.quantile(np.abs(res - np.median(res)), 0.99))
        NUM["logw_spread"][lab] = dict(binned=spr, about_grid=rms, abs_dev_q99=q99,
                                       frac_below_m16=float(np.mean(dd["logw"] < -16)),
                                       frac_below_m9=float(np.mean(dd["logw"] < -9)), min=float(dd["logw"].min()),
                                       frac_below_m16_xT_gt_1p4=float(np.mean(dd["xT"][dd["logw"] < -16] > 1.4))
                                       if np.any(dd["logw"] < -16) else None)
        ax.set_title(f"{lab}\nbinned {spr:.3f} nats\nabout the grid curve {rms:.3f} nats", fontsize=8.3)
        ax.axvline(xs, color=INK2, ls=":", lw=0.8)
        ax.set_xlabel("x_T")
        ax.set_ylim(-9, 4)
        style(ax)
        ax.legend(fontsize=6.5, frameon=False, loc="lower left")
    axs[0].set_ylabel("log w = log P_phys(τ) − log P_F(τ)  (nats)")
    fig.suptitle("Path log-weights against the endpoint (4,000 of 2e4 fresh paths per model). Physical bridges make "
                 "log w a function of x_T alone; the certificate penalises the vertical spread", fontsize=10,
                 color=INK, y=1.04)
    save(fig, out, "fig07_logw.png")


def redraw_pooled(out, dev, gt, n_draw=10, n=20000):
    """B fraction of the saved final forward of every pooled run (learned, exact, --n_fit 16384), n_draw x n fresh
    paths with distinct seeds per run, against the trainer's own 2e4-path evaluation."""
    res = {}
    for name, stems in (("learned", rt.POOL_LEARNED), ("exact", rt.POOL_EXACT), ("fit4x", rt.POOL_FIT4X)):
        for stem in stems:
            idx = len(res)
            mo = Model(stem, dev, gt)
            step = (lambda net: (lambda x, k: net(x, torch.full_like(x, k * gt.dt))))(mo.fwd)
            Bs = []
            for s_ in range(n_draw):
                torch.manual_seed(7919 * (idx + 1) + 104729 * s_)
                xs_, _ = mo.R.sample_forward(step, n)
                Bs.append(float((xs_[:, -1] > gt.xs).double().mean()))
                del xs_
            res[stem] = dict(group=name, json=mo.js["final"]["B_frac"], fresh=Bs)
            print(stem, name, round(mo.js["final"]["B_frac"], 4), round(float(np.mean(Bs)), 4), flush=True)
    json.dump(res, open(os.path.join(out, "redraw_B_indep.json"), "w"), indent=1)
    # dt = 1e-3 runs on their own grid, and the exact control there and on the base grid, through the same draws
    res = {}
    for stem in ("w5_dec02/R2_dt1e-3_s2", "w5_dec02/R2_dt1e-3_s3", "w4_dec02/Rstar_dt1e-3_s3", "exact_dt1e-3",
                 "exact_dt2e-3"):
        path = ROOT + ("/gt_adw_b5_T2.npz" if stem == "exact_dt2e-3" else "/gt_adw_b5_T2_dt1e-3.npz")
        g2 = hb.GT(path, dev)
        if stem.startswith("exact"):
            R = hb.Run(g2, SimpleNamespace(pin="bb"))
            step = (lambda G: (lambda x, k: G.interp("ustar_a1", x, torch.tensor(k, device=dev))))(g2)
            js = None
        else:
            mo = Model(stem, dev, g2)
            R, js = mo.R, mo.js
            step = (lambda net, G: (lambda x, k: net(x, torch.full_like(x, k * G.dt))))(mo.fwd, g2)
        Bs = []
        for s_ in range(n_draw):
            torch.manual_seed(424242 + 1009 * s_ + 7 * len(res))
            xs_, _ = R.sample_forward(step, n)
            Bs.append(float((xs_[:, -1] > g2.xs).double().mean()))
            del xs_
        res[stem] = dict(json=js["final"]["B_frac"] if js else None, fresh=Bs)
        print(stem, round(float(np.mean(Bs)), 5), flush=True)
    json.dump(res, open(os.path.join(out, "redraw_B_dt.json"), "w"), indent=1)


def fig_Bstrip(out):
    """B mass per run: the trainer's own final evaluation (2e4 paths) for every 1D base-grid family, and for the three
    pooled groups also an independent redraw from the saved forward (10 x 2e4 paths, distinct seeds per run;
    redraw_B_indep.json, written by redraw_pooled())."""
    redraw = json.load(open(os.path.join(out, "redraw_B_indep.json")))
    groups = [("certificate, OU pin,\nlearned helper", rt.POOL_LEARNED, SERIES[3]),
              ("certificate,\nexact helper*", rt.POOL_EXACT, SERIES[4]),
              ("certificate, OU pin,\n--n_fit 16384", rt.POOL_FIT4X, "#b07a00")]
    bb, fin = [], []
    for p in sorted(glob.glob(f"{ROOT}/w*_*/*_s*.json")):
        if "w7_2d" in p or "nd_" in p:
            continue
        dj = json.load(open(p))
        if "final" not in dj:
            continue
        a = dj["args"]
        if not a["gt"].endswith("gt_adw_b5_T2.npz") or a.get("noise") != "helper" or a.get("helper_steps", 1) == 0:
            continue
        stem = os.path.relpath(p, ROOT).replace("\\", "/")[:-5]
        if a.get("helper_exact"):
            continue
        if a.get("cert", 0) > 0 and a.get("pin") in ("bb", None):
            bb.append(stem)
        elif a.get("cert", 0) == 0 and a.get("pin") in ("bb", None):
            fin.append(stem)
    groups += [("certificate, Brownian pin\n(every arm)", bb, SERIES[2]),
               ("default c schedule,\nBrownian pin (every arm)", fin, SERIES[0])]
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw=dict(width_ratios=[1.25, 1]))
    rng = np.random.default_rng(1)
    NUM["Bstrip"] = {}
    for gi, (name, stems, col) in enumerate(groups):
        LB, LI, LIse, LF = [], [], [], []
        for s in stems:
            dj = json.load(open(f"{ROOT}/{s}.json"))
            f, g = dj["final"], dj["grid"]
            LB.append(math.log(f["B_frac"] / g["piB"]))
            LI.append(math.log(max(f["IS_pTB"], 1e-9) / g["pTB"]))
            LIse.append(f["IS_pTB_se"] / max(f["IS_pTB"], 1e-12))
            if s in redraw:
                LF.append(math.log(np.mean(redraw[s]["fresh"]) / g["piB"]))
        LB, LI, LF = np.array(LB), np.array(LI), np.array(LF)
        key = name.replace("\n", " ")
        jit = rng.uniform(-0.12, 0.12, len(LB))
        x0 = gi - 0.17 if len(LF) else gi
        axs[0].scatter(x0 + jit, LB, s=18, facecolors="none", edgecolors=col, lw=1.0,
                       label="trainer's evaluation, 2e4 paths per run" if gi == 0 else None)
        se = LB.std(ddof=1) / math.sqrt(len(LB))
        axs[0].errorbar(x0 + 0.17, LB.mean(), yerr=se, fmt="D", ms=5, mfc="white", mec=INK, color=INK, capsize=3,
                        lw=1, label="mean ± SE over runs (2e4 evaluation)" if gi == 0 else None)
        NUM["Bstrip"][key] = dict(n=len(LB), mean=float(LB.mean()), se=float(se), min=float(LB.min()),
                                  max=float(LB.max()))
        if len(LF):
            axs[0].scatter(gi + 0.12 + jit, LF, s=18, color=col, lw=0,
                           label="independent redraw, 2e5 paths per run" if gi == 0 else None)
            sef = LF.std(ddof=1) / math.sqrt(len(LF))
            axs[0].errorbar(gi + 0.38, LF.mean(), yerr=sef, fmt="D", ms=5, color=INK, capsize=3, lw=1,
                            label="mean ± SE over runs (2e5 redraw)" if gi == 0 else None)
            NUM["Bstrip"][key].update(redraw_mean=float(LF.mean()), redraw_se=float(sef),
                                      redraw_sd=float(LF.std(ddof=1)))
        axs[1].errorbar(gi + jit, LI, yerr=2 * np.array(LIse), fmt="o", ms=3.5, color=col, alpha=0.85, lw=0.8)
    axs[0].axhspan(-2 * 0.023, 2 * 0.023, color="#ececec", zorder=0, label="±2 SE of one run at 2e4 paths")
    axs[0].axhspan(-2 * 0.0073, 2 * 0.0073, color="#d6d6d6", zorder=0, label="±2 SE of one run at 2e5 paths")
    axs[1].axhline(0, color=INK, lw=1)
    axs[0].axhline(0, color=INK, lw=1)
    for ax in axs:
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g[0] for g in groups], fontsize=7.2, rotation=18, ha="right")
        style(ax)
    axs[0].set_ylabel("log(B fraction / π(B))")
    axs[0].set_ylim(-1.2, 0.85)
    axs[1].set_ylabel("log(IS estimate / grid p_T(B|A)), ±2 SE")
    axs[1].set_ylim(-1.0, 1.0)
    axs[0].legend(fontsize=6.8, frameon=False, loc="lower left")
    axs[0].set_title("B mass of the final forward, one dot per run (one run at −2.0 is off the axis)", fontsize=9.5)
    axs[1].set_title("Reweighted estimate of physics' P(X_T ∈ B | A), trainer's evaluation", fontsize=9.5)
    fig.suptitle("1D base grid (T = 2, dt = 2e-3), helper noising and refits; *exact-helper runs mix Brownian- and "
                 "OU-pin flags (the pin enters only where the grid reversal is undefined)", fontsize=9.5, color=INK,
                 y=1.02)
    save(fig, out, "fig08_B_and_IS.png")


def fig_g(out):
    rows = [("certificate, OU pin (w3 cert_ou s0)", "w3_dec02/cert_ou_s0"),
            ("certificate, OU pin, lowest g ratio (w8 R2 s5)", "w8_dec03/R2_s5"),
            ("certificate, Brownian pin (w3 cert_bb_ref s1)", "w3_dec02/cert_bb_ref_s1"),
            ("certificate, exact helper (w3 cert_exact s0)", "w3_dec02/cert_exact_s0")]
    res = [g_readout.readout(f"{ROOT}/{s}.json") for _, s in rows]
    r0 = res[0]
    x, pi, pT, xs = r0["x"], r0["pi"], r0["pT"], r0["xs"]
    h = x[1] - x[0]
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.5), gridspec_kw=dict(width_ratios=[1.2, 1.2, 0.9]))
    tgt = np.log(pT / pi)
    axs[0].plot(x, tgt - np.sum(pi * tgt), color=INK, lw=2.2, label="grid log(p_T(x|A)/π(x)), π-centred")
    axs[1].semilogy(x, pT / h, color=INK, lw=2.2, label="grid p_T(x|A)")
    for (lab, _), r, c, ls in zip(rows, res, [SERIES[3], SERIES[3], SERIES[2], SERIES[4]], ["-", "--", "-", "-"]):
        axs[0].plot(x, r["gx"] - np.sum(pi * r["gx"]), color=c, lw=1.3, ls=ls, label=lab)
        axs[1].semilogy(x, r["q"] / h, color=c, lw=1.3, ls=ls,
                        label=f"{lab}: P(B) ratio {r['pB_g'] / r['pB_grid']:.2f}")
    axs[0].set_ylim(-6, 1.5)
    axs[1].set_ylim(1e-6, 5)
    axs[0].set_ylabel("log ratio (nats), π-weighted mean removed")
    axs[1].set_ylabel("density of X_T from A: q_g ∝ π e^g")
    for ax in axs[:2]:
        ax.axvline(xs, color=INK2, ls=":", lw=0.8)
        ax.set_xlabel("x (dotted: barrier top)")
        style(ax)
        ax.legend(fontsize=6.5, frameon=False, loc="lower left")
    grp = [("learned helper,\nOU pin (12 runs)", rt.POOL_LEARNED), ("exact helper\n(10 runs)", rt.POOL_EXACT),
           ("Brownian pin\n(4 runs)", ["w3_dec02/cert_bb_ref_s0", "w3_dec02/cert_bb_ref_s1", "w4_dec02/Rstar_s2",
                                       "w4_dec02/Rstar_s3"])]
    rng = np.random.default_rng(2)
    NUM["g_ratio"] = {}
    for gi, (name, stems) in enumerate(grp):
        v = np.array([(lambda r: r["pB_g"] / r["pB_grid"])(g_readout.readout(f"{ROOT}/{s}.json")) for s in stems])
        axs[2].scatter(gi + rng.uniform(-0.15, 0.15, len(v)), v, s=18, color=SERIES[[3, 4, 2][gi]], lw=0)
        NUM["g_ratio"][name.replace("\n", " ")] = dict(n=len(v), min=float(v.min()), max=float(v.max()),
                                                        mean=float(v.mean()))
    axs[2].axhline(1, color=INK, lw=1)
    axs[2].set_xticks(range(3))
    axs[2].set_xticklabels([g[0] for g in grp], fontsize=7.5)
    axs[2].set_ylabel("P(X_T ∈ B | A) from g / grid value")
    style(axs[2])
    fig.suptitle("The certificate's endpoint function g as a readout of physics' transition density: "
                 "p_T(x|A) ≈ π(x) e^g(x), normalised on the grid", fontsize=10.5, color=INK, y=1.02)
    save(fig, out, "fig09_g_readout.png")


def fig_drift(models, out, d, dev, ts=(0.2, 0.6, 1.0, 1.4, 1.8)):
    x = d["x"]
    m = (x > -1.85) & (x < 1.6)
    xx = x[m]
    dt = float(d["dt"])
    X = torch.tensor(xx, device=dev)
    pi = d["pi"]
    logr, logH = d["logr"], d["logH_a1"]
    iA = int(np.argmin(np.abs(x - float(d["A"]))))
    fig, axs = plt.subplots(1, len(ts), figsize=(19, 4.2), sharey=True)
    for j, (ax, tv) in enumerate(zip(axs, ts)):
        k = int(round(tv / dt))
        q = np.exp(np.nan_to_num(logr[k], nan=-np.inf)) * pi * np.exp(logH[k] - logH[0, iA]) / (x[1] - x[0])
        low = q[m] < 1e-3
        ax.fill_between(xx, -6, 6, where=low, color="#f1f1f1", step="mid", lw=0)
        ax.plot(xx, d["ustar_a1"][k][m], color=INK, lw=2.2, label="exact u*")
        for i, (lab, mo) in enumerate(models):
            ax.plot(xx, mo.u(X, torch.full_like(X, k * dt)).cpu().numpy(), color=SERIES[i], lw=1.1, label=lab)
        ax.axvline(float(d["x_saddle"]), color=INK2, ls=":", lw=0.8)
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.set_ylim(-4, 5)
        ax.set_title(f"t = {tv:g}", fontsize=9.5)
        ax.set_xlabel("x")
        style(ax)
    axs[0].set_ylabel("bias drift u(x, t) (x per unit time)")
    axs[-1].legend(fontsize=6.5, frameon=False, loc="upper right")
    fig.suptitle("Learned bias drift against the exact minimum-bias drift u* at five times; grey bands: where the "
                 "exact target density is below 1e-3 (few paths go there)", fontsize=10, color=INK, y=1.03)
    save(fig, out, "fig10_drift_slices.png")

    # error maps over (x, t), masked to where the target puts density
    tg = d["tgrid"][:-1]
    TT = torch.tensor(tg, device=dev)[:, None].expand(-1, len(xx))
    XX = X[None, :].expand(len(tg), -1)
    qmap = np.stack([np.exp(np.nan_to_num(logr[k], nan=-np.inf))[m] * pi[m] * np.exp(logH[k][m] - logH[0, iA])
                     / (x[1] - x[0]) for k in range(len(tg))])
    qmap[0] = 0.0
    mask = qmap < 1e-3
    mask[0] = False
    panels = [("exact u*(x, t)", d["ustar_a1"][:-1, m])]
    for lab, mo in models:
        if lab in ("default c schedule, Brownian pin", "certificate, Brownian pin", "certificate, OU pin",
                   "certificate, exact helper"):
            with torch.no_grad():
                panels.append((f"error u − u*: {lab}", mo.fwd(XX, TT).cpu().numpy() - d["ustar_a1"][:-1, m]))
    fig, axs = plt.subplots(1, len(panels), figsize=(4.0 * len(panels), 4.2), sharey=True)
    for j, (ax, (title, Z)) in enumerate(zip(axs, panels)):
        Zm = np.where(mask, np.nan, Z) if j > 0 else Z
        vmax = 2.5 if j == 0 else 1.5
        im = ax.pcolormesh(xx, tg, np.clip(Zm, -vmax, vmax), cmap=DIVERGING, vmin=-vmax, vmax=vmax, shading="auto")
        ax.axvline(float(d["x_saddle"]), color=INK2, lw=0.8, ls=":")
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel("x")
        style(ax, grid=False)
        fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    axs[0].set_ylabel("time t")
    fig.suptitle("Exact drift (left, colour ±2.5) and each learned drift's error (colour ±1.5; blank where the exact "
                 "target density is below 1e-3)", fontsize=10, color=INK, y=1.03)
    save(fig, out, "fig11_drift_error.png")


def fig_potential(models, out, d, dev, ts=(0.2, 1.0, 1.8)):
    x = d["x"]
    m = (x > -1.75) & (x < 1.5)
    xx = x[m]
    h = x[1] - x[0]
    dt = float(d["dt"])
    Ux = hb.U(torch.tensor(xx)).numpy()
    X = torch.tensor(xx, device=dev)
    pick = {lab: mo for lab, mo in models}
    xs = float(d["x_saddle"])
    fig, axs = plt.subplots(1, len(ts), figsize=(16, 4.3), sharey=True)
    NUM["barrier"] = {}

    def eff(u):
        V = -np.concatenate([[0.0], np.cumsum(0.5 * (u[1:] + u[:-1]) * h)])  # V = -int u dx
        W = (Ux + V) * 5.0 / 1.0                                              # in units of kT (beta = 5)
        return W - W[xx < xs].min()

    for ax, tv in zip(axs, ts):
        k = int(round(tv / dt))
        ax.plot(xx, (Ux - Ux[xx < xs].min()) * 5.0, color="#bbbbbb", lw=2.0, label="physics βU")
        We = eff(d["ustar_a1"][k][m])
        ax.plot(xx, We, color=INK, lw=2.2, label="exact β(U + V*)")
        # effective barrier: highest point of the curve between A and x = 0.6, above the A-basin minimum (kT);
        # B-side well depth: lowest point for x > xs, against the same zero
        band = (xx > float(d["A"])) & (xx < 0.6)
        Bside = xx > xs

        def summ(Wc):
            return dict(barrier_kT=float(Wc[band].max()), x_barrier=float(xx[band][np.argmax(Wc[band])]),
                        B_min_kT=float(Wc[Bside].min()))

        rec = {"physics": summ((Ux - Ux[xx < xs].min()) * 5.0), "exact": summ(We)}
        for lab, col in (("certificate, OU pin", SERIES[3]), ("default c schedule, Brownian pin", SERIES[0]),
                         ("certificate, Brownian pin", SERIES[2])):
            W = eff(pick[lab].u(X, torch.full_like(X, k * dt)).cpu().numpy())
            ax.plot(xx, W, color=col, lw=1.2, label=f"learned: {lab}")
            rec[lab] = summ(W)
        NUM["barrier"][f"t={tv:g}"] = rec
        ax.axvline(xs, color=INK2, ls=":", lw=0.8)
        ax.set_ylim(-14, 14)
        ax.set_title(f"t = {tv:g}", fontsize=9.5)
        ax.set_xlabel("x")
        style(ax)
    axs[0].set_ylabel("effective potential β(U + V), V = −∫u dx\n(kT units, zero at the A-basin minimum)")
    axs[-1].legend(fontsize=6.5, frameon=False, loc="lower left")
    fig.suptitle("The bias as a time-dependent potential: in 1D every drift is a gradient, so u = −∂V/∂x; "
                 "the forward feels U + V", fontsize=10, color=INK, y=1.03)
    save(fig, out, "fig12_bias_potential.png")


def fig_reversal(models, out, d, dev, ts=(0.2, 1.0, 1.9)):
    x = d["x"]
    m = (x > -1.85) & (x < 1.6)
    xx = x[m]
    dt = float(d["dt"])
    X = torch.tensor(xx, device=dev)
    pick = {lab: mo for lab, mo in models}
    A = float(d["A"])
    Hc = 12 * A ** 2 - 4
    b = hb.bfun(torch.tensor(xx)).numpy()
    fig, axs = plt.subplots(2, len(ts), figsize=(16, 7.6), sharex=True)
    for j, tv in enumerate(ts):
        k = int(round(tv / dt))
        ax = axs[0, j]
        ax.plot(xx, d["rev_star"][k][m], color=INK, lw=2.4, label="exact physical reversal rev*")
        ax.plot(xx, -(xx - A) / tv, color="#9a9a9a", lw=1.2, ls=":", label="Brownian pin −(x − A)/t (default)")
        ax.plot(xx, b - 2 * Hc * (xx - A) / np.expm1(2 * Hc * tv), color="#9a9a9a", lw=1.2, ls="--",
                label="OU pin b(x) − 2H(x − A)/expm1(2Ht) (default)")
        for lab, col in (("certificate, Brownian pin", SERIES[2]), ("certificate, OU pin", SERIES[3])):
            mo = pick[lab]
            T_ = torch.full_like(X, tv)
            with torch.no_grad():
                rv = (mo.R.pin(X, T_) + mo.helper(X, T_)).cpu().numpy()
            ax.plot(xx, rv, color=col, lw=1.3, label=f"learned helper: {lab}")
        ax.set_ylim(-15, 15)
        ax.set_title(f"helper backward drift at t = {tv:g}", fontsize=9.5)
        ax2 = axs[1, j]
        ax2.plot(xx, d["ustar_a1"][k][m], color=INK, lw=2.2, label="exact u*")
        for lab, col in (("certificate, Brownian pin", SERIES[2]), ("certificate, OU pin", SERIES[3])):
            ax2.plot(xx, pick[lab].u(X, torch.full_like(X, k * dt)).cpu().numpy(), color=col, lw=1.2,
                     label=f"forward: {lab}")
        ax2.set_ylim(-4, 5)
        ax2.set_title(f"forward bias drift at t = {tv:g}", fontsize=9.5)
        ax2.set_xlabel("x")
        for a_ in (ax, ax2):
            a_.axvline(float(d["x_saddle"]), color=INK2, ls=":", lw=0.8)
            a_.axvline(A, color=INK2, ls="--", lw=0.6)
            style(a_)
    axs[0, 0].set_ylabel("backward drift (x per unit time)")
    axs[1, 0].set_ylabel("forward bias drift u")
    axs[0, -1].legend(fontsize=6.5, frameon=False, loc="lower left")
    axs[1, -1].legend(fontsize=6.5, frameon=False, loc="upper right")
    fig.suptitle("Where the helper has no data it falls back to its pin. The Brownian pin's fallback is not physical "
                 "on the walls; the OU pin's is (dashed: A, dotted: barrier top)", fontsize=10, color=INK, y=1.01)
    fig.tight_layout()
    save(fig, out, "fig13_helper_reversal.png")


def fig_dscale(out):
    W = f"{ROOT}/w9_nd_dec03"

    def get(arm, s):
        p = f"{W}/{arm}_s{s}.json"
        return json.load(open(p)) if os.path.exists(p) else None

    fig, axs = plt.subplots(1, 3, figsize=(17, 4.5))
    dims = [2, 8, 32]
    NUM["dscale"] = {}
    for kind, col, lab in (("ou", SERIES[3], "learned helper, OU pin"), ("exact", SERIES[4], "exact helper"),
                           ("bb", SERIES[2], "learned helper, Brownian pin")):
        for s in (0, 1):
            xs_, ks_, crash = [], [], []
            for dm in dims:
                dj = get(f"d{dm}_{kind}", s)
                if dj is None:
                    if os.path.exists(f"{W}/d{dm}_{kind}_s{s}.log"):
                        crash.append(dm)
                    continue
                xs_.append(dm * (1 + (s - 0.5) * 0.06))
                ks_.append(dj["final"]["KL_to_target"])
                NUM["dscale"][f"d{dm}_{kind}_s{s}"] = {k: dj["final"].get(k) for k in
                                                       ("KL_to_target", "helper_err_e", "helper_err_perp",
                                                        "u_extra_rms", "u_extra_rms_exact", "orth_frac",
                                                        "B_frac")}
            axs[0].plot(xs_, ks_, color=col, marker="o", ms=5, lw=1.2, label=lab if s == 0 else None)
            for dm in crash:
                axs[0].scatter([dm * (1 + (s - 0.5) * 0.06)], [8], marker="x", s=50, color=col,
                               label="no final json (crashed)" if (kind == "bb" and s == 0 and dm == crash[0])
                               else None)
    axs[0].axhline(0.05, color=INK, ls="--", lw=1, label="0.05 nats")
    axs[0].set_yscale("log")
    axs[0].set_ylabel("KL of the final forward to the exact drift (nats)")
    for s in (0, 1):
        e, p, ue, ux, dd = [], [], [], [], []
        for dm in dims:
            dj = get(f"d{dm}_ou", s)
            dx = get(f"d{dm}_exact", s)
            f = dj["final"]
            e.append(f["helper_err_e"])
            p.append(f["helper_err_perp"])
            dd.append(dm * (1 + (s - 0.5) * 0.06))
            if dm > 2:
                ue.append(f["u_extra_rms"])
                ux.append(dx["final"]["u_extra_rms"] if dx else np.nan)
        axs[1].plot(dd, e, color=SERIES[0], marker="o", lw=1.2, label="along e (reactive direction)" if s == 0 else None)
        axs[1].plot(dd, p, color=SERIES[1], marker="s", lw=1.2, label="on the d − 1 complement" if s == 0 else None)
        axs[2].plot(dd[1:], ue, color=SERIES[3], marker="o", lw=1.2, label="learned helper, OU pin" if s == 0 else None)
        axs[2].plot(dd[1:], ux, color=SERIES[4], marker="s", lw=1.2, label="exact helper" if s == 0 else None)
    axs[1].set_yscale("log")
    axs[1].set_ylabel("final helper error (nats), OU-pin runs")
    axs[2].set_ylabel("RMS of u per extra component x3..xd\n(near the barrier; exact u*: ~3e-8)")
    for ax in axs:
        ax.set_xscale("log")
        ax.set_xticks(dims)
        ax.set_xticklabels([str(v) for v in dims])
        ax.set_xlabel("dimension d (1 reactive + d − 1 OU directions, κ = 4)")
        style(ax)
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle("d-dimensional rotated well, certificate recipe, 2 seeds per arm (points offset slightly by seed)",
                 fontsize=10.5, color=INK, y=1.02)
    save(fig, out, "fig16_dscaling.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=ROOT + "/figs_doc")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device(args.device)
    torch.set_num_threads(4)
    d = np.load(GT_PATH)
    grid = json.load(open(GT_PATH.replace(".npz", ".json")))
    gt = hb.GT(GT_PATH, dev)
    models = [(lab, Model(stem, dev, gt)) for lab, stem in REP]
    only = set(args.only.split(",")) if args.only else None

    def want(k):
        return only is None or k in only

    if want("losses"):
        fig_losses(models, args.out, grid)
        fig_rounds(models, args.out, grid)
        fig_helper(models, args.out)
    edges = np.arange(-2.0, 1.8001, 0.04)
    kstride = 5
    ks = np.arange(kstride, int(round(gt.T / gt.dt)) + 1, kstride)
    if want("dist") or want("logw"):
        D = []
        for i, (lab, mo) in enumerate(models):
            torch.manual_seed(100 + i)
            step = (lambda net: (lambda x, k: net(x, torch.full_like(x, k * gt.dt))))(mo.fwd)
            tab = (lambda net: (lambda X: net(X, mo.R.tk[:mo.R.N].expand(X.shape[0], mo.R.N))))(mo.fwd)
            D.append((lab, draws(mo.R, step, tab, args.n, gt, edges, kstride)))
        R0 = models[0][1].R
        torch.manual_seed(99)
        D.append((EXACT_LABEL, draws(R0, lambda x, k: gt.interp("ustar_a1", x, torch.tensor(k, device=dev)),
                                     lambda X: gt.interp("ustar_a1", X, torch.arange(R0.N, device=dev)),
                                     args.n, gt, edges, kstride)))
        NUM["fresh_B"] = {lab: float(np.mean(dd["xT"] > gt.xs)) for lab, dd in D}
        P, Q = grid_marginals(d, edges, ks)
        if want("dist"):
            fig_endpoint(D, args.out, d, edges)
            fig_marginals(D, args.out, d, edges, ks, P, Q)
        fig_logw(D, models, args.out, d, dev)
    if want("redraw"):
        redraw_pooled(args.out, dev, gt)
    if want("redraw") or want("redraw_exact"):
        # the exact control u* through the same draw code on the base grid, 20 x 2e4 paths
        R0 = hb.Run(gt, SimpleNamespace(pin="bb"))
        Bx = []
        for s_ in range(20):
            torch.manual_seed(31337 + 7 * s_)
            xs_, _ = R0.sample_forward(lambda x_, k_: gt.interp("ustar_a1", x_, torch.tensor(k_, device=dev)), 20000)
            Bx.append(float((xs_[:, -1] > gt.xs).double().mean()))
            del xs_
        json.dump(dict(fresh=Bx), open(os.path.join(args.out, "redraw_exact.json"), "w"), indent=1)
        print("exact control redraw", float(np.mean(Bx)))
    if want("strip"):
        fig_Bstrip(args.out)
        fig_g(args.out)
    if want("bias"):
        fig_drift(models, args.out, d, dev)
        fig_potential(models, args.out, d, dev)
        fig_reversal(models, args.out, d, dev)
    if want("dscale"):
        fig_dscale(args.out)
    if want("ext"):
        py = sys.executable
        subprocess.run([py, os.path.join(HERE, "frontier.py"), ROOT, "--out", os.path.join(args.out, "fig14_frontier.png")],
                       check=True, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        w7 = f"{ROOT}/w7_2d_dec02"
        subprocess.run([py, os.path.join(HERE, "plot_run_2d.py"), f"{w7}/R2d_s0.json", f"{w7}/R2d_8k_s0.json",
                        f"{w7}/J2d_ou_s0.json", "--labels",
                        "certificate OU pin 2k steps,certificate OU pin 8k steps,default c schedule OU pin",
                        "--out", os.path.join(args.out, "fig15_2d")], check=True, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        w9 = f"{ROOT}/w9_nd_dec03"
        subprocess.run([py, os.path.join(HERE, "plot_run_nd.py"), f"{w9}/d32_ou_s0.json", f"{w9}/d32_exact_s0.json",
                        "--labels", "learned helper OU pin,exact helper",
                        "--out", os.path.join(args.out, "fig17_d32")], check=True, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    p = os.path.join(args.out, "numbers.json")
    old = json.load(open(p)) if os.path.exists(p) else {}
    old.update(NUM)
    json.dump(old, open(p, "w"), indent=1)
    print("wrote", p)


if __name__ == "__main__":
    main()
