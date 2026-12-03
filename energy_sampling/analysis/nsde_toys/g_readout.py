"""The certificate's endpoint function g as a readout of physics' transition density from A (1D runs).

At the certificate's optimum, g(x) = log p_T(x|A) - log pi(x) + const, so q_g(x) = pi(x) e^g(x) (normalised on the
grid) estimates p_T(x|A).  For each run: P(X_T in B | A) under q_g against the grid's p_T(B|A), and
KL(q_g || grid p_T) in nats.

Usage: python g_readout.py <run1.json> [<run2.json> ...] [--fig <png> --labels "a,b,c"]
Runs must be 1D (half_bridge_1d.py) with --cert > 0, scored on the grid named by their own --gt.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import half_bridge_1d as hb  # noqa: E402


def readout(path):
    run = json.load(open(path))
    d = np.load(run["args"]["gt"])
    x, pi, pT, xs = d["x"], d["pi"], d["pT"], float(d["x_saddle"])
    g = hb.Net1()
    g.load_state_dict(torch.load(path.replace(".json", ".pt"), map_location="cpu")["gnet"])
    with torch.no_grad():
        gx = g(torch.tensor(x)).numpy()
    q = pi * np.exp(gx - gx.max())
    q /= q.sum()
    inB = x > xs
    return dict(x=x, pi=pi, pT=pT, xs=xs, gx=gx, q=q, pB_g=float(q[inB].sum()), pB_grid=float(pT[inB].sum()),
                kl=float(np.sum(q * np.log(q / pT))))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--fig", default="")
    ap.add_argument("--labels", default="")
    args = ap.parse_args()
    print("| run | P(X_T in B \\| A) from g | grid p_T(B\\|A) | ratio | KL(q_g ‖ grid p_T) (nats) |")
    print("|---|---|---|---|---|")
    res = []
    for p in args.runs:
        r = readout(p)
        res.append(r)
        name = os.path.join(os.path.basename(os.path.dirname(p)), os.path.basename(p)[:-5])
        print(f"| {name} | {r['pB_g']:.5f} | {r['pB_grid']:.5f} | {r['pB_g'] / r['pB_grid']:.3f} | {r['kl']:.5f} |")
    if args.fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cols = ["#257de0", "#f47230", "#00b894", "#f2a600"]
        labels = args.labels.split(",") if args.labels else [os.path.basename(p)[:-5] for p in args.runs]
        r0 = res[0]
        x, pi, pT = r0["x"], r0["pi"], r0["pT"]
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
        tgt = np.log(pT / pi)
        axs[0].plot(x, tgt - np.sum(pi * tgt), color="#191919", lw=2, label="grid log(p_T(x|A)/π(x)), π-centred")
        axs[1].semilogy(x, pT / (x[1] - x[0]), color="#191919", lw=2, label="grid p_T(x|A)")
        for r, lab, c in zip(res[:4], labels, cols):
            axs[0].plot(x, r["gx"] - np.sum(pi * r["gx"]), color=c, lw=1.4, label=lab)
            axs[1].semilogy(x, r["q"] / (x[1] - x[0]), color=c, lw=1.4, label=lab)
        axs[0].set_ylim(-5, 1.5)
        axs[1].set_ylim(1e-6, 5)
        axs[0].set_ylabel("log ratio (nats), π-weighted mean removed")
        axs[1].set_ylabel("density of X_T from A")
        for ax in axs:
            ax.set_xlabel("x (dotted: barrier top)")
            ax.axvline(r0["xs"], color="#666666", ls=":", lw=0.8)
            ax.legend(fontsize=7, frameon=False)
        fig.suptitle("Certificate endpoint function g as a readout of physics' transition density from A: "
                     "p_T(x|A) ≈ π(x) e^g(x), normalised", fontsize=10)
        fig.tight_layout()
        fig.savefig(args.fig, dpi=130)
        print("wrote", args.fig)


if __name__ == "__main__":
    main()
