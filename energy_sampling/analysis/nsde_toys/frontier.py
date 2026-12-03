"""Accuracy against training cost across every finished 1D run on the base target (T = 2, dt = 2e-3).

Usage: python frontier.py <out_root> --out <png>
One point per run: x = training force calls; left y = KL of the final forward to the exact minimum-bias drift
(reverse, nats); right y = |log(B fraction / pi(B))|. Runs are grouped by recipe, read from their args:
  finite c then c = inf, Brownian pin   cert 0, pin bb, learned helper (c = 1, or 3 in one w1 arm, rounds 1-6; inf round 7)
  finite c then c = inf, OU pin         cert 0, pin ou, learned helper
  certificate, Brownian pin cert > 0, pin bb, learned helper
  certificate, OU pin       cert > 0, pin ou, learned helper
  exact helper              helper_exact 1 (either loss)
Runs on another grid (T or dt), with Brownian-bridge noising or with no helper refits are left out and counted.
"""
import argparse
import glob
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
FAMILIES = ["finite c then c = ∞, Brownian pin", "finite c then c = ∞, OU pin", "certificate, Brownian pin", "certificate, OU pin",
            "exact helper"]


def family(a):
    if a.get("helper_exact"):
        return "exact helper"
    cert = a.get("cert", 0.0) > 0
    pin = a.get("pin", "bb")
    return f"{'certificate' if cert else 'finite c then c = ∞'}, {'OU pin' if pin == 'ou' else 'Brownian pin'}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    pts = {f: [] for f in FAMILIES}
    skipped = 0
    for p in sorted(glob.glob(os.path.join(args.root, "w*_*", "*_s*.json"))):
        if "w7_2d" in p or "nd_" in p:
            continue
        d = json.load(open(p))
        if "final" not in d:
            continue
        a = d["args"]
        if not a["gt"].endswith("gt_adw_b5_T2.npz") or a.get("noise") != "helper" or a.get("helper_steps", 1) == 0:
            skipped += 1
            continue
        f = d["final"]
        pts[family(a)].append((d["calls_train"], f["KL_to_target"], abs(math.log(max(f["B_frac"], 1e-6) / d["grid"]["piB"]))))
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for i, fam in enumerate(FAMILIES):
        if not pts[fam]:
            continue
        x, k, b = zip(*pts[fam])
        kw = dict(color=SERIES[i], s=26, alpha=0.85, edgecolors="white", linewidths=0.6,
                  label=f"{fam} ({len(x)} runs)")
        axs[0].scatter(x, k, **kw)
        axs[1].scatter(x, [max(v, 1e-3) for v in b], **kw)
    axs[0].axhline(0.05, color=INK, ls="--", lw=1, label="KL threshold 0.05 nats (scorecard.py)")
    axs[1].axhline(math.log(1 + 2 * 0.0020 / 0.0852), color=INK2, ls=":", lw=1,
                   label="2 SE of the B fraction (2e4 eval paths)")
    for ax in axs:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("training force calls")
        ax.grid(True, color=GRID, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
    axs[0].set_ylabel("KL of the final forward to the exact drift (nats)")
    axs[1].set_ylabel("|log(B fraction / π(B))|  (floored at 1e-3)")
    axs[0].legend(fontsize=7, frameon=False, loc="upper right")
    axs[1].legend(fontsize=7, frameon=False, loc="upper right")
    fig.suptitle(f"1D asymmetric well (β = 5, T = 2, dt = 2e-3): final accuracy against training cost, one point per run "
                 f"and seed ({skipped} runs on other grids, with Brownian-bridge noising or with no refits left out)", fontsize=9.5, color=INK)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print("wrote", args.out, {f: len(v) for f, v in pts.items()}, "skipped", skipped)


if __name__ == "__main__":
    main()
