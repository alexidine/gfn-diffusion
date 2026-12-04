"""Endpoint reweighting of finished 1D half-bridge runs by the loss's own residual at a = 1.

For each saved run, draw n fresh forward paths and give each the weight

    w = exp(-delta),   delta = log P_F(tau) - log pi~(x_N) - log P_B(tau | x_N),

with P_B the run's final helper (the one the last round trained against; the exact reversal for exact-helper runs).
pi~(x_N) P_B(tau | x_N) is an unnormalised density over (x_1..x_N) whose x_N-marginal is pi, because P_B is a
normalised backward kernel. So the self-normalised estimate sum(w 1_B) / sum(w) is consistent for pi(B) for ANY
forward with full support and ANY helper; training quality sets only the effective sample size. Unlike the trainer's
B fraction, it does not carry the forward's endpoint error.

Writes one json per wave under SCRATCH/nsde_toys/out/reweight/ and prints a per-family summary.  Each 1D run is
scored on its own grid's potential (half_bridge_1d.set_potential from the grid, as the trainer does), so waves on
other potentials (the barrier-height ladder) reweight correctly; runs of one wave are processed one at a time.

Usage (repo env): python analysis/nsde_toys/reweight_endpoints.py [--n 20000] [--waves w1_dec02,...]
"""
import argparse
import glob
import json
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import half_bridge_1d as hb  # noqa: E402

OUT = os.path.normpath(os.path.join(HERE, "..", "..", "SCRATCH", "nsde_toys", "out"))
WAVES = ["w1_dec02", "w2_dec02", "w3_dec02", "w4_dec02", "w5_dec02", "w6_dec02", "w8_dec03"]


def family(a):
    cert = a.get("cert") or 0
    cs = a.get("c_sched") or ""
    allinf = bool(cs) and all(x == "inf" for x in cs.split(","))
    pin = a.get("pin") or "bb"
    if a.get("helper_exact"):
        return "exact helper"
    if cert > 0 and a.get("helper_steps", 1) == 0:
        return "route penalty, no refits"
    if cert > 0 and a.get("noise") == "bb":
        return "route penalty, Brownian-bridge data paths"
    if cert > 0 and allinf:
        return f"route penalty, {'OU' if pin == 'ou' else 'Brownian'} default"
    if not cert and not allinf:
        return f"default c schedule, {'OU' if pin == 'ou' else 'Brownian'} default"
    return "other"


def load(stem, gts, dev):
    js = json.load(open(f"{OUT}/{stem}.json"))
    a = dict(js["args"])
    if a.get("pin") is None:                  # waves 1-2 predate --pin; they used the Brownian pin
        a["pin"] = "bb"
    gpath = a["gt"]
    if gpath not in gts:
        gts[gpath] = hb.GT(gpath, dev)
    gt = gts[gpath]
    if hasattr(hb, "set_potential"):          # the run's grid sets beta and U, as in the trainer; a frozen trainer
        hb.set_potential(**gt.potential)      # from before the potential family (w10_readout.py) has only the default
    R = hb.Run(gt, SimpleNamespace(**a))
    ck = torch.load(f"{OUT}/{stem}.pt", map_location=dev)
    fwd = hb.Net(a["width"], a["depth"], gt.T, a.get("tfeat", 0), a.get("act", "silu")).to(dev)
    fwd.load_state_dict(ck["fwd"])
    if a.get("helper_exact"):
        helper = hb.ExactHelper(R).to(dev)
    else:
        hw = a["width"] if a.get("helper_width", -1) < 0 else a["helper_width"]
        hd = a["depth"] if a.get("helper_depth", -1) < 0 else a["helper_depth"]
        helper = hb.Net(hw, hd, gt.T, a.get("tfeat", 0), a.get("act", "silu")).to(dev)
        helper.load_state_dict(ck["helper"])
    return js, a, gt, R, fwd, helper


@torch.no_grad()
def reweight(R, gt, fwd, helper, n, seed):
    torch.manual_seed(seed)
    step = lambda x, k: fwd(x, torch.full_like(x, k * gt.dt))  # noqa: E731
    tab = lambda X: fwd(X, R.tk[:R.N].expand(X.shape[0], R.N))  # noqa: E731
    xs, bs = R.sample_forward(step, n)
    D, _ = R.D_nograd(tab, xs, bs)                       # log P_F - log P_phys
    K = R.K(helper, xs, bs)                              # log P_phys + beta U(x_N) - log P_B
    delta = D + K                                        # log P_F - log pi~ - log P_B
    inB = (xs[:, -1] > gt.xs).double()
    del xs, bs
    lw = -(delta - delta.min())
    w = torch.exp(lw - lw.max())
    W = w.sum()
    Bw = float((w * inB).sum() / W)
    seBw = float(torch.sqrt((w ** 2 * (inB - Bw) ** 2).sum()) / W)
    ess = float(W ** 2 / (w ** 2).sum()) / n
    B = float(inB.mean())
    seB = float(inB.std() / math.sqrt(n))
    return dict(B=B, B_se=seB, Bw=Bw, Bw_se=seBw, ess_frac=ess, var_delta=float(delta.var()),
                finite=bool(torch.isfinite(delta).all()))


@torch.no_grad()
def reweight_nd(stem, dev, n, seed):
    """The same estimate for a d-dimensional run (half_bridge_nd.py), streamed in chunks; B is s > x_saddle."""
    import half_bridge_nd as hn
    js = json.load(open(f"{OUT}/{stem}.json"))
    a = dict(js["args"])
    hn.set_geometry(a.get("angle", 30.0), a.get("kappa", 4.0))
    gt = hn.GT(a["gt"], dev)
    R = hn.Run(gt, SimpleNamespace(**a))
    d = R.d
    ck = torch.load(f"{OUT}/{stem}.pt", map_location=dev)
    fwd = hn.Net(a["width"], a["depth"], gt.T, a.get("tfeat", 0), a.get("act", "silu"), dim=d).to(dev)
    fwd.load_state_dict(ck["fwd"])
    if a.get("helper_exact"):
        helper = hn.ExactHelper(R).to(dev)
    else:
        hw = a["width"] if a.get("helper_width", -1) < 0 else a["helper_width"]
        hd = a["depth"] if a.get("helper_depth", -1) < 0 else a["helper_depth"]
        helper = hn.Net(hw, hd, gt.T, a.get("tfeat", 0), a.get("act", "silu"), dim=d).to(dev)
        helper.load_state_dict(ck["helper"])
    torch.manual_seed(seed)
    step = lambda x, k: fwd(x, torch.full_like(x[..., 0], k * R.dt))  # noqa: E731
    deltas, inBs = [], []
    for xs, bs in R.forward_chunks(step, n):
        D, _ = R.D(fwd, xs, bs)
        deltas.append(D + R.K(helper, xs, bs))
        inBs.append((hn.to_sy(xs[:, -1])[0] > gt.xs).double())
    delta, inB = torch.cat(deltas), torch.cat(inBs)
    return js, a, d, stats(delta, inB, n)


def stats(delta, inB, n):
    lw = -(delta - delta.min())
    w = torch.exp(lw - lw.max())
    W = w.sum()
    Bw = float((w * inB).sum() / W)
    return dict(B=float(inB.mean()), B_se=float(inB.std() / math.sqrt(n)), Bw=Bw,
                Bw_se=float(torch.sqrt((w ** 2 * (inB - Bw) ** 2).sum()) / W),
                ess_frac=float(W ** 2 / (w ** 2).sum()) / n, var_delta=float(delta.var()),
                finite=bool(torch.isfinite(delta).all()))


def main_nd(args, dev):
    w = args.nd_wave
    res = {}
    for i, p in enumerate(sorted(glob.glob(f"{OUT}/{w}/*_s*.json"))):
        stem = f"{w}/{os.path.basename(p)[:-5]}"
        if not os.path.exists(f"{OUT}/{stem}.pt"):
            continue
        js, a, d, r = reweight_nd(stem, dev, args.n, seed=31415 + 7919 * i)
        piB = js["grid"]["piB"]
        kind = "exact helper" if a.get("helper_exact") else f"learned helper, {a.get('pin')} default"
        kind += f", {a.get('helper_var', 'bb')} width"
        r.update(stem=stem, d=d, kind=kind, piB=piB, pass_raw=abs(r["B"] - piB) <= 2 * r["B_se"],
                 pass_rw=abs(r["Bw"] - piB) <= 2 * r["Bw_se"], KL=js["final"]["KL_to_target"])
        res[stem] = r
        print(f"{stem:30s} d={d:2d} {kind:28s} B {r['B']:.4f} -> {r['Bw']:.4f} +- {r['Bw_se']:.4f} "
              f"(pi {piB:.4f}) ess {r['ess_frac']:.3f} varδ {r['var_delta']:.3f}", flush=True)
        torch.cuda.empty_cache()
    json.dump(res, open(f"{OUT}/reweight/{w}.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--waves", default=",".join(WAVES))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--nd", action="store_true", help="the d-dimensional runs of --nd_wave instead")
    ap.add_argument("--nd_wave", default="w9_nd_dec03", help="wave folder of d-dimensional runs (with --nd)")
    args = ap.parse_args()
    dev = torch.device(args.device)
    if dev.type == "cuda":                     # the local card is shared with other sessions
        torch.cuda.set_per_process_memory_fraction(0.4)
    os.makedirs(f"{OUT}/reweight", exist_ok=True)
    if args.nd:
        return main_nd(args, dev)
    gts, rows = {}, []
    idx = 0
    for w in args.waves.split(","):
        res = {}
        for p in sorted(glob.glob(f"{OUT}/{w}/*_s*.json")):
            stem = f"{w}/{os.path.basename(p)[:-5]}"
            if not os.path.exists(f"{OUT}/{stem}.pt"):
                continue
            js, a, gt, R, fwd, helper = load(stem, gts, dev)
            r = reweight(R, gt, fwd, helper, args.n, seed=2718 + 7919 * idx)
            idx += 1
            piB = js["grid"]["piB"]
            r.update(stem=stem, family=family(a), piB=piB,
                     pass_raw=abs(r["B"] - piB) <= 2 * r["B_se"], pass_rw=abs(r["Bw"] - piB) <= 2 * r["Bw_se"],
                     trainer_B=js["final"]["B_frac"], KL=js["final"]["KL_to_target"])
            res[stem] = r
            rows.append(r)
            print(f"{stem:38s} {r['family']:42s} B {r['B']:.4f} -> {r['Bw']:.4f} +- {r['Bw_se']:.4f} "
                  f"(pi {piB:.4f}) ess {r['ess_frac']:.3f} varδ {r['var_delta']:.3f}", flush=True)
            del fwd, helper, R
            torch.cuda.empty_cache()
        json.dump(res, open(f"{OUT}/reweight/{w}.json", "w"), indent=1)

    print("\nper family: runs | criterion 1 passes, plain / reweighted | mean log(B/pi), plain / reweighted | "
          "median ESS fraction")
    fams = sorted({r["family"] for r in rows})
    for f in fams:
        rs = [r for r in rows if r["family"] == f]
        lb = np.mean([math.log(r["B"] / r["piB"]) for r in rs if r["B"] > 0])
        lbw = np.mean([math.log(r["Bw"] / r["piB"]) for r in rs if r["Bw"] > 0])
        print(f"{f:42s} {len(rs):3d} | {sum(r['pass_raw'] for r in rs):3d} / {sum(r['pass_rw'] for r in rs):3d} | "
              f"{lb:+.3f} / {lbw:+.3f} | {np.median([r['ess_frac'] for r in rs]):.3f}")


if __name__ == "__main__":
    main()
