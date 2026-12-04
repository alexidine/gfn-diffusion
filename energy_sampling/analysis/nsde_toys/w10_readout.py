"""Readout of waves 10 / 10b (shallow-well start, no route penalty, misweighted data endpoints) and their controls.

Per run, on n fresh forward paths with a distinct seed: the trainer's final KL to the exact drift, endpoint
reweighting by exp(-delta) at a = 1 with the run's final helper (reweighted B fraction, its SE, z against pi(B),
ESS fraction, Var delta), and, at the base start only, the route readout: the share of B-landing paths already on
the B side of the barrier at t = 0.5 (the exact control's share is printed for reference).

The runs were trained by the trainer frozen at a6d34ffc (SCRATCH/nsde_toys/frozen/); this script loads that copy
under the module name half_bridge_1d, so reweight_endpoints.py uses it too.

Usage (repo env): CUDA_VISIBLE_DEVICES=-1 python analysis/nsde_toys/w10_readout.py [--n 20000] [--threads 3]
"""
import argparse
import importlib.util
import json
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
FROZEN = os.path.join(ROOT, "SCRATCH", "nsde_toys", "frozen", "half_bridge_1d_a6d34ffc.py")
spec = importlib.util.spec_from_file_location("half_bridge_1d", FROZEN)
hb = importlib.util.module_from_spec(spec)
sys.modules["half_bridge_1d"] = hb
spec.loader.exec_module(hb)
sys.path.insert(0, HERE)
import reweight_endpoints as rw  # noqa: E402  (imports the frozen half_bridge_1d from sys.modules)

OUT = rw.OUT
RUNS = {  # test -> list of (stem, role)
    "shallow start": [(f"w10_dec03/{a}_s{s}", a) for a in ("shallow_ou", "shallow_bb") for s in (0, 1)],
    "no route penalty": [(f"w10_dec03/nopen_ou_s{s}", "no penalty") for s in (0, 1)]
                        + [(f"w3_dec02/cert_ou_s{s}", "control: route penalty") for s in (0, 1)],
    "misweighted data": [(f"w10b_dec03/{a}_s{s}", a) for a in ("dataB_under", "dataB_over") for s in (2, 3)]
                        + [(f"w5_dec02/R2_s{s}", "control: pi-weighted data") for s in (2, 3)],
}
K_CROSS = 250  # t = 0.5 at dt = 2e-3


@torch.no_grad()
def readout(R, gt, fwd, helper, n, seed):
    torch.manual_seed(seed)
    step = lambda x, k: fwd(x, torch.full_like(x, k * gt.dt))  # noqa: E731
    tab = lambda X: fwd(X, R.tk[:R.N].expand(X.shape[0], R.N))  # noqa: E731
    xs, bs = R.sample_forward(step, n)
    D, _ = R.D_nograd(tab, xs, bs)
    delta = D + R.K(helper, xs, bs)
    inB = (xs[:, -1] > gt.xs).double()
    r = rw.stats(delta, inB, n)
    if gt.A < gt.xs:  # base start: B-landing paths that crossed by t = 0.5
        land = inB.bool()
        r["cross_share_t05"] = float((xs[land, K_CROSS] > gt.xs).double().mean()) if land.any() else float("nan")
        r["n_B_landing"] = int(land.sum())
    return r


@torch.no_grad()
def exact_cross_share(gt_path, n, seed, dev):
    gt = hb.GT(gt_path, dev)
    a = argparse.Namespace(pin="bb")
    R = hb.Run(gt, a)
    torch.manual_seed(seed)
    step = lambda x, k: gt.interp("ustar_a1", x, torch.full_like(x, k, dtype=torch.long))  # noqa: E731
    xs, _ = R.sample_forward(step, n)
    land = xs[:, -1] > gt.xs
    return float((xs[land, K_CROSS] > gt.xs).double().mean()), int(land.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--n_exact", type=int, default=100000)
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    dev = torch.device("cpu")
    gts, res, i = {}, {}, 0
    for test, runs in RUNS.items():
        for stem, role in runs:
            if not os.path.exists(f"{OUT}/{stem}.pt"):
                print(f"missing {stem}", flush=True)
                continue
            js, a, gt, R, fwd, helper = rw.load(stem, gts, dev)
            r = readout(R, gt, fwd, helper, args.n, seed=5003 + 7919 * i)
            i += 1
            piB = js["grid"]["piB"]
            f = js["final"]
            r.update(test=test, role=role, piB=piB, A=gt.A, KL=f["KL_to_target"], KL_fwd=f.get("KL_fwd"),
                     spread=f["logw_spread"], floor_spread=js.get("floor_a1", {}).get("logw_spread"),
                     exact_cost=js["grid"].get("KL_pi_pT"), z=(r["Bw"] - piB) / max(r["Bw_se"], 1e-12))
            res[stem] = r
            print(f"{stem:28s} {role:26s} KL {r['KL']:.4f} spread {r['spread']:.3f} B {r['B']:.4f} -> "
                  f"{r['Bw']:.4f} +- {r['Bw_se']:.4f} (pi {piB:.4f}, z {r['z']:+.2f}) ess {r['ess_frac']:.3f} "
                  f"var_delta {r['var_delta']:.3f} cross {r.get('cross_share_t05', float('nan')):.4f}", flush=True)
    base = f"{OUT}/gt_adw_b5_T2.npz"
    cs, nl = exact_cross_share(base, args.n_exact, 99991, dev)
    res["exact_control_base"] = dict(cross_share_t05=cs, n_B_landing=nl,
                                     cross_share_se=math.sqrt(cs * (1 - cs) / max(nl, 1)))
    print(f"exact control, base start: cross share at t = 0.5 {cs:.4f} on {nl} B-landing paths", flush=True)
    os.makedirs(f"{OUT}/reweight", exist_ok=True)
    json.dump(res, open(f"{OUT}/reweight/w10_readout.json", "w"), indent=1)


if __name__ == "__main__":
    main()
