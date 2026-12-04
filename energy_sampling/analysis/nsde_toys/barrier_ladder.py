"""Barrier-height ladder for the 1D half-bridge toy (wave 14): rung potentials, their grids, the rung table, and the
grids' accuracy checks.  The battery itself is batteries/w14_ladder_dec04.json (battery.py runs it): the beta axis
only (base, beta10, beta15, beta20; owner decision).  The climb axis is the same process in coordinates stretched by
a = sqrt(h) (y = x / a maps it exactly onto the beta axis at beta' = 5 h, test_potential_family.py); its grids stay on
disk but it is not in the battery.

Potential family (ground_truth.py): U(x) = h ((x/a)^2 - 1)^2 + eps x at inverse temperature beta.  Base rung
(h, a, eps, beta) = (1, 1, 0.25, 5): beta dU = 6.31 kT from the deep minimum A.  Two axes, three rungs each at
beta dU = 10, 15, 20 kT (h, resp. beta, solved by Brent's method on the exact barrier from stationary_points):
  climb  beta = 5, a = sqrt(h) so U'' = 8 h / a^2 = 8 at the untilted minima and -4 at the untilted barrier top,
         eps = 0.25 / a so beta (U_B - U_A) and pi(B) stay about the base values: a higher barrier at fixed curvature,
         i.e. a longer climb.
  beta   h = a = 1, eps = 0.25 x 5 / beta so beta eps and pi(B) stay about fixed: the same shape at higher beta, i.e. a
         sharper switch of the exact drift between about zero at the well bottom and about the reversed force on the
         flank (switch width about kT / force).
Every grid: T = 2, dt = 2e-3, h_grid = 2.5e-3, --a_list 1.0 --lean 0, walls where beta (U - U_min) = 30 (base: the
fixed walls -1.9, 1.8 of every earlier grid), rev* masked only where r_t <= 1e-12 (--logr_floor; ground_truth.py's
default 1e-8 masks about 13% of exact B-path points at beta20).  The four battery grids (base, beta10, beta15, beta20)
were made with 1e-12; the climb grids on disk were made earlier with 1e-8 (their json has no logr_floor key) and are
not in the battery.

    python barrier_ladder.py grids [--rungs base,...] [--jobs 2]
                                        write SCRATCH/nsde_toys/out/ladder/gt_<rung>.npz with ground_truth.py
                                        (--jobs processes at a time, 3 threads each, CPU only)
    python barrier_ladder.py table      the rung table, from the grids
    python barrier_ladder.py accuracy [--rungs climb10,...]
                                        per non-base rung: (i) grid spacing halved, (ii) walls at beta (U - U_min) = 40,
                                        compared with the production grid; (iii) the marginal mass checks; (iv) the
                                        exact-control Euler-Maruyama floor, 2e4 paths from A with drift b + u*_a1 (the
                                        trainer's Run), B fraction against pi(B).  Writes ladder/accuracy_<rungs>.json.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ground_truth as G  # noqa: E402

PY = sys.executable
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "SCRATCH", "nsde_toys", "out", "ladder")).replace("\\", "/")
T, DT, HGRID = 2.0, 2e-3, 2.5e-3
LOGR_FLOOR = 1e-12          # rev* mask floor of the ladder grids (ground_truth.py --logr_floor)
TARGETS = (10.0, 15.0, 20.0)
EULER_GAMMA = 0.5772156649015329
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="3", MKL_NUM_THREADS="3", OPENBLAS_NUM_THREADS="3",
           PYTHONIOENCODING="utf-8")


def climb(h):
    a = math.sqrt(h)
    return dict(beta=5.0, well_h=h, well_a=a, tilt=0.25 / a)


def betax(beta):
    return dict(beta=beta, well_h=1.0, well_a=1.0, tilt=0.25 * 5.0 / beta)


def beta_dU(pot):
    G.set_potential(**pot)
    lo, _, top = G.stationary_points()
    return G.BETA * (G.U(top) - G.U(lo))


def solve_rung(make, target, lo, hi):
    from scipy.optimize import brentq
    v = brentq(lambda s: beta_dU(make(s)) - target, lo, hi, xtol=1e-13, rtol=1e-14)
    return make(v)


def rungs():
    """name -> potential (keys as in the grid npz)."""
    out = {"base": dict(G.DEFAULT_POTENTIAL)}
    for t in TARGETS:
        out[f"climb{t:g}"] = solve_rung(climb, t, 1.0, 10.0)
    for t in TARGETS:
        out[f"beta{t:g}"] = solve_rung(betax, t, 5.0, 60.0)
    return out


def grid_path(name):
    return f"{OUT}/gt_{name}.npz"


def gt_cmd(pot, out):
    return [PY, os.path.join(HERE, "ground_truth.py"), "--T", "2.0", "--dt", "2e-3", "--h", "2.5e-3",
            "--a_list", "1.0", "--lean", "0", "--logr_floor", repr(LOGR_FLOOR), "--beta", repr(pot["beta"]),
            "--well_h", repr(pot["well_h"]),
            "--well_a", repr(pot["well_a"]), "--tilt", repr(pot["tilt"]), "--out", out]


def cmd_grids(args):
    os.makedirs(OUT, exist_ok=True)
    pick = args.rungs.split(",") if args.rungs else list(rungs())
    jobs = [(n, gt_cmd(p, grid_path(n))) for n, p in rungs().items() if n in pick]
    json.dump({n: p for n, p in rungs().items()}, open(f"{OUT}/rungs.json", "w"), indent=1)
    running = []
    while jobs or running:
        while jobs and len(running) < args.jobs:
            n, c = jobs.pop(0)
            print(" ".join(c), flush=True)
            running.append((n, subprocess.Popen(c, stdout=open(f"{OUT}/gt_{n}.log", "w"), stderr=subprocess.STDOUT,
                                                env=ENV)))
        time.sleep(2)
        still = []
        for n, p in running:
            if p.poll() is None:
                still.append((n, p))
            else:
                print(f"  {n}: exit {p.returncode}", flush=True)
                if p.returncode:
                    raise SystemExit(f"ground_truth.py failed for {n}: see {OUT}/gt_{n}.log")
        running = still


def tau_tp(bdu, u2s):
    """Mean transition-path time of overdamped Langevin over a parabolic barrier, ln(2 e^gamma beta dU) / |U''(saddle)|
    (dX = -U' dt + sqrt(2 / beta) dW, so the barrier's rate constant is |U''(saddle)|)."""
    return math.log(2 * math.exp(EULER_GAMMA) * bdu) / abs(u2s)


def cmd_table(args):
    rows = []
    for n in rungs():
        j = json.load(open(grid_path(n)[:-4] + ".json"))
        l1, l2 = -j["lambda_2"], -j["lambda_3"]
        tt = tau_tp(j["beta_dU"], j["U2_saddle"])
        rows.append((n, j["well_h"], j["well_a"], j["tilt"], j["beta"], j["beta_dU"], j["U2_A"], j["U2_saddle"],
                     j["piB"], j["pTB"], j["KL_pi_pT"], max(0.05, 0.05 * j["KL_pi_pT"]), 1 / l1, 1 / l2, tt, T / tt,
                     T * l2, j["M"], j["wall_lo"], j["wall_hi"]))
    hdr = ["rung", "h", "a", "eps", "beta", "beta dU (kT)", "U''(A)", "U''(saddle)", "pi(B)", "p_T(B|A)",
           "KL(pi||p_T) (nats)", "KL pass mark (nats)", "1/lambda1 (time)", "1/lambda2 (time)", "tau_TP (time)",
           "T/tau_TP", "T lambda2", "grid nodes", "wall lo (x)", "wall hi (x)"]
    fmt = ["{}", "{:.4f}", "{:.4f}", "{:.4f}", "{:.3f}", "{:.2f}", "{:.3f}", "{:.3f}", "{:.4f}", "{:.3e}", "{:.4f}",
           "{:.4f}", "{:.3e}", "{:.4f}", "{:.4f}", "{:.2f}", "{:.2f}", "{}", "{:.3f}", "{:.3f}"]
    print("Rung table: each barrier-ladder grid (T = 2, dt = 2e-3, grid spacing 2.5e-3), one grid per row; exact grid "
          "values (SqRA generator), no sampling.  lambda1, lambda2 = magnitudes of the first two nonzero generator "
          "eigenvalues (barrier crossing; in-well relaxation); tau_TP = ln(2 e^gamma beta dU) / |U''(saddle)|.  "
          "Compare each axis's rungs with base: pi(B) should stay about fixed while beta dU, p_T(B|A) and the cost move.")
    print(" | ".join(hdr))
    for r in rows:
        print(" | ".join(f.format(v) for f, v in zip(fmt, r)))
    json.dump([dict(zip(hdr, r)) for r in rows], open(f"{OUT}/rung_table.json", "w"), indent=1)


# ------------------------------------------------------------------------------------------------ accuracy
def interp_rows(x, tab, xs, ks):
    return np.array([[np.interp(xv, x, tab[k]) for xv in xs] for k in ks])


def compare(prod, alt, xs, ks):
    """Relative differences of alt against prod: scalars and u*, rev* at the climb points."""
    out = {}
    for k in ("piB", "pTB", "KL_pi_pT"):
        out[k] = abs(alt[1][k] - prod[1][k]) / abs(prod[1][k])
    for name in ("ustar_a1", "rev_star"):
        a = interp_rows(alt[0]["x"], alt[0][name], xs, ks)
        p = interp_rows(prod[0]["x"], prod[0][name], xs, ks)
        rel = np.abs(a - p) / np.abs(p)
        out[f"{name}_maxrel"] = float(np.nanmax(rel))
        out[f"{name}_maxabs"] = float(np.nanmax(np.abs(a - p)))
        out[f"{name}_absrange"] = [float(np.nanmin(np.abs(p))), float(np.nanmax(np.abs(p)))]
        out[f"{name}_nan"] = int(np.isnan(a).sum() + np.isnan(p).sum())
    return out


def floor_check(path, n, seed):
    """Exact control u*_a1 of the grid through the trainer's Euler-Maruyama sampler: B fraction against pi(B), the
    readouts the trainer computes for its floor, and the share of helper-error points where rev* is masked."""
    import torch
    from types import SimpleNamespace
    import half_bridge_1d as hb
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    dev = torch.device("cpu")
    gt = hb.GT(path, dev)
    hb.set_potential(**gt.potential)
    R = hb.Run(gt, SimpleNamespace(pin="ou"))
    N = R.N

    def step(x, k):
        return gt.interp("ustar_a1", x, torch.tensor(k, device=dev))

    def tab(X):
        return gt.interp("ustar_a1", X, torch.arange(N, device=dev))
    xs, bs = R.sample_forward(step, n)
    ro = R.readouts(tab, xs, bs, 1.0)
    kk = torch.arange(2, N + 1, device=dev)
    rv = torch.cat([gt.interp("rev_star", xs[s:s + 1024, 2:], kk) for s in range(0, n, 1024)])
    bad = ~torch.isfinite(rv)
    eB = xs[:, -1] > gt.xs
    # potential formulas: the trainer's (torch) against ground_truth's (numpy) on this grid's nodes
    G.set_potential(**gt.potential)
    xg = gt.x
    fdiff = max(float(np.max(np.abs(f_t(xg).numpy() - f_n(xg.numpy())) / np.maximum(np.abs(f_n(xg.numpy())), 1e-300)))
                for f_t, f_n in ((hb.U, G.U), (hb.bfun, G.b), (hb.d2U, G.d2U)))
    return dict(B=ro["B_frac"], B_se=ro["B_frac_se"], piB=None, bias_cost=ro["bias_cost"],
                logw_spread=ro["logw_spread"], KL_to_target=ro["KL_to_target"],
                masked_all=float(bad.double().mean()), masked_Bpaths=float(bad[eB].double().mean()) if eB.any() else None,
                masked_Apaths=float(bad[~eB].double().mean()), formula_maxrel=fdiff)


def cmd_accuracy(args):
    R_ = rungs()
    names = [n for n in (args.rungs.split(",") if args.rungs else R_) if n != "base"]
    res = {}
    for n in names:
        t0 = time.time()
        pot = R_[n]
        G.set_potential(**pot)
        with np.load(grid_path(n)) as d:
            prod = ({k: d[k] for k in ("x", "ustar_a1", "rev_star")}, None)
            A, xsad = float(d["A"]), float(d["x_saddle"])
        pj = json.load(open(grid_path(n)[:-4] + ".json"))
        prod = (prod[0], pj)
        lo30, hi30 = G.walls(30.0)
        xs = [A + f * (xsad - A) for f in (0.2, 0.4, 0.6, 0.8)]
        ks = [int(round(t / DT)) for t in (0.5, 1.0, 1.5)]
        r = dict(potential=pot, climb_x=xs, climb_t=[0.5, 1.0, 1.5])
        half = G.solve(A, T, DT, HGRID / 2, lo30, hi30, [1.0], LOGR_FLOOR)
        r["half_spacing"] = compare(prod, half, xs, ks)
        del half
        lo40, hi40 = G.walls(40.0)
        wide = G.solve(A, T, DT, HGRID, lo40, hi40, [1.0], LOGR_FLOOR)
        r["walls_40"] = compare(prod, wide, xs, ks)
        r["walls_40"]["walls"] = [lo40, hi40]
        del wide
        if n.startswith("beta"):          # the fixed walls of the default potential, for the wall rule
            fixed = G.solve(A, T, DT, HGRID, *G.OLD_WALLS, [1.0], LOGR_FLOOR)
            r["walls_fixed"] = compare(prod, fixed, xs, ks)
            r["walls_fixed"]["min_pT"] = fixed[1]["min_pT"]
            r["walls_fixed"]["KL_finite"] = bool(np.isfinite(fixed[1]["KL_pi_pT"]))
            del fixed
        r["mass_checks"] = dict(h_A0=pj["a1_h_A0"], marginal=pj["a1_marginal_mass_checks"], pT_mass=pj["pT_mass"],
                                min_pT=pj["min_pT"])
        fl = floor_check(grid_path(n), args.n, seed=1234)
        fl["piB"] = pj["piB"]
        fl["z"] = (fl["B"] - pj["piB"]) / fl["B_se"]
        fl["cost"] = pj["KL_pi_pT"]
        r["floor"] = fl
        r["wall_s"] = time.time() - t0
        res[n] = r
        print(n, json.dumps(r), flush=True)
    tag = "_".join(names)
    json.dump(res, open(f"{OUT}/accuracy_{tag}.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rungs", "grids", "table", "accuracy"])
    ap.add_argument("--rungs", default="", help="grids, accuracy: comma list of rung names (default: every rung; "
                                               "accuracy skips base)")
    ap.add_argument("--jobs", type=int, default=2, help="grids: ground_truth.py processes at a time")
    ap.add_argument("--n", type=int, default=20000, help="accuracy: exact-control paths per rung")
    args = ap.parse_args()
    if args.cmd == "rungs":
        for n, p in rungs().items():
            print(n, json.dumps(p), f"beta dU = {beta_dU(p):.12f}")
    elif args.cmd == "grids":
        cmd_grids(args)
    elif args.cmd == "table":
        cmd_table(args)
    else:
        cmd_accuracy(args)


if __name__ == "__main__":
    main()
