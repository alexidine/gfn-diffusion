"""Variance floor of the half-bridge log-weight set by the helper's step width (half_bridge_nd.py), no training.

Forward = the exact drift: the grid u*_a1 along e, zero across (the exact u*_y is ~1e-7 of the OU scale at T = 2).
Helper = the exact helper (ExactHelper: the grid's physical reversal along e, the continuous-time OU reversal across).
For each d, n fresh forward paths from A, streamed in chunks; on the SAME paths (paired across variants) the a = 1
residual of the loss
    delta = log P_F - log pi~(x_N) - log P_B(tau | x_N)
for three helper Gaussians:
    bb       Brownian-bridge width k/(k+1) sigma^2 dt in every dimension     (--helper_var bb)
    ou       the harmonic Euler chain's exact width, U1''(s_A) along e, kappa across   (--helper_var ou)
    ou_disc  ou, with the complement mean replaced by the chain's exact backward mean (1 - kappa dt) v_k/v_{k+1} y
             (separates the width from the continuous-time vs discrete-chain mean)
Var delta sets the ESS of the endpoint reweighting (ESS fraction ~ exp(-Var delta) for Gaussian delta).  Also prints
the closed-form width-only term per harmonic direction of curvature c, (1/2) sum_k (w_k / w'_k - 1)^2, with w the
chain's exact width and w' = k/(k+1) sigma^2 dt (the bb - ou difference it predicts: term(U1''(s_A)) + (d-1) term(kappa)).

Usage (repo env, CPU): CUDA_VISIBLE_DEVICES=-1 python analysis/nsde_toys/var_floor_check.py [--n 20000] [--dims 2,8,32,128]
"""
import argparse
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import half_bridge_nd as hn  # noqa: E402

OUT = os.path.normpath(os.path.join(HERE, "..", "..", "SCRATCH", "nsde_toys", "out", "var_floor"))
KINDS = ("bb", "ou", "ou_disc")


class DiscHelper(hn.ExactHelper):
    """ExactHelper with the complement mean set to the Euler chain's exact backward mean (run.hvar must be 'ou')."""

    def forward(self, x, t):
        R = self.run
        rs, _ = hn.to_sy(super().forward(x, t))
        _, cy = R.hfac((t / R.dt).round() - 1)
        _, y = hn.to_sy(x)
        _, py = hn.to_sy(R.pin(x, t))
        rev = (((1 - hn.GEO["kappa"] * R.dt) * cy - 1) / R.dt)[..., None] * y
        return hn.from_sy(rs, rev - py)


def width_term(R_ou, c):
    """(1/2) sum_{k=1}^{N-1} (v_k/v_{k+1} / (k/(k+1)) - 1)^2 for the chain of curvature c."""
    k = torch.arange(1, R_ou.N, dtype=torch.float64)
    l2 = 2 * math.log1p(-c * R_ou.dt)
    ratio = torch.expm1(k * l2) / torch.expm1((k + 1) * l2) / (k / (k + 1))
    return float(0.5 * ((ratio - 1) ** 2).sum())


def stats(delta):
    n = delta.numel()
    mu, var = float(delta.mean()), float(delta.var())
    m4 = float(((delta - mu) ** 4).mean())
    lw = -delta
    w = torch.exp(lw - lw.max())
    return dict(var_delta=var, var_delta_se=math.sqrt(max(m4 - var ** 2, 0.0) / n), mean_delta=mu,
                ess_frac=float(w.sum() ** 2 / (w ** 2).sum()) / n, n=n, finite=bool(torch.isfinite(delta).all()))


@torch.no_grad()
def run_dim(gt, d, n, pin, seed):
    Rs = {v: hn.Run(gt, SimpleNamespace(dim=d, pin=pin, helper_var=v)) for v in ("bb", "ou")}
    R = Rs["bb"]
    helpers = dict(bb=hn.ExactHelper(Rs["bb"]), ou=hn.ExactHelper(Rs["ou"]), ou_disc=DiscHelper(Rs["ou"]))
    runs = dict(bb=Rs["bb"], ou=Rs["ou"], ou_disc=Rs["ou"])
    N, dt = R.N, R.dt

    def ex_step(x, k):
        s, _ = hn.to_sy(x)
        return hn.from_sy(gt.interp("ustar_a1", s, torch.tensor(k)), torch.zeros_like(x[..., 1:]))

    def ex_net(X, T):
        s, _ = hn.to_sy(X)
        return hn.from_sy(gt.interp("ustar_a1", s, (T / dt).round().long()), torch.zeros_like(X[..., 1:]))

    torch.manual_seed(seed)
    deltas = {v: [] for v in KINDS}
    nmask = ntot = 0
    for xs, bs in R.forward_chunks(ex_step, n):
        D, _ = R.D(ex_net, xs, bs)
        base = D + R.log_phys(xs, bs) + hn.BETA * hn.U(xs[:, -1])
        for v in KINDS:
            deltas[v].append(base - runs[v].log_PB(helpers[v], xs))
        rs = gt.interp("rev_star", hn.to_sy(xs[:, 2:])[0], torch.arange(2, N + 1))
        nmask += int((~torch.isfinite(rs)).sum())
        ntot += rs.numel()
        del xs, bs
    out = {v: stats(torch.cat(deltas[v])) for v in KINDS}
    out["rev_masked_frac"] = nmask / ntot
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default=os.path.normpath(os.path.join(OUT, "..", "gt_adw_b5_T2.npz")))
    ap.add_argument("--dims", default="2,8,32,128")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--pin", choices=["bb", "ou"], default="ou", help="matters only where the grid reversal is masked")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(OUT, "var_floor.json"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    hn.set_geometry(30.0, 4.0)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    gt = hn.GT(args.gt, torch.device("cpu"))
    R0 = hn.Run(gt, SimpleNamespace(dim=2, pin=args.pin, helper_var="ou"))
    kap = hn.GEO["kappa"]
    wt = dict(kappa=width_term(R0, kap), H_e=width_term(R0, R0.H), H=R0.H, kappa_dt=kap * R0.dt,
              per_kappa_dt=width_term(R0, kap) / (kap * R0.dt))
    print(f"closed-form width-only term per harmonic direction: kappa = {kap:g}: {wt['kappa']:.5f} nats^2 "
          f"(= {wt['per_kappa_dt']:.3f} kappa dt); along e, U1''(s_A) = {R0.H:.3f}: {wt['H_e']:.5f}", flush=True)
    res = dict(args=vars(args), width_term=wt, dims={})
    for d in [int(s) for s in args.dims.split(",")]:
        t0 = time.time()
        r = run_dim(gt, d, args.n, args.pin, args.seed + d)
        r["wall_s"] = time.time() - t0
        res["dims"][d] = r
        print(f"d = {d}: " + "  ".join(f"{v}: Var {r[v]['var_delta']:.4f}" for v in KINDS)
              + f"  masked {r['rev_masked_frac']:.1e}  ({r['wall_s']:.0f} s)", flush=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)

    dims = sorted(res["dims"])
    ref = res["dims"][dims[0]]
    print(f"\nVar delta (nats^2, +- SE), mean delta (nats) and ESS fraction of the a = 1 log-weight residual delta, "
          f"on {args.n} exact-drift forward paths per d (beta 5, T 2, dt 2e-3, kappa {kap:g}), the same paths for all "
          f"three helper variants at a given d.  bb = Brownian-bridge step width; ou = exact harmonic-chain width; "
          f"ou_disc = ou plus the discrete-chain complement mean.  'vs d={dims[0]}' is the change in Var delta from "
          f"the smallest d (prediction: bb about +{wt['kappa']:.4f} per added direction, ou within 0.01); "
          f"'predicted bb-ou' is the closed-form width term H_e + (d-1) kappa, where H_e treats the e well as "
          f"harmonic at U1''(s_A) and so overpredicts here (the e well is anharmonic); the (d-1) kappa part is exact.  "
          f"mean delta = KL - log Z of the unnormalised target, and -log Z grows by (1/2) log(beta kappa / 2 pi) = "
          f"{0.5 * math.log(5.0 * kap / (2 * math.pi)):.4f} nats per complement direction, so its rise with d is the "
          f"normaliser, not the method.")
    hdr = (f"{'d':>4} | {'helper width':>12} | {'Var delta (nats^2)':>20} | {'vs d=' + str(dims[0]) + ' (nats^2)':>16} | "
           f"{'mean delta (nats)':>17} | {'ESS fraction':>12} | {'predicted bb-ou (nats^2)':>24} | "
           f"{'measured bb-ou (nats^2)':>23}")
    print(hdr)
    print("-" * len(hdr))
    for d in dims:
        r = res["dims"][d]
        pred = wt["H_e"] + (d - 1) * wt["kappa"]
        meas = r["bb"]["var_delta"] - r["ou"]["var_delta"]
        for v in KINDS:
            c = r[v]
            print(f"{d:>4} | {v:>12} | {c['var_delta']:>11.4f} +- {c['var_delta_se']:.4f} | "
                  f"{c['var_delta'] - ref[v]['var_delta']:>+16.4f} | {c['mean_delta']:>17.4f} | {c['ess_frac']:>12.4f} | "
                  f"{(f'{pred:.4f}' if v == 'bb' else ''):>24} | {(f'{meas:.4f}' if v == 'bb' else ''):>23}")
    if len(dims) > 1:
        x = torch.tensor([float(d) for d in dims])
        for v in KINDS:
            y = torch.tensor([res["dims"][d][v]["var_delta"] for d in dims])
            slope = float(((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum())
            res.setdefault("slope_per_dim", {})[v] = slope
        print("least-squares slope of Var delta in d (nats^2 per added direction): "
              + ", ".join(f"{v} {res['slope_per_dim'][v]:+.5f}" for v in KINDS)
              + f"; closed-form width term per direction {wt['kappa']:.5f}")
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
