"""Grid check of the helper's default backward drift (the pin) at any start A, against the exact physical reversal.

For each start the grid of ground_truth.py is built in memory (a = 1 only, nothing written) and each pin is scored as
the trainer's helper error with a zero learned residual:

    err = (beta / 4) sum_{k=2..N} dt E_{q_k} |pin(x, t_k) - rev*(x, t_k)|^2,

q_k the marginal of the exact c = infinity target at t_k (the forward's paths at the optimum), masked where rev* is
undefined, exactly as half_bridge_1d.py's helper_err masks it.  Pins (half_bridge_1d.py --pin):
  bb        -(x - A) / t                                                  Brownian bridge to A
  ou_signed b(x) - 2H (x - A) / expm1(2Ht), H = U''(A)                    the pre-O2 OU default (H < 0 for |A| < 0.577)
  ou        the same with |H| (floored at 1e-9: tends to b(x) - (x - A)/t as H -> 0)
  oulin     b(x) - 2 b(A) e^{-|H|t} - 2|H| (x - m_t) / expm1(2|H|t),  m_t = A + b(A)(1 - e^{-|H|t}) / |H|:
            the exact reversal of the linearised process dX = [b(A) - |H|(X - A)] dt + sigma dW with b(x) in place of
            its linear force; at a minimum (b(A) = 0) it is 'ou'.
Usage: python pin_check.py [--starts -1.2,...] [--out <json>]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ground_truth as G  # noqa: E402

HFLOOR = 1e-9


def pins(x, t, A):
    """x (M,), t (K, 1) -> dict name -> (K, M) drift."""
    H = 12 * A ** 2 - 4
    Hp = max(abs(H), HFLOOR)
    bA = G.b(A)
    out = dict(bb=-(x - A) / t,
               ou_signed=G.b(x) - 2 * H * (x - A) / np.expm1(2 * H * t),
               ou=G.b(x) - 2 * Hp * (x - A) / np.expm1(2 * Hp * t))
    e = np.exp(-Hp * t)
    m = A + bA * (-np.expm1(-Hp * t)) / Hp
    out["oulin"] = G.b(x) - 2 * bA * e - 2 * Hp * (x - m) / np.expm1(2 * Hp * t)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--starts", default="-1.2,deep,-0.9,-0.6,-0.3,0.0,0.3,0.6,shallow,1.2")
    ap.add_argument("--T", type=float, default=2.0)
    ap.add_argument("--dt", type=float, default=2e-3)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    rows = []
    print(f"helper error of the bare pin against the exact reversal, (beta/4) sum dt E_q|pin - rev*|^2 (nats); "
          f"T = {args.T:g}, dt = {args.dt:g}; q = the exact a = 1 target's marginal")
    hdr = "U''(A)"
    print(f"{'start A':>9s} {hdr:>7s} {'b(A)':>7s} | {'bb':>9s} {'ou_signed':>10s} {'ou (|H|)':>9s} {'oulin':>9s} "
          f"| oulin share t<0.1")
    for s in args.starts.split(","):
        A = G.start_of(s) if s in ("deep", "shallow") else float(s)
        out, scal = G.solve(A, args.T, args.dt, 2.5e-3, -1.9, 1.8, [1.0])
        x, pi, logr, logH = out["x"], out["pi"], out["logr"], out["logH_a1"]
        rev = out["rev_star"]
        iA = int(np.argmin(np.abs(x - A)))
        N = logr.shape[0] - 1
        t = (args.dt * np.arange(N + 1))[:, None]
        q = np.exp(np.nan_to_num(logr, nan=-np.inf)) * pi[None, :] * np.exp(logH - logH[0, iA])
        ok = np.isfinite(rev)
        sl = slice(2, N + 1)
        P = pins(x, t[sl], A)
        res = dict(A=float(A), H=float(12 * A ** 2 - 4), bA=float(G.b(A)), KL_pi_pT=scal["KL_pi_pT"],
                   q_mass_T=float(q[N].sum()))
        early = t[sl, 0] < 0.1
        for name, p in P.items():
            d2 = np.where(ok[sl], (p - np.where(ok[sl], rev[sl], 0.0)) ** 2, 0.0)
            per_k = (q[sl] * d2).sum(1) * args.dt * G.BETA / 4
            res[name] = float(per_k.sum())
            res[name + "_early"] = float(per_k[early].sum())
        rows.append(res)
        print(f"{A:+9.4f} {res['H']:7.2f} {res['bA']:+7.3f} | {res['bb']:9.3f} {res['ou_signed']:10.3f} "
              f"{res['ou']:9.3f} {res['oulin']:9.3f} | {res['oulin_early'] / max(res['oulin'], 1e-30):.2f}", flush=True)
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump(rows, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
