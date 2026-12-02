"""Representational floor of the NF's RQ spline on the toy-ladder targets (analysis/toy_ladder/target.py).

For one problem: the exact 1-D marginal of row 0 and exact conditionals p(x_j | x_<j) at n_cond conditioning points
drawn from p (the one-block flow's natural order 0..N-1), each fitted by ONE spline (spline1d.fit, KL(p||q) on a
midpoint grid) across a sweep of bins K and bin-height floors h_min. Writes one JSON line per (density, K, h_min).

    CUDA_VISIBLE_DEVICES=-1 python analysis/spline_floor/toy_floor.py --problem UBase --out analysis/spline_floor/out/toy_UBase.jsonl
"""
import argparse
import json
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', 'toy_ladder')))

from target import MixtureTarget  # noqa: E402
from spline1d import fit, standard_inits, bin_layout  # noqa: E402

torch.set_default_dtype(torch.float64)
_U = dict(N=4, kinds='bcbc', M=4, sigma=0.02, d_c=0)
PROBLEMS = {'UBase': _U, 'UMany': dict(_U, M=16, weight_spread=2.5), 'UStr': dict(_U, aniso=10.0),
            'UDim8': dict(_U, N=8, kinds='bcbcbcbc')}
LOG2PI = math.log(2 * math.pi)


def row_density(t, c, j, x_prev, xg):
    """Target density of row j on grid xg given rows < j = x_prev (None for the marginal of row 0), normalised on the
    grid; plus the number of modes holding >= 1e-3 of the conditional's mass and their effective weights."""
    mu = t.mu(c)[0]                     # [M, N]
    sig = t.sig                         # [M, N]
    lw = t.log_w(c)[0].clone()          # [M]
    for i in range(j):                  # the conditioning rows' own densities
        d = x_prev[i] - mu[:, i]
        if bool(t.circ[i]):
            dw = torch.remainder(d + 1, 2) - 1
            dw = dw[:, None] + t.img
            lw += torch.logsumexp(-0.5 * (dw / sig[:, i:i + 1]) ** 2, -1) - torch.log(sig[:, i]) - 0.5 * LOG2PI
        else:
            lw += -0.5 * (d / sig[:, i]) ** 2 - torch.log(sig[:, i]) - 0.5 * LOG2PI
    for d_ in range(j + 1, t.N):        # later rows integrate to their box mass
        if not bool(t.circ[d_]):
            s = sig[:, d_]
            lw += torch.log(torch.special.ndtr((1 - mu[:, d_]) / s) - torch.special.ndtr((-1 - mu[:, d_]) / s))
    d = xg[:, None] - mu[None, :, j]    # [G, M]
    s = sig[:, j]
    if bool(t.circ[j]):
        dw = (torch.remainder(d + 1, 2) - 1)[..., None] + t.img
        lc = torch.logsumexp(-0.5 * (dw / s[None, :, None]) ** 2, -1) - torch.log(s) - 0.5 * LOG2PI
    else:
        lc = -0.5 * (d / s) ** 2 - torch.log(s) - 0.5 * LOG2PI
    # effective mode weights of the 1-D conditional (box mass of row j folded in)
    if bool(t.circ[j]):
        lm = torch.zeros_like(lw)
    else:
        lm = torch.log(torch.special.ndtr((1 - mu[:, j]) / s) - torch.special.ndtr((-1 - mu[:, j]) / s))
    w_eff = torch.softmax(lw + lm, 0)
    lp = torch.logsumexp(lw[None, :] + lc, -1)
    p = torch.exp(lp - lp.max())
    dx = float(xg[1] - xg[0])
    p = p / (p.sum() * dx)
    return p, w_eff, mu[:, j], s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--problem', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--grid', type=int, default=8192)
    ap.add_argument('--n_cond', type=int, default=2)
    ap.add_argument('--bins', default='8,12,16,24,32,48,64')
    ap.add_argument('--cond_bins', default='8,16,32,64')
    ap.add_argument('--tied', type=float, default=2.0)
    ap.add_argument('--rows', default='')
    args = ap.parse_args()
    torch.set_num_threads(2)
    t = MixtureTarget(**PROBLEMS[args.problem], seed=0)
    c = torch.zeros(1, 0)
    G = args.grid
    dx = 2.0 / G
    xg = -1 + dx * (torch.arange(G) + 0.5)
    g = torch.Generator().manual_seed(123)
    xs, _ = t.sample(c.expand(args.n_cond, 0), gen=g)
    dens = [(0, None, None)] + [(j, k, xs[k]) for j in range(1, t.N) for k in range(args.n_cond)]
    if args.rows:
        rows = {int(r) for r in args.rows.split(',')}
        dens = [d for d in dens if d[0] in rows]
    done = set()
    if os.path.exists(args.out):
        for l in open(args.out):
            r = json.loads(l)
            done.add((r['row'], r['cond'], r['bins'], r['h_min']))
    for j, k, xp in dens:
        p, w_eff, mu_j, s_j = row_density(t, c, j, xp, xg)
        n_modes = int((w_eff > 1e-3).sum())
        # row 0 (multi-modal): every bins count; a conditional row: the coarse set. Height floor 1e-7 everywhere and
        # 1e-3 at the leak points (budget: the shared CPU)
        for K in [int(b) for b in (args.bins if j == 0 else args.cond_bins).split(',')]:
            for hm in [1e-7] + ([1e-3] if K in (16, 32, 64) and (j == 0 or K == 32) else []):
                key = (j, -1 if k is None else k, K, hm)
                if key in done:
                    continue
                t0 = time.time()
                inits = standard_inits(xg, p, dx, K, hm, bool(t.circ[j]))
                r = fit(xg, p, dx, K, bool(t.circ[j]), hm, args.tied if args.tied > 0 else False, inits)
                wb, hb = bin_layout(r['theta'], K, hm)
                # knots (x side) within 3 sigma of each mode carrying >= 1e-3 of the row's mass
                zk = torch.cat([torch.zeros(1), torch.cumsum(wb, 0)]) * 2 - 1
                xk = torch.remainder(zk - r['theta'][3 * K] + 1, 2) - 1 if bool(t.circ[j]) else zk
                dd = xk[None, :] - mu_j[w_eff > 1e-3][:, None]
                if bool(t.circ[j]):
                    dd = torch.remainder(dd + 1, 2) - 1
                knots_per_mode = (dd.abs() < 3 * s_j[w_eff > 1e-3][:, None]).sum(1).tolist()
                rec = dict(problem=args.problem, row=j, cond=key[1], kind='c' if bool(t.circ[j]) else 'b',
                           bins=K, h_min=hm, tied=args.tied, kl=r['kl'], best_init=r['best_init'],
                           per_init=r['per_init'], kl_uniform_init=r['per_init'].get('uniform'),
                           grad=r['grad'], n_modes=n_modes, knots_per_mode=knots_per_mode,
                           w_eff=[float(v) for v in w_eff if v > 1e-6],
                           sig_min=float(s_j[w_eff > 1e-3].min()),
                           n_floor_bins=int((hb < 2 * max(hm, 1e-12)).sum()),
                           mass_floor_bins=float(hb[hb < 2 * max(hm, 1e-12)].sum()),
                           sec=time.time() - t0)
                with open(args.out, 'a') as f:
                    f.write(json.dumps(rec) + '\n')
                print(args.problem, j, key[1], K, hm, f"KL {r['kl']:.5f}", r['best_init'],
                      f"uniform-init {r['per_init']['uniform']:.5f}", knots_per_mode, f"{rec['sec']:.1f}s", flush=True)


if __name__ == '__main__':
    main()
