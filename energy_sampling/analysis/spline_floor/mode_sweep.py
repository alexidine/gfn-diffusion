"""Representational floor of the NF's RQ spline on synthetic 1-D targets, for the bins rule: M equal-weight Gaussian
modes of width sigma on a row (bounded: normal restricted to [-1, 1]; circular: wrapped, period 2), centres evenly
spaced with a fixed random jitter, swept over M, sigma, bins K and the height floor h_min. Each cell is one converged
spline fit (spline1d.fit: best of 13 starts, LBFGS polish), KL(p||q) on a midpoint grid with >= 12 points per sigma.

    CUDA_VISIBLE_DEVICES=-1 python analysis/spline_floor/mode_sweep.py --kind b --out analysis/spline_floor/out/sweep_b.jsonl
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
sys.path.insert(0, HERE)
from spline1d import fit, standard_inits  # noqa: E402

torch.set_default_dtype(torch.float64)


def density(xg, centres, sigma, circular):
    d = xg[:, None] - centres[None, :]
    if circular:
        d = torch.remainder(d + 1, 2) - 1
        d = d[..., None] + 2.0 * torch.arange(-2, 3)
    lp = -0.5 * (d / sigma) ** 2
    lp = torch.logsumexp(lp.reshape(xg.shape[0], -1), -1)
    p = torch.exp(lp - lp.max())
    dx = float(xg[1] - xg[0])
    return p / (p.sum() * dx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', default='b')
    ap.add_argument('--out', required=True)
    ap.add_argument('--modes', default='1,2,4,8,16')
    ap.add_argument('--sigmas', default='0.02')
    ap.add_argument('--bins', default='8,12,16,24,32,48,64')
    ap.add_argument('--hmins', default='1e-7')
    args = ap.parse_args()
    torch.set_num_threads(2)
    circ = args.kind == 'c'
    done = set()
    if os.path.exists(args.out):
        for l in open(args.out):
            r = json.loads(l)
            done.add((r['M'], r['sigma'], r['bins'], r['h_min']))
    rng = np.random.default_rng(0)
    for M in [int(m) for m in args.modes.split(',')]:
        span = 2.0 if circ else 1.6           # bounded: keep centres 0.2 off the walls
        base = (np.arange(M) + 0.5) / M * span - span / 2
        jit = rng.uniform(-0.15, 0.15, M) * span / M
        centres = torch.tensor(base + jit + (0.0 if circ else 0.0))
        for sigma in [float(s) for s in args.sigmas.split(',')]:
            G = int(max(8192, 2.0 / (sigma / 12.0)))
            dx = 2.0 / G
            xg = -1 + dx * (torch.arange(G) + 0.5)
            p = density(xg, centres, sigma, circ)
            for K in [int(b) for b in args.bins.split(',')]:
                for hm in [float(h) for h in args.hmins.split(',')]:
                    if (M, sigma, K, hm) in done:
                        continue
                    t0 = time.time()
                    r = fit(xg, p, dx, K, circ, hm, 2.0, standard_inits(xg, p, dx, K, hm, circ))
                    rec = dict(kind=args.kind, M=M, sigma=sigma, bins=K, h_min=hm, kl=r['kl'],
                               kl_uniform_init=r['per_init'].get('uniform'), best_init=r['best_init'],
                               grad=r['grad'], grid=G, sec=time.time() - t0)
                    with open(args.out, 'a') as f:
                        f.write(json.dumps(rec) + '\n')
                    print(args.kind, M, sigma, K, hm, f"KL {r['kl']:.5f} uniform-init {rec['kl_uniform_init']:.5f}",
                          f"{rec['sec']:.1f}s", flush=True)


if __name__ == '__main__':
    main()
