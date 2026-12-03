"""Part A: synthetic limit maps of one RQ spline row (1-D, no network): the floor KL(p || q) of the best fit of one
spline row to an exact density on a grid, over targets that stress one property at a time.

  A1 count    N equal separated Gaussian basins (sigma 0.02 latent units) on a bounded row, N in 1..64
  A2 width    1 and 4 basins, sigma 0.04 .. 0.0003, plus the narrow-floor arms (more effort, free slopes, tied factor 8,
              smaller width floor)
  A3 detail   M big basins, each a broad Gaussian (sigma 0.02, 30% of its mass) carrying k sub-basins (sigma 0.003,
              spacing 0.008, 70% of its mass, unequal weights from a fixed seed); k = 0 is the plain broad basin.
              Plus two non-Gaussian bumps (skew-normal, flat-topped)
  A1n count, narrow: the same at sigma 0.005 and 0.0025 (separated up to N = 64)
  A4 region   N in 1..16 x sigma 0.04 .. 0.00125 at 16 / 32 / 64 bins: the (basins, width) region a bin count handles

Bounded row on [-1, 1] (the NF's 'linear' bounded rows), crystal NF settings unless an arm changes one. Basin
centres evenly spaced over [-0.9, 0.9] with a fixed jitter of up to 15% of the spacing (so no centre sits on a
uniform knot). Grid: midpoints, >= 12 points per narrowest sigma (>= 8192).

    CUDA_VISIBLE_DEVICES=-1 python partA.py --worker 0 --workers 8      # appends to out/partA_w0.jsonl (resumable)
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from common import HERE, fit_grid, gauss_mix, grid, normalise

OUT = os.path.join(HERE, 'out', 'partA_w{}.jsonl')   # one file per worker; readers glob partA_w*.jsonl
BINS = [8, 12, 16, 24, 32, 48, 64, 96, 128]
SIG2 = [0.04, 0.02, 0.01, 0.005, 0.0025, 0.00125, 0.0006, 0.0003]
NARROW = [0.005, 0.0025, 0.00125, 0.0006, 0.0003]
ARMS = [  # name, tied, min_bin, effort
    ('high_effort', 2.0, None, 'high'),
    ('free_slopes', False, None, 'high'),
    ('tied8', 8.0, None, 'std'),
    ('minbin1e-4', 2.0, 1e-4, 'std'),
    ('minbin1e-5', 2.0, 1e-5, 'std'),
    ('minbin1e-5_high', 2.0, 1e-5, 'high'),
    ('free_minbin1e-5_high', False, 1e-5, 'high'),
]


def centres(N, span=1.8, seed=0):
    rng = np.random.default_rng(1000 + N + seed)
    base = (np.arange(N) + 0.5) / N * span - span / 2
    return base + rng.uniform(-0.15, 0.15, N) * span / N


def jobs():
    J = []
    for N in [1, 2, 4, 8, 16, 32, 64]:
        for K in BINS:
            J.append(dict(map='A1', N=N, sigma=0.02, bins=K, arm='base'))
    for N in [1, 4]:
        for s in SIG2:
            for K in [16, 24, 32, 48, 64]:
                J.append(dict(map='A2', N=N, sigma=s, bins=K, arm='base'))
        for s in NARROW:
            for K in [32, 64]:
                for a in ARMS:
                    J.append(dict(map='A2', N=N, sigma=s, bins=K, arm=a[0]))
    for M in [1, 2, 4]:
        for k in [0, 1, 2, 4, 8]:
            for K in BINS:
                J.append(dict(map='A3', M=M, k=k, bins=K, arm='base'))
    for shape in ['skew', 'flat']:
        for M in [1, 4]:
            for K in BINS:
                J.append(dict(map='A3', M=M, k=shape, bins=K, arm='base'))
    for s in [0.005, 0.0025]:
        for N in [1, 2, 4, 8, 16, 32, 64]:
            for K in [16, 24, 32, 48, 64, 96, 128]:
                J.append(dict(map='A1n', N=N, sigma=s, bins=K, arm='base'))
    for N in [1, 2, 4, 8, 16]:
        for s in [0.04, 0.02, 0.01, 0.005, 0.0025, 0.00125]:
            for K in [16, 32, 64]:
                J.append(dict(map='A4', N=N, sigma=s, bins=K, arm='base'))
    return J


def key(j):
    return json.dumps({k: j[k] for k in sorted(j)})


def target(j, min_bin=None):
    """Grid: >= 12 points per sigma, and a step <= half the smallest allowed bin width (2 x min_bin latent units / 4),
    so a spline cannot hide a bin between grid points. Density below 1e-30 of its max is set to 0 (dropped)."""
    mb = 1e-3 if min_bin is None else min_bin
    if j['map'] in ('A1', 'A1n', 'A2', 'A4'):
        G = int(max(8192, math.ceil(2.0 / (j['sigma'] / 12.0)), math.ceil(2.0 / (mb / 2))))
        xg, dx = grid(G)
        c = centres(j['N'])
        if j['N'] == 1:
            c = np.array([0.0123])
        p = gauss_mix(xg, c, j['sigma'], 1.0)
        p = torch.where(p < 1e-30 * p.max(), torch.zeros_like(p), p)
        return xg, dx, normalise(p, dx), dict(
            spacing_over_sigma=(1.8 / j['N']) / j['sigma'])
    # A3
    G = 16384
    xg, dx = grid(G)
    M, k = j['M'], j['k']
    C = centres(M, span=1.6)
    if M == 1:
        C = np.array([0.0123])
    if k == 'skew':
        z = (xg[:, None] - torch.tensor(C)[None, :]) / 0.02
        p = (torch.exp(-0.5 * z ** 2) * 0.5 * (1 + torch.erf(6.0 * z / math.sqrt(2)))).sum(-1)
        return xg, dx, normalise(p, dx), {}
    if k == 'flat':
        z = (xg[:, None] - torch.tensor(C)[None, :]) / 0.03
        p = torch.exp(-z.abs() ** 8).sum(-1)
        return xg, dx, normalise(p, dx), {}
    rng = np.random.default_rng(7)
    cs, ss, ws = [], [], []
    for c in C:
        if k == 0:
            cs.append(c); ss.append(0.02); ws.append(1.0)
            continue
        cs.append(c); ss.append(0.02); ws.append(0.3)
        u = rng.uniform(0.3, 1.0, k)
        u = 0.7 * u / u.sum()
        for i in range(k):
            cs.append(c + 0.008 * (i - (k - 1) / 2)); ss.append(0.003); ws.append(u[i])
    p = gauss_mix(xg, np.array(cs), torch.tensor(ss), torch.tensor(ws))
    return xg, dx, normalise(p, dx), {}


def run(j):
    arm = dict(base=('base', 2.0, None, 'std'), **{a[0]: a for a in ARMS})[j['arm']]
    xg, dx, p, extra = target(j, arm[2])
    t0 = time.time()
    r = fit_grid(xg, p, dx, j['bins'], False, 1e-7, arm[1], arm[2], arm[3])
    return dict(j, **extra, kl=r['kl'], kl_fine=r['kl_fine'], kl_uniform_init=r['kl_uniform_init'], best_init=r['best_init'],
                grad=r['grad'], grid=int(xg.shape[0]), tied=arm[1], min_bin=arm[2], effort=arm[3],
                sec=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--maps', default='A1,A2,A3,A4')
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    torch.set_num_threads(2)
    import glob
    done = set()
    for path in glob.glob(os.path.join(HERE, 'out', 'partA_w*.jsonl')):
        for l in open(path):
            done.add(json.loads(l)['key'])
    out = a.out.format(a.worker)
    maps = a.maps.split(',')
    J = [j for j in jobs() if j['map'] in maps]
    # cheap jobs first within each worker, interleaved across workers
    # costly arms last
    J = [j for j in J if j['arm'] == 'base'] + [j for j in J if j['arm'] != 'base']
    for i, j in enumerate(J):
        if i % a.workers != a.worker or key(j) in done:
            continue
        rec = run(j)
        rec['key'] = key(j)
        with open(out, 'a') as f:
            f.write(json.dumps(rec) + '\n')
        print(j, f"KL {rec['kl']:.5f} grad {rec['grad']:.1e} {rec['sec']:.1f}s", flush=True)


if __name__ == '__main__':
    main()
