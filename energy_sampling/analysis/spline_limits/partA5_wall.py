"""Part A5: a pile-up at the wall of a bounded row. The data rows show it (MIPCAS anchors row 6: 16% of anchors within
5e-4 of +-1; acridine anchors row 7: 40%), so its cost to one spline row is measured here.

Target on [-1, 1]: (1 - m) x four Gaussian basins (sigma 0.02, centres as Part A1 N = 4) + m x a half-Gaussian of
width w against the +1 wall. m in {0.03, 0.16, 0.4}, w in {0.002, 0.0005, 0.0001}, 32 and 64 bins, crystal NF settings.
Grid step <= w / 12 (>= 8192 points); KL checked on an 8x finer grid.

    CUDA_VISIBLE_DEVICES=-1 python partA5_wall.py --worker 0 --workers 3     # -> out/partA5_w0.jsonl
"""
import argparse
import glob
import json
import math
import os
import time

import torch

from common import HERE, fit_grid, gauss_mix, grid, normalise
from partA import centres


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--workers', type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(2)
    done = set()
    for p in glob.glob(os.path.join(HERE, 'out', 'partA5_w*.jsonl')):
        for l in open(p):
            r = json.loads(l)
            done.add((r['m'], r['w'], r['bins']))
    jobs = [(m, w, K) for m in (0.03, 0.16, 0.4) for w in (0.002, 0.0005, 0.0001) for K in (32, 64)]
    for i, (m, w, K) in enumerate(jobs):
        if i % a.workers != a.worker or (m, w, K) in done:
            continue
        G = int(max(8192, math.ceil(2.0 / (w / 12))))
        xg, dx = grid(G)
        bg = normalise(gauss_mix(xg, centres(4), 0.02, 1.0), dx)
        wall = torch.exp(-0.5 * ((xg - 1.0) / w) ** 2)
        wall = normalise(wall, dx)
        p = (1 - m) * bg + m * wall
        p = torch.where(p < 1e-30 * p.max(), torch.zeros_like(p), p)
        p = normalise(p, dx)
        t0 = time.time()
        r = fit_grid(xg, p, dx, K)
        rec = dict(map='A5', m=m, w=w, bins=K, kl=r['kl'], kl_fine=r['kl_fine'], kl_uniform_init=r['kl_uniform_init'],
                   grad=r['grad'], grid=G, sec=time.time() - t0)
        with open(os.path.join(HERE, 'out', f'partA5_w{a.worker}.jsonl'), 'a') as f:
            f.write(json.dumps(rec) + '\n')
        print(rec, flush=True)


if __name__ == '__main__':
    main()
