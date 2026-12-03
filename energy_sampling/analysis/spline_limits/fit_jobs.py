"""Fit one spline row (crystal NF settings: h_min 1e-7, tied factor 2, width floor 1e-3) to every grid density of a
survey file (partB_*_dens.pt, partC_dens.pt) at several bin counts; KL(p || q) per (item, bins) to a per-worker jsonl.
Floors are upper bounds (best of 13 starts + LBFGS; --effort high for the heavier search).

    CUDA_VISIBLE_DEVICES=-1 python fit_jobs.py DENS.pt OUTSTEM --bins 16,32,64 --worker 0 --workers 4
"""
import argparse
import glob
import json
import os
import time

import torch

from common import fit_grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dens')
    ap.add_argument('outstem')
    ap.add_argument('--bins', default='16,32,64')
    ap.add_argument('--effort', default='std')
    ap.add_argument('--only', default=None, help='comma list of item ids')
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--workers', type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(2)
    D = torch.load(a.dens, weights_only=False)
    dx = float(D['dx'])
    G = int(round(2.0 / dx))
    xg = -1 + dx * (torch.arange(G, dtype=torch.float64) + 0.5)
    done = set()
    for path in glob.glob(a.outstem + '_w*.jsonl'):
        for l in open(path):
            r = json.loads(l)
            done.add((r['id'], r['bins'], r['effort']))
    only = None if a.only is None else set(a.only.split(','))
    jobs = [(it, K) for it in D['items'] for K in [int(b) for b in a.bins.split(',')]
            if only is None or it['id'] in only]
    out = f'{a.outstem}_w{a.worker}.jsonl'
    for i, (it, K) in enumerate(jobs):
        if i % a.workers != a.worker or (it['id'], K, a.effort) in done:
            continue
        p = it['p'].double()
        p = p / (p.sum() * dx)
        t0 = time.time()
        r = fit_grid(xg, p, dx, K, it['circular'], 1e-7, 2.0, None, a.effort)
        rec = {k: v for k, v in it.items() if k != 'p'}
        rec.update(bins=K, effort=a.effort, kl=r['kl'], kl_fine=r['kl_fine'], kl_uniform_init=r['kl_uniform_init'],
                   best_init=r['best_init'], grad=r['grad'], sec=time.time() - t0)
        with open(out, 'a') as f:
            f.write(json.dumps(rec) + '\n')
        print(it['id'], K, a.effort, f"KL {r['kl']:.5f} grad {r['grad']:.1e} {rec['sec']:.1f}s", flush=True)


if __name__ == '__main__':
    main()
