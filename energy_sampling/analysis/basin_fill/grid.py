"""Run a grid of basin-fill arms on CPU, 3 processes x 3 threads (the local CPU cap), skipping finished outputs.
  python grid.py <out dir> [--shapes a,b] [--steps a,b] [--seeds 0,1,2] [--key value ...]   (extra keys go to every arm)
Writes <out>/<shape>_<step>_s<seed>.jsonl (rounds, then a summary line) and prints one line per finished arm."""
import argparse
import itertools
import json
import multiprocessing as mp
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _one(cfg):
    import torch
    torch.set_num_threads(3)
    from fill import Fill
    try:
        s = Fill(cfg).run()
        return cfg['out'], s['final'], s['wall_s'], None
    except Exception as e:   # an arm that fails is reported, not fatal to the grid
        return cfg['out'], None, None, repr(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--shapes', default='iso,aniso,banana,crystal,lobe,funnel')
    ap.add_argument('--steps', default='exact,iso,curv,qdraw,pcn,pcnl,drift,hess')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--procs', type=int, default=3)
    a, extra = ap.parse_known_args()
    kw = {}
    for k, v in zip(extra[::2], extra[1::2]):
        k = k.lstrip('-')
        try:
            kw[k] = json.loads(v)
        except json.JSONDecodeError:
            kw[k] = v
    cfgs = []
    for sh, st, sd in itertools.product(a.shapes.split(','), a.steps.split(','), [int(x) for x in a.seeds.split(',')]):
        out = os.path.join(a.out, f'{sh}_{st}_s{sd}.jsonl')
        if os.path.exists(out):
            continue
        cfgs.append(dict(kw, shape=sh, step=st, seed=sd, out=out))
    os.makedirs(a.out, exist_ok=True)
    print(f'{len(cfgs)} arms to run', flush=True)
    with mp.get_context('spawn').Pool(a.procs) as pool:
        for out, fin, wall, err in pool.imap_unordered(_one, cfgs):
            name = os.path.basename(out)
            if err:
                print(f'FAILED {name}: {err}', flush=True)
            else:
                print(f"{name}: kl {fin['kl']:.2f} cov {fin['cov']:.2f} tail {fin['cov_tail']:.2f} "
                      f"ng {fin.get('cov_ng', float('nan')):.2f} waste {fin['waste']:.2f} ({wall:.0f}s)", flush=True)


if __name__ == '__main__':
    main()
