"""MXtalGFlow's learned space-group preferences per molecule against Day's landscapes (owner request 2026-12-20).

The model carries a level per (molecule, space group), a learned log partition function up to a per-group constant
(``protocol_model.level_logits``; docs/wiki/space-group-levels.md). Shares over its four groups, per molecule:
- model: softmax(log b_g + L(m, g) - mean over molecules of L(., g)), with b the CSD frequencies ('level' weights of
  ``protocol_model``, centred on the molecules read here);
- CSD: b_g, the same for every molecule; the benchmark draws with these, so the levels do not affect any draw;
- Day: softmax of log sum exp(-E/kT) over Day's FIT+DMA minima of the group at the model's temperature. Minima only, no
  basin widths, and another force field than the model's: a rough reference.
TV: total variation distance from Day's shares (0 identical, 1 disjoint).

Writes INTERIM/dash/zsg.csv: molecule, group, level, model, csd, day (shares), log_mass (nan: no Day minimum in the
group), tv_model, tv_csd.

usage (CPU, one process; the 3.7 GB checkpoint is memory-mapped; licensed CSD for the conformers' SMILES):
    python -m eval.day_bench.zsg_levels RUN INTERIM CKPT CONFIG
"""
import argparse
import csv
import glob
import os

import numpy as np
from scipy.special import logsumexp, softmax

SET = 'eval/day_bench/panel/small_random_set.csv'


def shares(levels, log_mass, b):
    """(model, day) shares [molecule, group] from the levels, Day's log masses (-inf: none) and CSD frequencies ``b``"""
    return softmax(np.log(b) + levels - levels.mean(0), axis=1), softmax(log_mass, axis=1)


def total_variation(p, q):
    return 0.5 * np.abs(p - q).sum(1)


def day_log_mass(folder, groups, kT):
    rows = {}
    for p in sorted(glob.glob(os.path.join(folder, '*.csv'))):
        for r in csv.DictReader(open(p)):
            rows.setdefault(r['id'], (int(r['spacegroup']), float(r['energy'])))
    sg, e = (np.array(v) for v in zip(*rows.values()))
    e = e - e.min()
    return [logsumexp(-e[sg == g] / kT) if (sg == g).any() else -np.inf for g in groups]


def main():
    ap = argparse.ArgumentParser()
    for k in ('run', 'interim', 'ckpt', 'config'):
        ap.add_argument(k)
    ap.add_argument('--fitdma', default='D:/crystal_datasets/day1000_fitdma/FIT-DMA_Landscapes')
    a = ap.parse_args()
    import torch
    from eval.day_bench.day_landscape import csd_reader, load_reference
    from eval.day_bench.protocol_model import condition_row, level_logits, load_policy
    from eval.day_bench.protocol_random import csd_frequencies
    torch.set_num_threads(2)
    gfn, ef, cfg, T, _, step = load_policy(a.ckpt, a.config, 'cpu')
    groups = [int(g) for g in cfg['space_groups']]
    print(f'step {step}, T {T}, groups {groups}', flush=True)
    mols = [r['refcode'] for r in csv.DictReader(open(SET))]
    reader = csd_reader('day:')
    L, D = [], []
    for m in mols:
        ref = load_reference(m.upper(), open(os.path.join(a.run, m, 'ref_all', 'conformer.txt')).read().strip(), reader)
        row = condition_row(np.asarray(ref.mol.z), np.asarray(ref.mol.pos), f'day_{m}')
        L.append([float(v) for v in level_logits(gfn, ef, row, groups, T, 'cpu')])
        D.append(day_log_mass(os.path.join(a.fitdma, m), groups, T))
    L, D = np.array(L), np.array(D)
    freq = csd_frequencies('CHNOF_zp1', groups=groups)
    b = np.array([freq[g] for g in groups])
    pm, pd = shares(L, D, b)
    pc = np.tile(b, (len(mols), 1))
    tm, tc = total_variation(pm, pd), total_variation(pc, pd)
    with open(os.path.join(a.interim, 'dash', 'zsg.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['molecule', 'group', 'level', 'model', 'csd', 'day', 'log_mass', 'tv_model', 'tv_csd'])
        for i, m in enumerate(mols):
            for j, g in enumerate(groups):
                w.writerow([m, g, f'{L[i, j]:.4f}', f'{pm[i, j]:.4f}', f'{b[j]:.4f}', f'{pd[i, j]:.4f}',
                            f'{D[i, j]:.4f}' if np.isfinite(D[i, j]) else 'nan', f'{tm[i]:.4f}', f'{tc[i]:.4f}'])
    print(f'{len(mols)} molecules; mean TV from Day: model {tm.mean():.3f}, CSD {tc.mean():.3f}; model closer on '
          f'{int((tm < tc).sum())}', flush=True)


if __name__ == '__main__':
    main()
