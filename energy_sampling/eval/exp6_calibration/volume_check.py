"""Does an exp-6 parameter set keep MACE-CSP's density? (docs/design/exp6_calibration_plan.md, evaluation 3)

For each known crystal of a finished evaluation (KDIR: its MACE-CSP-relaxed structure <name>_mlip_min_seed.pt, from
evaluate.known_one), the structure is relaxed under exp-6 and its cell volume compared with MACE-CSP's:
dV = V_exp6 / V_MACE - 1. Published FIT and the run's tuned set are read from the evaluation's own round-trip
relaxations (<name>_exp6_seeds_rt{FIT,tuned}); each further parameter file given is relaxed here (exp-6 only, no MLIP
call) into OUT, a new folder holding copies of the molecule files.

usage: python -m eval.exp6_calibration.volume_check KDIR OUT [--tag EVAL_TAG] [LABEL=PARAMS_JSON ...]
(--tag: the evaluation's eval_tag, e.g. _v2, whose round-trip relaxations give FIT and the tuned set)
Prints a labelled table and writes OUT/volume_check.json.
"""
import json
import os
import shutil
import sys

import numpy as np
import torch

from eval.exp6_calibration import common as C


def cell_volume(r):
    return float(torch.det(r.T_fc.reshape(3, 3).double()).abs())


def relaxed(kdir, name, tag):
    """The exp-6 minimum reached from the MACE-CSP-relaxed structure by run <name>_exp6_seeds_<tag>, or None."""
    from eval.exp6_recall.mirror_test import paired_minima
    base = os.path.join(kdir, f'{name}_exp6_seeds_{tag}')
    if not os.path.exists(base + '_minima.pt'):
        return None
    m = list(torch.load(base + '_minima.pt', weights_only=False))
    s = list(torch.load(base + '.pt', weights_only=False))
    return paired_minima(m, s, 1)[0]


def main():
    from eval.exp6_calibration import roundtrip as RT
    args = sys.argv[1:]
    etag = ''
    if '--tag' in args:
        i = args.index('--tag')
        etag = args[i + 1]
        del args[i:i + 2]
    kdir, out, extra = args[0], args[1], dict(a.split('=', 1) for a in args[2:])
    os.makedirs(out, exist_ok=True)
    panel = json.load(open(os.path.join(kdir, 'panel.json')))
    if not os.path.exists(os.path.join(out, 'panel.json')):
        json.dump(panel, open(os.path.join(out, 'panel.json'), 'w'), indent=1)
    res = {}
    for name in panel:
        seed = os.path.join(kdir, f'{name}_mlip_min_seed.pt')
        if not os.path.exists(seed):
            continue
        v_mace = cell_volume(torch.load(seed, weights_only=False)[0])
        row = {}
        for label, tag in (('FIT', f'rtFIT{etag}'), ('tuned run', f'rttuned{etag}')):
            x = relaxed(kdir, name, tag)
            row[label] = None if x is None else 100.0 * (cell_volume(x) / v_mace - 1.0)
        for label, params in extra.items():
            for f in (f'{name}_mol.pt', f'{name}_mlip_min_seed.pt'):
                if not os.path.exists(os.path.join(out, f)):
                    shutil.copy(os.path.join(kdir, f), os.path.join(out, f))
            tag = 'vol' + ''.join(ch for ch in label if ch.isalnum())
            x = RT.seeds_run(out, name, 'exp6', tag, os.path.join(out, f'{name}_mlip_min_seed.pt'), 8,
                             os.path.abspath(params))[0]
            row[label] = None if x is None else 100.0 * (cell_volume(x) / v_mace - 1.0)
        res[name] = row
    json.dump(res, open(os.path.join(out, 'volume_check.json'), 'w'), indent=1)
    labels = ['FIT', 'tuned run'] + list(extra)
    print(f'\nCell volume of the exp-6 minimum reached from MACE-CSP\'s relaxed known crystal, relative to MACE-CSP\'s '
          f'cell ({len(res)} experimental CSD structures of Day-set molecules, none fitted).')
    print(f'{"parameters":14s} {"relaxed":>7s} {"median dV %":>11s} {"IQR %":>15s} {"|dV| > 3 %":>10s}')
    for label in labels:
        v = np.array([r[label] for r in res.values() if r.get(label) is not None])
        print(f'{label:14s} {len(v):7d} {np.median(v):+11.1f} {np.percentile(v, 25):+7.1f}..{np.percentile(v, 75):+.1f} '
              f'{int((np.abs(v) > 3).sum()):10d}')


if __name__ == '__main__':
    main()
