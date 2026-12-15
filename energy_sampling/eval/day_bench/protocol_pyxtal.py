"""PyXtal random baseline for the benchmark protocol: PyXtal's own random molecular crystals (``pyxtal.from_random`` at
its default settings) of Day's rigid conformer, Z' = 1, in the space groups of a plan, written as raw samples
(``cifs/sample_sg<sg>_<k>.extxyz``; ``protocol_refine`` splits them into molecules by their bond graph).

Two steps, because PyXtal lives in its own environment:
  prep      (the benchmark environment, licensed CSD Python API) writes OUT_DIR/conformer.xyz, Day's conformer, and
            OUT_DIR/plan.json, the starts per group: ``csd:N`` over ``--groups`` as ``protocol_random`` allocates them,
            or an explicit ``SG:N[,SG:N...]``.
  generate  (PyXtal's environment, e.g. C:/Users/mikem/venvs/pyxtal) reads them and writes the crystals. It imports only
            PyXtal and ASE, so it runs from this file's path.

usage:
    python -m eval.day_bench.protocol_pyxtal prep OUT_DIR REFCODE CONFORMER PLAN [--groups 2,14,19,61]
        [--population CHNOF_zp1]
    <pyxtal python> eval/day_bench/protocol_pyxtal.py generate OUT_DIR [SEED]
"""
import argparse
import json
import os

#: attempts per crystal before it is counted as not generated (PyXtal's from_random can fail to place a molecule)
TRIES = 20


def prep(a):
    import numpy as np
    from ase import Atoms
    from ase.io import write
    from ccdc import io as ccdc_io
    from eval.day_bench.day_landscape import load_reference
    from eval.day_bench.protocol_random import DAY_GROUPS, parse_plan
    ref = load_reference(a.refcode, a.conformer, ccdc_io.EntryReader('CSD'))
    os.makedirs(a.out_dir, exist_ok=True)
    write(os.path.join(a.out_dir, 'conformer.xyz'), Atoms(numbers=np.asarray(ref.mol.z), positions=np.asarray(ref.mol.pos)))
    groups = DAY_GROUPS if a.groups is None else [int(g) for g in a.groups.split(',')]
    plan = parse_plan(a.plan, a.population, groups)
    with open(os.path.join(a.out_dir, 'plan.json'), 'w') as fh:
        json.dump(dict(refcode=a.refcode, conformer=a.conformer, plan=a.plan, groups=groups,
                       starts={str(g): n for g, n in plan}), fh, indent=1)
    print(f'{a.refcode}: plan ' + ', '.join(f'{g}: {n}' for g, n in plan), flush=True)


def generate(a):
    from ase.io import write
    from pyxtal import pyxtal
    from pyxtal.symmetry import Group
    with open(os.path.join(a.out_dir, 'plan.json')) as fh:
        plan = json.load(fh)['starts']
    mol = os.path.join(a.out_dir, 'conformer.xyz')
    raw = os.path.join(a.out_dir, 'cifs')
    os.makedirs(raw, exist_ok=True)
    failed = 0
    for sg, n in sorted((int(g), int(n)) for g, n in plan.items()):
        z = Group(sg)[0].multiplicity  # the general position: Z' = 1
        for k in range(n):
            for t in range(TRIES):
                c = pyxtal(molecular=True)
                try:
                    c.from_random(3, sg, [mol], [z], seed=a.seed * 10_000_000 + sg * 100_000 + k * TRIES + t)
                except Exception:
                    continue
                if c.valid:
                    write(os.path.join(raw, f'sample_sg{sg}_{k:05d}.extxyz'), c.to_ase(), format='extxyz')
                    break
            else:
                failed += 1
        print(f'space group {sg} (Z {z}): {n} requested', flush=True)
    print(f'{sum(int(v) for v in plan.values()) - failed} crystals written to {raw}; {failed} not generated in '
          f'{TRIES} tries', flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='step', required=True)
    p = sub.add_parser('prep')
    p.add_argument('out_dir')
    p.add_argument('refcode')
    p.add_argument('conformer')
    p.add_argument('plan')
    p.add_argument('--groups', default=None)
    p.add_argument('--population', default='CHNOF_zp1')
    g = sub.add_parser('generate')
    g.add_argument('out_dir')
    g.add_argument('seed', nargs='?', type=int, default=0)
    a = ap.parse_args()
    prep(a) if a.step == 'prep' else generate(a)


if __name__ == '__main__':
    main()
