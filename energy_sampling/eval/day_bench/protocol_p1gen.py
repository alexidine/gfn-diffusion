"""Inputs and outputs for the published P1 generators (Clari-M, Clari-H, MolCrystalFlow) on one Day molecule, around
the generators' own command-line tools, which run in their own environments.

  prep     (benchmark environment, licensed CSD Python API) writes OUT_DIR/conformer.xyz (Day's conformer),
           OUT_DIR/smiles.txt (the CSD SMILES our exp-6 charges use) and OUT_DIR/z_plan.json: N samples over molecules
           per cell {2, 4, 8} by their frequency among CSD Z' = 1 C/H/N/O/F structures in Day's 26 groups
           (csd_statistics.json, raw count, z_primitive_within_26; the scope's rule for P1 generators that make no Z choice);
           and OUT_DIR/clari_<z>.json, Clari's request file per Z.
  collect  turns a generator's raw output into the protocol's sample folder SAMPLE_DIR/cifs: Clari's CIFs copied as
           they are; MolCrystalFlow's multi-frame extxyz (crystals_z<Z>.xyz, molecule labels in bb_indices) split
           into one labelled extxyz per sample.

usage:
    python -m eval.day_bench.protocol_p1gen prep OUT_DIR REFCODE CONFORMER [--n 500] [--seed 0]
    python -m eval.day_bench.protocol_p1gen collect clari RAW_DIR[,RAW_DIR...] SAMPLE_DIR
    python -m eval.day_bench.protocol_p1gen collect mcf RAW_XYZ[,RAW_XYZ...] SAMPLE_DIR
"""
import argparse
import glob
import json
import os
import shutil

import numpy as np

STATS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'csd_statistics.json')
Z_VALUES = (2, 4, 8)


def z_plan(n, population='CHNOF_zp1'):
    """{Z: samples}: n split over Z_VALUES in proportion to their CSD frequency, largest remainders rounded up."""
    freq = json.load(open(STATS))['populations'][population]['raw']['z_primitive_within_26']['freq']  # every structure, as protocol_random's csd_frequencies
    f = np.array([freq[str(z)] for z in Z_VALUES])
    raw = n * f / f.sum()
    out = np.floor(raw).astype(int)
    out[np.argsort(raw - out)[::-1][:n - out.sum()]] += 1
    return {int(z): int(k) for z, k in zip(Z_VALUES, out)}


def prep(a):
    from ase import Atoms
    from ase.io import write
    from ccdc import io as ccdc_io
    from eval.day_bench.day_landscape import load_reference
    ref = load_reference(a.refcode, a.conformer, ccdc_io.EntryReader('CSD'))
    os.makedirs(a.out_dir, exist_ok=True)
    write(os.path.join(a.out_dir, 'conformer.xyz'), Atoms(numbers=np.asarray(ref.mol.z), positions=np.asarray(ref.mol.pos)))
    open(os.path.join(a.out_dir, 'smiles.txt'), 'w').write(ref.smiles + '\n')
    plan = z_plan(a.n)
    json.dump(dict(refcode=a.refcode, conformer=a.conformer, smiles=ref.smiles, n=a.n, seed=a.seed, z=plan),
              open(os.path.join(a.out_dir, 'z_plan.json'), 'w'), indent=1)
    for z, k in plan.items():
        json.dump(dict(requests=[dict(id=f'{a.refcode}_z{z}', smiles=ref.smiles, copies=z, samples=k)]),
                  open(os.path.join(a.out_dir, f'clari_{z}.json'), 'w'), indent=1)
    print(f'{a.refcode}: {ref.smiles}; samples by molecules per cell {plan}', flush=True)


def collect(a):
    from ase.io import read, write
    out = os.path.join(a.sample_dir, 'cifs')
    os.makedirs(out, exist_ok=True)
    k = 0
    for src in a.raw.split(','):
        if a.kind == 'clari':
            for p in sorted(glob.glob(os.path.join(src, '**', '*.cif'), recursive=True)):
                shutil.copy(p, os.path.join(out, f'sample_{k:06d}.cif'))
                k += 1
        else:
            for atoms in read(src, index=':', format='extxyz'):
                assert 'bb_indices' in atoms.arrays, f'{src}: a frame without molecule labels'
                write(os.path.join(out, f'sample_{k:06d}.extxyz'), atoms, format='extxyz')
                k += 1
    print(f'{k} samples written to {out}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='step', required=True)
    p = sub.add_parser('prep')
    p.add_argument('out_dir')
    p.add_argument('refcode')
    p.add_argument('conformer')
    p.add_argument('--n', type=int, default=500)
    p.add_argument('--seed', type=int, default=0)
    c = sub.add_parser('collect')
    c.add_argument('kind', choices=('clari', 'mcf'))
    c.add_argument('raw')
    c.add_argument('sample_dir')
    a = ap.parse_args()
    prep(a) if a.step == 'prep' else collect(a)


if __name__ == '__main__':
    main()
