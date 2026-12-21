"""Inputs of the cluster CPU job (``run.sbatch``) in one tar: per scoreable molecule its reference conformer as JSON
(``day_landscape.save_reference``; the cluster has no CSD), the relaxed reference minima the scorer reads
(reference.csv, refine csv, deepest depth folder), the conformer xyz SALA's placements are fitted with, and every
relaxation already finished here (its refine csv exists; the csv is written last). Reads RUN, writes only OUT.tar.

usage (one process, from energy_sampling/):
    python -m eval.day_bench.relax_score_cluster.pack RUN OUT.tar [--mols a,b]
"""
import argparse
import csv
import io
import os
import tarfile
import tempfile

SET = 'eval/day_bench/panel/small_random_set.csv'
#: no reference minimum rebuilds (fewer than 3 heavy atoms), so nothing can be scored
EXCLUDED = ('ethlen', 'kemzil')
#: relaxed here before 2026-12-20 18:44, for some or all molecules
RELAXED = ('clari-m', 'mcf')
DEEP = 500


def molecules():
    with open(SET) as fh:
        return [r[0] for r in list(csv.reader(fh))[1:] if r[0] not in EXCLUDED]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('out')
    ap.add_argument('--mols', default='')
    a = ap.parse_args()
    from ccdc import io as ccdc_io
    from eval.day_bench.day_landscape import load_reference, save_reference
    reader = ccdc_io.EntryReader('CSD')
    mols = a.mols.split(',') if a.mols else molecules()
    with tarfile.open(a.out + '.part', 'w') as tar, tempfile.TemporaryDirectory() as tmp:
        for m in mols:
            d = os.path.join(a.run, m)
            js = os.path.join(tmp, f'{m}.json')
            save_reference(load_reference(m.upper(), open(os.path.join(d, 'ref_all', 'conformer.txt')).read().strip(),
                                          reader), js)
            tar.add(js, f'{m}/reference.json')
            tar.add(os.path.join(d, 'p1gen', 'conformer.xyz'), f'{m}/conformer.xyz')
            for f in ('reference.csv', 'refine_exp6_tuned.csv', f'depth_{DEEP}'):
                tar.add(os.path.join(d, 'ref_all', f), f'{m}/ref_all/{f}')
            have = [s for s in RELAXED if os.path.exists(os.path.join(d, f'{s}_refined', 'refine_exp6_tuned.csv'))]
            for s in have:
                tar.add(os.path.join(d, f'{s}_refined'), f'{m}/{s}_refined')
            print(f'{m}: reference, minima' + ''.join(f', {s} relaxed' for s in have), flush=True)
        body = '\n'.join(mols).encode() + b'\n'
        info = tarfile.TarInfo('molecules.txt')
        info.size = len(body)
        tar.addfile(info, io.BytesIO(body))
    os.replace(a.out + '.part', a.out)
    print(f'wrote {a.out}: {len(mols)} molecules, {os.path.getsize(a.out) / 1e6:.0f} MB', flush=True)


if __name__ == '__main__':
    main()
