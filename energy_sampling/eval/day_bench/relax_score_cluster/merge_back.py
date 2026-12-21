"""Brings the cluster job's results (one <mol>.tar.gz per molecule) into the local run: unpacks each sampler's relaxed
draws to RUN/<mol>/<sampler>_refined (never over one that already holds a refine csv) and merges the scores into
RUN/<mol>/score_all.npz with ``protocol_score.merge``, which refuses unless the same reference minima were scored with
matching distances. The old file is kept as score_history/score_all_before_cluster_dec20.npz; a molecule that already
has that file is skipped. File paths inside the scores are rewritten from the job's folder to RUN's.

usage (one process, numpy only, from energy_sampling/):
    python -m eval.day_bench.relax_score_cluster.merge_back RESULTS_DIR RUN [--mols a,b]
"""
import argparse
import glob
import os
import tarfile

import numpy as np

from eval.day_bench.protocol_score import merge

TAG = 'score_all_before_cluster_dec20.npz'
PATHS = ('path', 'ref_path', 'dropped_path')


def localised(paths, mol, run):
    """The job's '<work>/<mol>/<folder>/...' paths as 'RUN/<mol>/<folder>/...'."""
    out = []
    for p in paths.tolist():
        head, sep, tail = p.replace('\\', '/').rpartition(f'/{mol}/')
        assert sep, f'{p}: no /{mol}/ in the path'
        out.append(f'{run}/{mol}/{tail}')
    return np.array(out, dtype=str)


def bring(tgz, run):
    mol = os.path.basename(tgz)[:-len('.tar.gz')]
    d = f'{run}/{mol}'
    if os.path.exists(f'{d}/score_history/{TAG}'):
        return f'{mol}: already merged'
    with tarfile.open(tgz) as tar:
        names = tar.getnames()
        new_scores = f'{mol}/score_new.npz'
        if new_scores not in names:
            return f'{mol}: NO SCORES in the results; nothing changed'
        folders = sorted({n.split('/')[1] for n in names if n.count('/') >= 2 and n.split('/')[1].endswith('_refined')})
        take = [f for f in folders if not os.path.exists(f'{d}/{f}/refine_exp6_tuned.csv')]
        tar.extractall(run, members=[m for m in tar.getmembers()
                                     if m.name == new_scores or any(m.name.startswith(f'{mol}/{f}/') for f in take)],
                       filter='data')
    new = dict(np.load(f'{d}/score_new.npz', allow_pickle=False))
    for k in PATHS:
        new[k] = localised(new[k], mol, run)
    out = merge(dict(np.load(f'{d}/score_all.npz', allow_pickle=False)), new)
    np.savez_compressed(f'{d}/score_merged.npz', **out)
    os.makedirs(f'{d}/score_history', exist_ok=True)
    os.replace(f'{d}/score_all.npz', f'{d}/score_history/{TAG}')
    os.replace(f'{d}/score_merged.npz', f'{d}/score_all.npz')
    return f'{mol}: merged {sorted(set(new["label"].tolist()))}; unpacked {take}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('results')
    ap.add_argument('run')
    ap.add_argument('--mols', default='')
    a = ap.parse_args()
    run = a.run.replace('\\', '/').rstrip('/')
    want = set(a.mols.split(',')) if a.mols else None
    for tgz in sorted(glob.glob(os.path.join(a.results, '*.tar.gz'))):
        if want is None or os.path.basename(tgz)[:-len('.tar.gz')] in want:
            try:
                print(bring(tgz, run), flush=True)
            except (SystemExit, Exception) as err:
                print(f'{os.path.basename(tgz)}: FAILED, score file unchanged: {err}', flush=True)


if __name__ == '__main__':
    main()
