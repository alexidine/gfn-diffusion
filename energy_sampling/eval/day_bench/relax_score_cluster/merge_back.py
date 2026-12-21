"""Brings the cluster job's results (one <mol>.tar.gz per molecule) into the local run: unpacks each sampler's relaxed
draws to RUN/<mol>/<sampler>_refined (never over one that already holds a refine csv) and merges the scores into
RUN/<mol>/score_all.npz with ``protocol_score.merge``, which refuses unless the same reference minima were scored with
matching distances. The old file is kept as score_history/score_all_before_<tag>.npz; a molecule that already has that file
is skipped, so each batch of results needs its own --tag. File paths inside the scores are rewritten from the job's folder to RUN's.

usage (one process, numpy only, from energy_sampling/):
    python -m eval.day_bench.relax_score_cluster.merge_back RESULTS_DIR RUN [--mols a,b] [--depths 0,500]
        [--tag cluster_dec20]
--depths unpacks only those relaxation depths' structure files (the report reads 0 and 500; scores hold every depth).
"""
import argparse
import glob
import os
import tarfile

import numpy as np

from eval.day_bench.protocol_score import merge

TAG = 'score_all_before_{}.npz'
FIRST = 'cluster_dec20'
PATHS = ('path', 'ref_path', 'dropped_path')


def localised(paths, mol, run):
    """The job's '<work>/<mol>/<folder>/...' paths as 'RUN/<mol>/<folder>/...'."""
    out = []
    for p in paths.tolist():
        head, sep, tail = p.replace('\\', '/').rpartition(f'/{mol}/')
        assert sep, f'{p}: no /{mol}/ in the path'
        out.append(f'{run}/{mol}/{tail}')
    return np.array(out, dtype=str)


def common_minima(old, new, most=2):
    """both score sets on the reference minima they share, when at most ``most`` differ: a minimum whose rebuild error sits at
    the 0.1 A limit can pass on one machine and not on the other. Every sampler is then judged against the same minima."""
    a, b = old['ref_file'].astype(str), new['ref_file'].astype(str)
    apart = sorted(set(a) ^ set(b))
    if not apart:
        return old, new, apart
    if len(apart) > most:
        raise SystemExit(f'append refused: {len(apart)} reference minima differ')
    out = []
    for z, names in ((old, a), (new, b)):
        keep = ~np.isin(names, apart)
        z = dict(z)
        for k, v in z.items():
            if k == 'D':
                z[k] = v[:, keep]
            elif k == 'D_ref':
                z[k] = v[np.ix_(keep, keep)]
            elif k.startswith('ref_'):
                assert len(v) == len(keep), k
                z[k] = v[keep]
        out.append(z)
    return *out, apart


def bring(tgz, run, depths=None, tag=FIRST):
    """merge one molecule's archive into ``run``; ``depths`` (default all) limits which structure files are unpacked"""
    skip = lambda n: depths is not None and '/depth_' in n and n.split('/depth_')[1].split('/')[0] not in depths  # noqa: E731
    mol = os.path.basename(tgz)[:-len('.tar.gz')]
    d = f'{run}/{mol}'
    kept = f'{d}/score_history/{TAG.format(tag)}'
    if os.path.exists(kept):
        return f'{mol}: already merged'
    with tarfile.open(tgz) as tar:
        names = tar.getnames()
        new_scores = f'{mol}/score_new.npz'
        if new_scores not in names:
            return f'{mol}: NO SCORES in the results; nothing changed'
        folders = sorted({n.split('/')[1] for n in names if n.count('/') >= 2 and n.split('/')[1].endswith('_refined')})
        take = [f for f in folders if not os.path.exists(f'{d}/{f}/refine_exp6_tuned.csv')]
        tar.extractall(run, members=[m for m in tar.getmembers()
                                     if m.name == new_scores or (any(m.name.startswith(f'{mol}/{f}/') for f in take) and not skip(m.name))],
                       filter='data')
    new = dict(np.load(f'{d}/score_new.npz', allow_pickle=False))
    for k in PATHS:
        new[k] = localised(new[k], mol, run)
    old, new, apart = common_minima(dict(np.load(f'{d}/score_all.npz', allow_pickle=False)), new)
    out = merge(old, new)
    np.savez_compressed(f'{d}/score_merged.npz', **out)
    os.makedirs(f'{d}/score_history', exist_ok=True)
    os.replace(f'{d}/score_all.npz', kept)
    os.replace(f'{d}/score_merged.npz', f'{d}/score_all.npz')
    return f'{mol}: merged {sorted(set(new["label"].tolist()))}; unpacked {take}' + (f'; minima left out: {apart}' if apart else '')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('results')
    ap.add_argument('run')
    ap.add_argument('--mols', default='')
    ap.add_argument('--depths', default='')
    ap.add_argument('--tag', default=FIRST)
    a = ap.parse_args()
    depths = set(a.depths.split(',')) if a.depths else None
    run = a.run.replace('\\', '/').rstrip('/')
    want = set(a.mols.split(',')) if a.mols else None
    for tgz in sorted(glob.glob(os.path.join(a.results, '*.tar.gz'))):
        if want is None or os.path.basename(tgz)[:-len('.tar.gz')] in want:
            try:
                print(bring(tgz, run, depths, a.tag), flush=True)
            except (SystemExit, Exception) as err:
                print(f'{os.path.basename(tgz)}: FAILED, score file unchanged: {err}', flush=True)


if __name__ == '__main__':
    main()
