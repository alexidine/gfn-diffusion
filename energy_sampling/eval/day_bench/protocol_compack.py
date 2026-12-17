"""Calibrate the RDF identity tolerance against COMPACK (the benchmark protocol's identity knob,
``docs/design/generator_benchmark_protocol.md`` step 2.1.1), once per molecule landscape.

Pairs of (sample structure at any depth, reference minimum) are drawn from ``protocol_score``'s distances, the same
number from each of ``--bins`` equal-width RDF distance bins on [0, ``--d_max``], so the fit sees every distance
range. Each pair is compared with the CSD Python API's packing similarity at Day's tolerances (30% and 30 degrees) with a
``--shell``-molecule shell (``compack_endpoints.engine``). For each match level m in ``--levels`` (a match being at
least m of the shell overlaid), P(match | RDF distance) is fitted as a non-increasing step function of the distance
(least-squares isotonic fit of the 0/1 match labels sorted by distance, pool-adjacent-violators, equal distances pooled;
``isotonic_tolerance``) and the tolerance is the largest sampled distance whose fitted value is at least ``--p``. The
passing block is the pairs at distances up to the tolerance. The tolerance is NaN, with the reason printed and written
(``nan_reason``) when there are no pairs, when the labels hold one outcome only, when no fitted value reaches ``--p``,
or when the passing block holds fewer than ``MIN_PASS`` pairs. 200 bootstrap refits give its 5-95% range over the
refits that return a tolerance.
A comparison the engine cannot make (no result, or an error such as bond perception failing on a clashing raw
structure) is recorded without a verdict and left out of the fits. Comparisons run in ``--workers`` processes and are
appended as they finish, so a stopped run resumes.

usage (CPU, licensed CSD Python API):
    python -m eval.day_bench.protocol_compack SCORE_NPZ OUT_DIR [--shell 20] [--levels 15,10] [--p 0.9] [--bins 14]
        [--per_bin 25] [--d_max 0.35] [--workers 12] [--seed 0]
refit an existing pairs file without COMPACK (no CSD API needed; --shell, --levels, --p, --seed apply):
    python -m eval.day_bench.protocol_compack --refit PAIRS_CSV OUT_CSV

Writes OUT_DIR/compack_calibration_pairs.csv and OUT_DIR/compack_calibration.csv (one row per match level: level,
pairs, matches, tolerance, tolerance_5, tolerance_95, intercept, slope, n_pass, nan_reason). intercept and slope are
always NaN, kept so the columns match files written by the earlier logistic fit; n_pass is the passing block's size.
"""
import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

_ENGINE, _CRYSTALS, _CIF_DIR = None, {}, None
KEYS = ['structure', 'minimum', 'depth', 'rdf', 'nmatched', 'rmsd', 'seconds', 'error']
MIN_PASS = 10  # fewest pairs in the passing block for a tolerance


def _init(shell, cif_dir):
    global _ENGINE, _CIF_DIR
    from eval.day_bench.compack_endpoints import engine
    _ENGINE = engine()
    _ENGINE.settings.packing_shell_size = shell
    _CIF_DIR = cif_dir


def _crystal(path):
    """The CSD API crystal of ``path``; an extended-XYZ structure is first written as a CIF beside the pairs file."""
    if path not in _CRYSTALS:
        from eval.day_bench.compack_endpoints import read
        if path.endswith('.extxyz'):
            import hashlib
            from ase.io import read as ase_read, write
            cif = os.path.join(_CIF_DIR, hashlib.md5(path.encode()).hexdigest() + '.cif')
            if not os.path.exists(cif):
                atoms = ase_read(path)
                del atoms.arrays['bb_indices']
                write(cif, atoms, format='cif')
            path_read = cif
        else:
            path_read = path
        _CRYSTALS[path] = read(path_read)
    return _CRYSTALS[path]


def _compare(job):
    ps, pr, depth, d = job
    from eval.day_bench import compack_endpoints as ce
    t, err, n, rmsd = time.time(), '', None, None
    try:
        n, rmsd = ce.compare(_ENGINE, _crystal(ps), _crystal(pr), ps, pr)
    except Exception as e:  # a crystal the engine cannot read or perceive: no verdict, recorded
        err = f'{type(e).__name__}: {e}'[:120]
    return dict(structure=ps, minimum=pr, depth=depth, rdf=f'{d:.4f}', nmatched='' if n is None else n,
                rmsd='' if rmsd is None else f'{rmsd:.4f}', seconds=f'{time.time() - t:.2f}', error=err)


def isotonic_decreasing(d, y):
    """Least-squares non-increasing fit of ``y`` against ``d`` by pool-adjacent-violators, pairs at equal ``d`` pooled
    first; returns (the distinct sorted distances, the fitted value at each)."""
    u, inv = np.unique(d, return_inverse=True)
    sums, weights = np.bincount(inv, weights=y), np.bincount(inv).astype(float)
    S, W, L = [], [], []  # per block: label sum, pair count, distinct distances
    for s, w in zip(sums, weights):
        S.append(s)
        W.append(w)
        L.append(1)
        while len(S) > 1 and S[-2] * W[-1] < S[-1] * W[-2]:  # mean rises: pool with the previous block
            s1, w1, l1 = S.pop(), W.pop(), L.pop()
            S[-1] += s1
            W[-1] += w1
            L[-1] += l1
    return u, np.repeat(np.array(S) / np.array(W), L)


def isotonic_tolerance(d, y, p):
    """The largest sampled distance whose isotonic fitted P(y = 1 | d) is at least ``p``; returns (tolerance, passing
    block size = pairs with d <= tolerance, NaN reason or ''). NaN when there are no pairs, when the labels hold one
    outcome only, when no fitted value reaches ``p``, or when the passing block holds fewer than ``MIN_PASS`` pairs."""
    if len(y) == 0:
        return float('nan'), 0, 'no compared pairs'
    if y.min() == y.max():
        return float('nan'), int((y == 1).sum()), 'one outcome only'
    u, fit = isotonic_decreasing(d, y)
    ok = np.nonzero(fit >= p - 1e-12)[0]
    if len(ok) == 0:
        return float('nan'), 0, f'no fitted value reaches P = {p:g} (highest {fit.max():.3f})'
    tol = float(u[ok[-1]])
    n_pass = int((d <= tol).sum())
    if n_pass < MIN_PASS:
        return float('nan'), n_pass, f'passing block holds {n_pass} pairs (< {MIN_PASS})'
    return tol, n_pass, ''


def fit_levels(rows, levels, shell, p, seed=0):
    """One calibration row per match level from compared pairs (rows with a verdict), printing each result."""
    d = np.array([float(r['rdf']) for r in rows])
    n = np.array([int(r['nmatched']) for r in rows])
    rng = np.random.default_rng(seed)
    nan = float('nan')
    res = []
    for m in levels:
        y = (n >= m).astype(float)
        tol, n_pass, why = isotonic_tolerance(d, y, p)
        lo = hi = nan
        if why:
            print(f'match at >= {m}/{shell}: {int(y.sum())} of {len(d)} pairs; no tolerance '
                  f'(WARNING: {why})', flush=True)
        else:
            boot = []
            for _ in range(200):
                k = rng.integers(0, len(d), len(d))
                boot.append(isotonic_tolerance(d[k], y[k], p)[0])
            boot = np.array(boot)
            if np.isfinite(boot).any():
                lo, hi = np.nanpercentile(boot, [5, 95])
            edge = ' (WARNING: the largest sampled distance, a lower bound)' if tol == d.max() else ''
            print(f'match at >= {m}/{shell}: {int(y.sum())} of {len(d)} pairs; RDF tolerance at P = {p}: {tol:.4f} '
                  f'(5-95% {lo:.4f}-{hi:.4f}; {int(np.isnan(boot).sum())} of 200 refits without one); passing block '
                  f'{n_pass} pairs{edge}', flush=True)
        res.append(dict(level=f'{m}/{shell}', pairs=len(d), matches=int(y.sum()), tolerance=round(tol, 4),
                        tolerance_5=round(float(lo), 4), tolerance_95=round(float(hi), 4), intercept=nan, slope=nan,
                        n_pass=n_pass, nan_reason=why))
    return res


def write_calibration(res, path):
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(res[0]))
        w.writeheader()
        w.writerows(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('score_npz', nargs='?')
    ap.add_argument('out_dir', nargs='?')
    ap.add_argument('--refit', nargs=2, metavar=('PAIRS_CSV', 'OUT_CSV'),
                    help='refit an existing pairs file into OUT_CSV without COMPACK')
    ap.add_argument('--shell', type=int, default=20)
    ap.add_argument('--levels', default='15,10')
    ap.add_argument('--p', type=float, default=0.9)
    ap.add_argument('--bins', type=int, default=14)
    ap.add_argument('--per_bin', type=int, default=25)
    ap.add_argument('--d_max', type=float, default=0.35)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    levels = [int(x) for x in a.levels.split(',')]
    if a.refit:
        pairs, out_csv = a.refit
        all_rows = list(csv.DictReader(open(pairs)))
        rows = [r for r in all_rows if r['nmatched'] != '']
        print(f'refit {pairs}: {len(rows)} pairs with a verdict, {len(all_rows) - len(rows)} without', flush=True)
        write_calibration(fit_levels(rows, levels, a.shell, a.p, a.seed), out_csv)
        return
    if a.score_npz is None or a.out_dir is None:
        ap.error('SCORE_NPZ and OUT_DIR are required unless --refit is given')
    z = np.load(a.score_npz)
    D, path, depth, ref_path = z['D'], z['path'].astype(str), z['depth'], z['ref_path'].astype(str)
    rng = np.random.default_rng(a.seed)
    edges = np.linspace(0, a.d_max, a.bins + 1)
    jobs = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        i, j = np.nonzero((D > lo) & (D <= hi))
        pick = rng.choice(len(i), size=min(a.per_bin, len(i)), replace=False)
        jobs += [(path[i[k]], ref_path[j[k]], int(depth[i[k]]), float(D[i[k], j[k]])) for k in pick]
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, 'compack_calibration_pairs.csv')
    done = {(r['structure'], r['minimum']) for r in csv.DictReader(open(out))} if os.path.exists(out) else set()
    todo = [j for j in jobs if (j[0], j[1]) not in done]
    print(f'{len(jobs)} pairs over {a.bins} RDF bins on [0, {a.d_max}]; {len(done)} already compared, {len(todo)} to '
          f'run on {a.workers} workers (shell {a.shell})', flush=True)
    t0 = time.time()
    cif_dir = os.path.join(a.out_dir, 'cif_cache')
    os.makedirs(cif_dir, exist_ok=True)
    with open(out, 'a', newline='') as fh, ProcessPoolExecutor(a.workers, initializer=_init,
                                                               initargs=(a.shell, cif_dir)) as pool:
        w = csv.DictWriter(fh, fieldnames=KEYS)
        if fh.tell() == 0:  # a new or empty file (a header-only file already has its header)
            w.writeheader()
        futures = [pool.submit(_compare, j) for j in todo]
        for k, f in enumerate(as_completed(futures), 1):
            w.writerow(f.result())
            fh.flush()
            if k % 50 == 0 or k == len(futures):
                print(f'  {k} of {len(futures)} in {time.time() - t0:.0f} s', flush=True)

    rows = [r for r in csv.DictReader(open(out)) if r['nmatched'] != '']
    res = fit_levels(rows, levels, a.shell, a.p, a.seed)
    unsettled = sum(1 for r in csv.DictReader(open(out)) if r['nmatched'] == '')
    print(f'{unsettled} pairs without a verdict (left out of the fits)', flush=True)
    write_calibration(res, os.path.join(a.out_dir, 'compack_calibration.csv'))


if __name__ == '__main__':
    main()
