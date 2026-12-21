"""Size-corrected coverage, distribution distance, energies and group statistics for the benchmark report (owner review
of 2026-12-20: absolute coverage says more about the landscape's size than about the sampler).

Definitions, per molecule with K modes and per sampler
- a draw counts for one mode, the nearest it lies within the tolerance of (some draws lie within it of two).
- score(n) = E[modes found by n of its draws] / [K (1 - (1 - 1/K)^N)], in %, for n <= N = ``N_REF`` = 100: the target is what N
  draws from an ideal sampler find, one whose every draw lands on a mode, each mode equally likely. The expectation is exact
  over random subsets of the draws, so the score rises with n; at n = N it is near-independent of K (over 34 molecules, rank
  correlation -0.14 for our sampler against -0.74 for the share of modes found).
- W: exact 1-Wasserstein distance on RDF distances between the draws (equal weights) and Day's minima that belong to
  modes, in tolerances; ``w`` weighs the minima equally, ``w_boltzmann`` by exp(-E / kT) at 300 K on Day's energies.
- overlap: overlap of the two smoothed densities in RDF space, sum of min(p, q) in %. p and q are Gaussian kernel densities (width
  ``WIDTH`` = 0.5 tolerance) of Day's minima that belong to modes and of the relaxed draws; averaging min(1, q/p) over the minima
  estimates it, so only draw-to-minimum and minimum-to-minimum distances are needed. Unweighted on purpose: Boltzmann
  weights on the minima change little, and on the relaxed draws they reward relaxation (random search nearly ties).
- mean_energy: relaxed draws' mean energy above the molecule's lowest Day minimum, both in our FF (kJ/mol per molecule).
- distinct: exp(entropy) of the relaxed draws over their nearest Day minimum, an effective number of different structures.
- unmatched: relaxed, converged, clash-free draws farther than ``FAR`` tolerances from EVERY Day minimum; unmatched_low
  those of them within 8 kJ/mol of Day's lowest minimum in our FF; below_day all draws more than 0.5 kJ/mol below it.

Writes INTERIM/dash/: stats.csv (molecule, sampler), curves.csv (molecule, sampler, relaxation depth, draws, score), scores.csv (molecule, sampler, subset, score at N_REF; subsets all,
inside, outside the four groups, in_group = inside with n draws whose relaxed structure is in the four groups),
group_stats.csv (molecule, space group; our draws) and group_weights.csv (molecule, weighting; our draws reallocated over the
groups by CSD frequency, the model's shares or Day's shares, ``N_WEIGHT`` draws against as many ideal draws) and mass.csv
(space group; mean share of the Boltzmann mass of Day's minima in our FF over all their groups, and CSD frequency).

usage (CPU, one process, under a minute; from energy_sampling/):  python -m eval.day_bench.report_stats INTERIM
"""
import argparse
import csv
import os
import re

import numpy as np
from scipy.special import gammaln, logsumexp, softmax

from eval.day_bench import protocol_report as pr
from eval.day_bench.protocol_random import DAY_GROUPS, csd_frequencies

GROUPS = (2, 14, 19, 61)
DEPTHS = (0, 10, 30, 100, 300, 500)
COUNTS = (1, 2, 5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100)
WIDTH = 0.5  # Day's minima are 1.6 tolerances apart (median): at 1.0 the kernels of neighbours merge
N_REF, N_WEIGHT, FAR, CLASH, WINDOW, KT_MODEL, F_TOL = 100, 60, 3.0, 0.75, 8.0, 2.5, 1.93


def ideal(n, K):
    """modes ``n`` draws from the ideal sampler over ``K`` equally likely modes find"""
    return K * (1 - (1 - 1 / np.asarray(K, float)) ** n)


def p_miss(N, c, n):
    """probability that ``n`` of ``N`` draws, chosen at random, include none of the ``c`` that find a mode"""
    c = np.asarray(c, float)
    lo = np.maximum(N - c - n, 0)
    return np.where(N - c >= n, np.exp(gammaln(N - c + 1) - gammaln(lo + 1) - gammaln(N + 1) + gammaln(N - n + 1)), 0.0)


def nearest_only(found, z, rows, key, depth, lab_of):
    """``found`` [draws, all modes] with each draw kept only for the nearest of the modes it finds"""
    at = {f: i for i, (s, k, f) in enumerate(zip(z['label'], z['depth'], z['fname'])) if s == key and k == depth}
    out = np.zeros_like(found)
    for j in np.nonzero(found.any(1))[0]:
        d = np.full(found.shape[1], np.inf)
        np.minimum.at(d, lab_of, z['D'][at[rows[j]['file']]])
        out[j, np.where(found[j], d, np.inf).argmin()] = True
    return out


def score(found, n, target=N_REF):
    """score(n) in % from a [draws, modes] bool matrix, against ``target`` ideal draws; nan with fewer than ``n`` draws or no
    mode"""
    N, K = found.shape
    if N < n or K == 0:
        return np.nan
    return 100 * (1 - p_miss(N, found.sum(0), n)).sum() / ideal(target, K)


def allocate(shares, n):
    x = np.asarray(shares) * n
    out = np.floor(x).astype(int)
    for i in np.argsort(-(x - out))[:n - out.sum()]:
        out[i] += 1
    return out


def wasserstein(D, b=None):
    import ot
    a = np.full(len(D), 1 / len(D))
    b = np.full(D.shape[1], 1 / D.shape[1]) if b is None else b / b.sum()
    return float(ot.emd2(a, b, D.astype(float), numItermax=1_000_000))


def overlap(D, R, width=WIDTH):
    """overlap (%) of the smoothed densities of draws and minima, from distances ``D`` [draws, minima] and ``R`` [minima,
    minima] in tolerances"""
    k = lambda x: np.exp(-x ** 2 / (2 * width ** 2)).mean(0)  # noqa: E731
    return 100 * float(np.minimum(1.0, k(D) / k(R)).mean())


def read(p):
    with open(p, encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('interim')
    I = ap.parse_args().interim
    zsg = {(r['molecule'], int(r['group'])): r for r in read(f'{I}/dash/zsg.csv')}
    landed = {(r['molecule'], r['file']): int(r['relaxed_0.5']) for r in read(f'{I}/dash/sg_draws.csv')}
    trained = {(r['molecule'], r['sampler']): r['trained'] for r in read(f'{I}/dash/reach.csv')}
    stats, scores, curves, groups, weights = [], [], [], [], []
    mass = {}
    for m in [r['molecule'] for r in read(f'{I}/dash/molecules.csv') if r['status'] == 'in draft']:
        z = dict(np.load(f'{I}/{m}/score_all.npz'))
        for k in ('label', 'fname'):
            z[k] = z[k].astype(str)
        tol = float({r['level']: r for r in read(f'{I}/{m}/calibration/compack_calibration.csv')}['15/20']['tolerance'])
        of = pr.modes(z['D_ref'], tol)
        win = pr.mode_table(z, of, WINDOW)['in_window']
        inside = pr.modes_inside(z, of, GROUPS)[win]
        member = win[of]
        e_day = np.where(np.isfinite(z['ref_corrected_rel']), z['ref_corrected_rel'], z['ref_fitdma_rel'])[member]
        R = np.maximum(z['D_ref'], z['D_ref'].T)[np.ix_(member, member)] / tol
        lowest = z['ref_e'].min()
        for g, x in zip(z['ref_sg'], softmax(-(z['ref_e'] - lowest) / KT_MODEL)):
            mass.setdefault(int(g), {}).setdefault(m, []).append(float(x))
        for key, name in pr.SAMPLER_NAMES.items():
            rec = f'{I}/{m}/{key}_refined/refine_exp6_tuned.csv'
            if key not in set(z['label']) or not os.path.exists(rec):
                continue
            rows = read(rec)
            found, _ = pr.found_matrices(z, rows, [f'{key}_refined'] * len(rows), key, tol, of, CLASH, DEPTHS)
            F = {k: nearest_only(found[k], z, rows, key, k, of)[:, win] for k in DEPTHS}
            curves += [dict(molecule=m, sampler=name, depth=k, draws=n, score=score(F[k], n)) for k in DEPTHS for n in COUNTS
                       if k == 500 or n == N_REF]
            F = F[500]
            D = {k: z['D'][(z['label'] == key) & (z['depth'] == k)] for k in (0, 500)}
            files = z['fname'][(z['label'] == key) & (z['depth'] == 500)]
            by = {r['file']: r for r in rows}
            e = np.array([float(by[f]['e_500']) for f in files]) - lowest
            ok = np.array([float(by[f]['ov_500']) >= CLASH and float(by[f]['f_500']) <= F_TOL for f in files])
            raw_near = dict(zip(z['fname'][(z['label'] == key) & (z['depth'] == 0)], D[0].argmin(1)))
            same = [raw_near[f] == j for f, j in zip(files, D[500].argmin(1)) if f in raw_near]
            far = ok & (D[500].min(1) > FAR * tol)
            p = np.bincount(D[500].argmin(1), minlength=D[500].shape[1]) / len(D[500])
            p = p[p > 0]
            stats.append(dict(
                molecule=m, sampler=name, trained=trained.get((m, name), ''), draws=len(rows), modes=int(win.sum()),
                score=score(F, N_REF), w=wasserstein(D[500][:, member]) / tol, w_raw=wasserstein(D[0][:, member]) / tol,
                overlap=overlap(D[500][:, member] / tol, R),
                w_boltzmann=wasserstein(D[500][:, member], np.exp(-(e_day - e_day.min()) / pr.KT)) / tol,
                mean_energy=e.mean(), median_energy=np.median(e), lattice_energy=e.mean() + lowest,
                raw_lattice_energy=np.median([float(r['e_0']) for r in rows if r['e_0']]), day_lowest=lowest, found=F.any(0).sum(), distinct=np.exp(-(p * np.log(p)).sum()),
                unmatched=100 * far.mean(), unmatched_low=100 * (far & (e <= WINDOW)).mean(),
                matched_1tol=100 * (ok & (D[500].min(1) <= tol)).mean(), below_day=100 * (ok & (e < -0.5)).mean(),
                same_nearest=100 * np.mean(same)))
            scores += [dict(molecule=m, sampler=name, subset=s, modes=int(k.sum()), score=score(F[:, k], N_REF))
                       for s, k in (('all', np.ones(len(inside), bool)), ('inside', inside), ('outside', ~inside))]
            if key != 'long_ctl':
                continue
            drawn = np.array([int(re.match(r'sample_sg(\d+)_', r['file']).group(1)) for r in rows])
            e_row = np.array([float(r['e_500']) - lowest if r['e_500'] else np.nan for r in rows])
            log_ff = np.array([logsumexp(-(z['ref_e'][z['ref_sg'] == g] - lowest) / KT_MODEL) if (z['ref_sg'] == g).any()
                               else -np.inf for g in GROUPS])
            ff = softmax(log_ff)
            share = {k: np.array([float(zsg[m, g][k]) for g in GROUPS]) for k in ('model', 'csd', 'day')}
            share['ff'] = ff
            for i, g in enumerate(GROUPS):
                k = drawn == g
                groups.append(dict(molecule=m, group=g, draws=int(k.sum()), mean_energy=np.nanmean(e_row[k]),
                                   finds_mode=100 * F[k].any(1).mean(), level=float(zsg[m, g]['level']), log_ff=log_ff[i],
                                   kept_group=100 * np.mean([landed.get((m, r['file'])) == g for r, q in zip(rows, k) if q]),
                                   **{s: v[i] for s, v in share.items()}))
            N = np.array([(drawn == g).sum() for g in GROUPS])
            c = np.array([F[drawn == g].sum(0) for g in GROUPS])
            e_g = np.array([np.nanmean(e_row[drawn == g]) for g in GROUPS])
            for s, v in share.items():
                n = np.minimum(allocate(v, N_WEIGHT), N)
                miss = np.prod([p_miss(N[i], c[i], n[i]) for i in range(len(GROUPS))], axis=0)
                weights.append(dict(molecule=m, weighting=s, draws=int(n.sum()), mean_energy=float((n * e_g).sum() / n.sum()),
                                    score=100 * (1 - miss).sum() / ideal(N_WEIGHT, len(miss))))
    n_mol = len({r['molecule'] for r in stats})
    known = [g for g in mass if g in DAY_GROUPS]
    csd = csd_frequencies('CHNOF_zp1', groups=known)
    masses = [dict(group=g, mass=sum(sum(v) for v in mass[g].values()) / n_mol, csd=csd.get(g, 0.0)) for g in mass]
    masses.sort(key=lambda r: -r['mass'])
    for name, rows in (('mass', masses), ('stats', stats), ('curves', curves), ('scores', scores), ('group_stats', groups), ('group_weights', weights)):
        with open(f'{I}/dash/{name}.csv', 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f'{len({r["molecule"] for r in stats})} molecules, samplers {sorted({r["sampler"] for r in stats})}')


if __name__ == '__main__':
    main()
