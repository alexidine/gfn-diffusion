"""Overlap, recall and where draws end: the coverage measures of the benchmark report (owner 2026-12-21: Day's landscape is not
a thermal sample, so a distance between distributions such as Wasserstein means little; what counts is how much of the
low-energy landscape the draws cover; draft 7: counts of modes found stay confounded by how many modes a molecule has,
hence a kernel measure).

Overlap, the headline from draft 7 on. Per molecule, with one point x_j per low-energy mode (its lowest minimum) and a Gaussian
kernel of width ``WIDTH`` = 0.5 tolerance on RDF distance: p_j and q_j are the smoothed densities at x_j of the modes and of the
draws (a clashing draw adds nothing but counts), c_j = min(1, q_j / p_j), and
    overlap = mean_j c_j / mean_j c_j(500 draws taken at random from the modes themselves),
so 100% is what drawing from Day's own list would give. p_j corrects for crowding; the denominator, which falls with the number of
modes, corrects for landscape size: over 34 molecules the rank correlation with the number of modes is -0.04 (mean of six
learned samplers, five of them within 0.04 of zero and Packora-L at -0.39; 0.18 for random search), against -0.29 without the denominator and -0.75 for the share of modes found. Also given
for subsets of the modes (numerator and denominator over the subset): inside and outside the four groups, and by the mode's energy.
Expectations over subsets of the draws are means over ``ORDERS`` random subsets. ``overlap_width.csv`` repeats it for other widths:
above 0.7 tolerance the learned samplers no longer separate. Tried and not used: density and coverage with nearest-neighbour radii
(Naeem et al. 2020), where random search nearly ties with the learned samplers or the value rises with the number of modes.

Recall and precision as in conformer generation (coverage, COV-R and COV-P of GEOM). Per molecule and sampler:
- mode: Day's minima merged at the COMPACK tolerance (``protocol_report.modes``); it counts within 8 kJ/mol of Day's lowest, on
  Day's energies.
- matched: a draw without severe overlap within the tolerance of a mode's member. A draw may match two modes.
- recall: % of a set of modes matched by at least one draw. Sets: ``low10``, the ``LOWEST`` = 10 most stable on Day's energies
  (the same size for every molecule, so landscape size drops out: rank correlation -0.03 over 34 molecules for our
  sampler, against -0.74 for all modes); ``all``; ``inside`` / ``outside`` the four groups our model draws in.
- low in energy: converged (largest force at most 1.93), no severe overlap, within 8 kJ/mol of Day's lowest minimum, in our FF.
  Needs no matching. Its share of the draws is the precision.
- distinct: number of different structures among the low-energy draws, Day's or not. Complete linkage at one tolerance on
  max_j |d(a, j) - d(b, j)|, j over all Day minima: by the triangle inequality never more than the RDF distance d(a, b), so
  the count is a lower bound (on Day's minima, held out as landmarks, about three quarters of the true count) and no RDF is computed. A bound for groups in
  RDF distance: COMPACK still matches some pairs between one and two tolerances.
- the tolerance is strict: where a sampler misses one of the ten but comes within 3 tolerances, COMPACK matched its nearest draw in
  about four of ten sampled cases, at like rates for our sampler, Packora-L and random search, so recall is a low estimate.
- far (``low_new``, ``distinct_new``): low in energy and more than ``FAR`` = 3 tolerances from every minimum of the reference. NOT
  shown to be new: the reference holds Day's minima up to 10 kJ/mol only (``day_landscape --window 10``), so a far structure may
  sit higher in Day's list, and COMPACK matched 8 of 46 sampled ones to one of their three nearest minima.
- expectations over which n of the draws are taken are exact (``report_stats.p_miss``).

Writes INTERIM/dash/: recall.csv (molecule, sampler; overlaps, recalls, outcome shares in % of the draws and counts, all draws),
recall_curves.csv (molecule, sampler, depth, draws, calls per draw, overlap, low10, all, distinct), overlap_energy.csv (molecule,
sampler, energy bin's lower edge, modes, overlap), overlap_width.csv (molecule, sampler, width, overlap), calibration.csv (molecule,
distance in tolerances and in RDF units, molecules matched).

usage (CPU, one process, about a minute; from energy_sampling/):  python -m eval.day_bench.recall RUN INTERIM [--part 0/1]
"""
import csv
import os
import sys

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from eval.day_bench import protocol_report as pr
from eval.day_bench.report_stats import CLASH, F_TOL, FAR, GROUPS, WINDOW, p_miss, read

LOWEST = 10
DEPTHS = (0, 10, 30, 100, 300, 500)
COUNTS = (1, 5, 10, 20, 35, 50, 75, 100, 150, 200, 300, 400, 500)
ENERGIES = tuple(range(8))  # lower edges of 1 kJ/mol bins of a mode's energy
WIDTH, WIDTHS = 0.5, (0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0)  # tolerances
IDEAL, ORDERS = 500, 40
SKIP = ('mcf', 'oxtal')  # MolCrystalFlow is held back until we trust its setup (owner 2026-12-21)


def write(path, rows):
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def recall(found, n):
    """expected % of the columns of ``found`` [draws, modes] matched by at least one of ``n`` draws taken at random"""
    N, K = found.shape
    return np.nan if K == 0 else 100 * float((1 - p_miss(N, found.sum(0), min(n, N))).mean())


def kernel(x, width):
    return np.exp(-np.asarray(x, float) ** 2 / (2 * width ** 2))


class Overlap:
    """a molecule's overlap measure: ``R`` [modes, modes] distances between the modes' lowest minima, in tolerances"""

    def __init__(self, R, width=WIDTH, seed=0):
        self.width, self.rng = width, np.random.default_rng(seed)
        G = kernel(R, width)
        self.p, K = G.mean(0), len(R)
        counts = self.rng.multinomial(IDEAL, np.full(K, 1 / K), size=200)
        self.ideal = np.minimum(1, counts @ G / IDEAL / self.p).mean(0)  # per mode, expected c_j of ideal draws

    def per_mode(self, D, ok, N, n=None):
        """expected c_j of ``n`` of the ``N`` draws (all when None); ``D`` [scored draws, modes], ``ok`` those that count"""
        k = kernel(D, self.width) * np.asarray(ok)[:, None]
        if n is None or n >= N:
            return np.minimum(1, k.sum(0) / N / self.p)
        pick = np.zeros((ORDERS, N))
        for row in pick:
            row[self.rng.permutation(N)[:n]] = 1
        return np.minimum(1, pick[:, :len(k)] @ k / n / self.p).mean(0)

    def score(self, c, of=None):
        """% of ideal, over the modes ``of`` (bool; all when None)"""
        of = np.ones(len(c), bool) if of is None else of
        return 100 * c[of].mean() / self.ideal[of].mean() if of.any() else np.nan


def clusters(D, cut=1.0):
    """label per row of ``D`` [draws, landmarks] (tolerances): complete linkage on the Chebyshev distance between rows"""
    if len(D) < 2:
        return np.zeros(len(D), int)
    return fcluster(linkage(D, 'complete', metric='chebyshev'), cut, 'distance') - 1


def molecule(I, m):
    z = dict(np.load(f'{I}/{m}/score_all.npz'))
    lab, fn, dep = z['label'].astype(str), z['fname'].astype(str), z['depth']
    tol = float({r['level']: r for r in read(f'{I}/{m}/calibration/compack_calibration.csv')}['15/20']['tolerance'])
    of = pr.modes(z['D_ref'], tol)
    t = pr.mode_table(z, of, WINDOW)
    win = np.nonzero(t['in_window'])[0]
    e_mode = np.where(np.isfinite(t['corrected']), t['corrected'], t['fitdma'])[win]
    e_mode = e_mode - e_mode.min()
    inside = pr.modes_inside(z, of, GROUPS)[win]
    sets = {'low10': np.isin(np.arange(len(win)), np.argsort(e_mode, kind='stable')[:LOWEST]), 'all': np.ones(len(win), bool),
            'inside': inside, 'outside': ~inside}
    lowest = z['ref_e'].min()
    rep = np.array([np.nonzero(of == q)[0][np.argmin(z['ref_e'][of == q])] for q in win])
    R = np.maximum(z['D_ref'], z['D_ref'].T)[np.ix_(rep, rep)] / tol
    np.fill_diagonal(R, 0)
    meter, wide = Overlap(R), {w: Overlap(R, w) for w in WIDTHS}
    rows, curves, energy, widths = [], [], [], []
    for key, name in pr.SAMPLER_NAMES.items():
        rec = f'{I}/{m}/{key}_refined/refine_exp6_tuned.csv'
        if key in SKIP or key not in set(lab) or not os.path.exists(rec):
            continue
        rec = read(rec)
        N, by = len(rec), {r['file']: r for r in rec}
        F = pr.found_matrices(z, rec, [f'{key}_refined'] * N, key, tol, of, CLASH, DEPTHS)[0]
        steps = np.array([float(r['steps'] or 0) for r in rec])
        for d in DEPTHS:
            k = (lab == key) & (dep == d)
            D, val = z['D'][k] / tol, lambda c: np.array([float(by[f][f'{c}_{d}'] or 'nan') for f in fn[k]])  # noqa: B023,E731
            ok = (val('ov') >= CLASH) & (val('f') <= F_TOL)
            low = ok & (val('e') - lowest <= WINDOW)
            size = np.bincount(clusters(D[low])) if low.any() else np.zeros(0)
            distinct = lambda n: float((1 - p_miss(N, size, min(n, N))).sum())  # noqa: B023,E731
            W = F[d][:, win]
            free = val('ov') >= CLASH
            curves += [dict(molecule=m, sampler=name, depth=d, draws=n, calls=np.minimum(steps, d).mean() + 1,
                            overlap=meter.score(meter.per_mode(D[:, rep], free, N, n)),
                            low10=recall(W[:, sets['low10']], n), all=recall(W, n), distinct=distinct(n)) for n in COUNTS]
        near, c = D.min(1), meter.per_mode(D[:, rep], free, N)  # the last depth, 500 steps
        new = low & (near > FAR)
        hit, other = W.any(1), F[500].any(1) & ~W.any(1)
        at = {r['file']: i for i, r in enumerate(rec)}
        i = np.array([at[f] for f in fn[k]])
        hit, other = hit[i], other[i]
        share = lambda q: 100 * float(q.sum()) / N  # noqa: B023,E731
        gap = low & ~hit & ~other
        rows.append(dict(
            molecule=m, sampler=name, draws=N, modes=len(win), overlap=meter.score(c), overlap_inside=meter.score(c, inside),
            overlap_outside=meter.score(c, ~inside), low10=recall(W[:, sets['low10']], N), all=recall(W, N),
            inside=recall(W[:, inside], N), outside=recall(W[:, ~inside], N), modes_inside=int(inside.sum()),
            best=recall(W[:, [int(e_mode.argmin())]], N), low=share(low), distinct=len(size),
            on_mode=share(hit), on_other=share(other), low_near=share(gap & ~new), low_new=share(new & gap),
            rest=100 - share(hit) - share(other) - share(gap), distinct_new=len(np.unique(clusters(D[new]))) if new.any() else 0,
            below_day=share(ok & (val('e') - lowest < -0.5)), severe_raw=100 * np.mean([float(r['ov_0']) < CLASH for r in rec if r['ov_0']]),
            steps=np.median(steps)))
        for e in ENERGIES:
            q = (e_mode >= e) & (e_mode < e + 1 if e < ENERGIES[-1] else e_mode <= WINDOW)
            energy.append(dict(molecule=m, sampler=name, energy=e, modes=int(q.sum()), overlap=meter.score(c, q)))
        widths += [dict(molecule=m, sampler=name, width=w, overlap=o.score(o.per_mode(D[:, rep], free, N))) for w, o in wide.items()]
    return rows, curves, energy, widths, tol


def main():
    P, I = sys.argv[1:3]
    part = [int(x) for x in (sys.argv[sys.argv.index('--part') + 1] if '--part' in sys.argv else '0/1').split('/')]
    mols = [r['molecule'] for r in read(f'{I}/dash/molecules.csv') if r['status'] == 'in draft'][part[0]::part[1]]
    rows, curves, energy, widths, cal = [], [], [], [], []
    for m in mols:
        a, b, c, d, tol = molecule(I, m)
        rows, curves, energy, widths = rows + a, curves + b, energy + c, widths + d
        cal += [dict(molecule=m, tolerance=tol, rdf=q['rdf'], tolerances=float(q['rdf']) / tol, matched=q['nmatched'])
                for q in read(f'{P}/{m}/calibration/compack_calibration_pairs.csv') if q['nmatched'] != '']
        print(m, flush=True)
    end = '' if part[1] == 1 else f'.{part[0]}'
    for n, r in (('recall', rows), ('recall_curves', curves), ('overlap_energy', energy), ('overlap_width', widths), ('calibration', cal)):
        write(f'{I}/dash/{n}.csv{end}', r)
    cols = [c for c in rows[0] if c not in ('molecule', 'sampler')]
    print(f'{len(mols)} molecules, means\n{"":28s}' + ' '.join(f'{c[:8]:>8s}' for c in cols))
    for s in dict.fromkeys(r['sampler'] for r in rows):
        print(f'{s:28s}' + ' '.join(f"{np.nanmean([float(r[c]) for r in rows if r['sampler'] == s]):8.1f}" for c in cols))


if __name__ == '__main__':
    main()
