"""Step 2c: the distinct-crystal census and harmonic free energies at the trainer kT (scratch, 2026-12-03).

    CUDA_VISIBLE_DEVICES=-1 python s2c_census.py

Identity, two levels:
  class    exact chart copies of one structure: fingerprint distance D < 1 (s2 identity distance: |dE| < 0.1
           kJ/mol, max centroid-shell difference < 0.05 A, max contact-list difference < 0.05 A), joined by single
           linkage. The measured gap: within-class pairs reach D 0.71 (|dE| <= 1e-3 kJ/mol); no pair lies in
           1 <= D < 1.78.
  crystal  classes merged with their mirror near-copy (owner rule: mirror images are the same crystal): classes a, b
           are merged when the inversion-partner description of a relaxes into b AND that of b relaxes into a
           (s2b_mirror.py, mutual links only).
Harmonic free energy per copy (nats), H = Hessian of f = E_phys / kT in the trainer chart (stored, phys_coverage.pt):
  F_E   = f
  F_H   = f + 0.5 log det H - 6 log 2 pi                         (Laplace, chart volume)
  F_HJ  = F_H + E_jac / kT                                       (plus the trainer's chart Jacobian at the minimum)
A class is represented by its copy with the smallest reduction_en (the trainer's own reduced-cell domain); the spread
of F_HJ over a class's copies is reported as the resolution of the per-class number. A crystal's weight is the sum
of its two mirror classes' weights; a crystal with one class found (unpaired or self-matched) gets twice that
class's weight (every crystal has two mirror sheets; planar approximation for the missing one).
Writes OUT/s2c_census.json and OUT/s2c_census.pt.
"""
import json
import math
import os

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr

from mlib import ART, OUT, fp_distance, log

ph = torch.load(os.path.join(ART, 'phys_coverage.pt'), weights_only=False)
H = ph['H_minima'].double()
fp = torch.load(os.path.join(OUT, 's2_fingerprint.pt'), weights_only=False)
mi = torch.load(os.path.join(OUT, 's2b_mirror.pt'), weights_only=False)
kT = fp['kT']
E = fp['E'].numpy()
S, C = fp['shell'].numpy(), fp['cont'].numpy()
legs = {k: v.numpy() for k, v in fp['legs'].items()}
n = len(E)

D = fp_distance(E, S, C, E, S, C)
iu = np.triu_indices(n, 1)
Du = D[iu]
gap_lo, gap_hi = float(Du[Du < 1].max()), float(Du[Du >= 1].min())
ncls, cls = connected_components(csr_matrix(D < 1), directed=False)
assert (mi['lab'] == cls).all()
dE_in = max(float(np.ptp(E[cls == k])) for k in range(ncls))
log(f'{n} copies -> {ncls} classes; within-class D max {gap_lo:.3f}, between-class D min {gap_hi:.3f}; '
    f'within-class |dE| max {dE_in:.2e} kJ/mol')

# mirror merge: mutual links only
match, bestD = mi['match'], mi['bestD']
mutual = np.array([bestD[a] < 1 and match[a] != a and bestD[match[a]] < 1 and match[match[a]] == a
                   for a in range(ncls)])
selfm = np.array([bestD[a] < 1 and match[a] == a for a in range(ncls)])
A = np.zeros((ncls, ncls), dtype=bool)
for a in range(ncls):
    if mutual[a]:
        A[a, match[a]] = A[match[a], a] = True
ncry, cry_of_cls = connected_components(csr_matrix(A | np.eye(ncls, dtype=bool)), directed=False)
log(f'mirror merge: {int(mutual.sum()) // 2} mutual pairs, {int(selfm.sum())} self-matched, '
    f'{int((~mutual & ~selfm).sum())} unpaired -> {ncry} crystals')

# per-copy free energies
f = E / kT
logdet = torch.linalg.slogdet(H)[1].numpy()
FH = f + 0.5 * logdet - 6 * math.log(2 * math.pi)
FHJ = FH + legs['jacobian_energy'] / kT
red = legs['reduction_en']

cls_rep = np.zeros(ncls, dtype=int)
spreadHJ, spreadH, ncopy = np.zeros(ncls), np.zeros(ncls), np.zeros(ncls, dtype=int)
for k in range(ncls):
    m = np.nonzero(cls == k)[0]
    cls_rep[k] = m[np.argmin(red[m])]
    spreadHJ[k], spreadH[k], ncopy[k] = np.ptp(FHJ[m]), np.ptp(FH[m]), len(m)
cE, cFH, cFHJ = f[cls_rep], FH[cls_rep], FHJ[cls_rep]
cred = red[cls_rep]
log(f'class representatives: reduction_en p50 {np.median(cred):.4f}, max {cred.max():.4f}, share == 0 '
    f'{(cred <= 0).mean():.2f}; F_HJ spread over a class\'s copies p50 {np.median(spreadHJ):.2f}, '
    f'p90 {np.quantile(spreadHJ, .9):.2f} nats (F_H spread p50 {np.median(spreadH):.2f})')

# crystal level
two = np.ones(ncls)
two[~mutual] = 2.0     # self-matched or unpaired: both sheets carried by this class's weight


def crystal_free(cF):
    out = np.zeros(ncry)
    for c in range(ncry):
        m = np.nonzero(cry_of_cls == c)[0]
        out[c] = -np.log(np.sum(two[m] * np.exp(-(cF[m] - cF.min()))))
    return out


xE = np.array([cE[cry_of_cls == c].min() for c in range(ncry)])
xF = {'E': crystal_free(cE), 'H': crystal_free(cFH), 'HJ': crystal_free(cFHJ)}


def counts(v, cuts=(1, 2, 5, 10, 20)):
    v = v - v.min()
    return {str(c): int((v <= c).sum()) for c in cuts}


def shares(F, tops=(1, 5, 20)):
    w = np.exp(-(F - F.min()))
    w = np.sort(w / w.sum())[::-1]
    return {str(t): float(w[:t].sum()) for t in tops}


def reorder(a, b, top=(1, 5, 20)):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    out = dict(spearman=float(spearmanr(a, b).statistic), rank_shift_p50=float(np.median(np.abs(ra - rb))),
               rank_shift_max=int(np.abs(ra - rb).max()), shift_sd_nats=float(np.std((b - a) - np.mean(b - a))),
               shift_range_nats=float(np.ptp(b - a)))
    for t in top:
        out[f'top{t}_overlap'] = int(len(set(np.argsort(a)[:t]) & set(np.argsort(b)[:t])))
    out['lowest_by_b_rank_in_a'] = int(ra[np.argmin(b)])
    return out


res = dict(
    kT_kJ_per_mol=kT, n_copies=n, n_classes=ncls, n_crystals=ncry,
    identity=dict(D_within_max=gap_lo, D_between_min=gap_hi, dE_within_max_kJ=dE_in,
                  mirror_mutual_pairs=int(mutual.sum()) // 2, mirror_self=int(selfm.sum()),
                  mirror_unpaired=int((~mutual & ~selfm).sum())),
    census_E_range_kT=float((E.max() - E.min()) / kT),
    counts_E_classes=counts(cE), counts_E_crystals=counts(xE),
    counts_FHJ_crystals=counts(xF['HJ']), counts_FH_crystals=counts(xF['H']),
    shares_crystals={k: shares(v) for k, v in xF.items()},
    shares_classes=dict(E=shares(cE), H=shares(cFH), HJ=shares(cFHJ)),
    reorder_crystals=dict(H=reorder(xE, xF['H']), HJ=reorder(xE, xF['HJ'])),
    reorder_classes=dict(H=reorder(cE, cFH), HJ=reorder(cE, cFHJ)),
    class_FHJ_copy_spread_nats=dict(p50=float(np.median(spreadHJ)), p90=float(np.quantile(spreadHJ, .9)),
                                    max=float(spreadHJ.max())),
    class_rep_reduction_en=dict(p50=float(np.median(cred)), max=float(cred.max())),
    mirror_pair_dE_kT=dict(p50=float(np.median([abs(cE[a] - cE[match[a]]) for a in range(ncls) if mutual[a]])),
                           max=float(max(abs(cE[a] - cE[match[a]]) for a in range(ncls) if mutual[a]))),
)
json.dump(res, open(os.path.join(OUT, 's2c_census.json'), 'w'), indent=1)
torch.save(dict(cls=cls, cls_rep=cls_rep, cry_of_cls=cry_of_cls, mutual=mutual, selfm=selfm, cE=cE, cFH=cFH,
                cFHJ=cFHJ, xE=xE, xF=xF, ncopy=ncopy, spreadHJ=spreadHJ, f=f, FH=FH, FHJ=FHJ, kT=kT),
           os.path.join(OUT, 's2c_census.pt'))
print(json.dumps(res, indent=1))
