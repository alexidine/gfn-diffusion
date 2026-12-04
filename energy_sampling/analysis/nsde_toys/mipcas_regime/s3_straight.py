"""Step 3: straight-line barrier bounds between distinct neighbouring MIPCAS crystals (scratch, 2026-12-03).

    CUDA_VISIBLE_DEVICES=-1 python s3_straight.py

A. Stored bounds (no new energy on the trainer reward): out/barriers.pt holds the straight-line barrier on the
   trainer reward f_A (mk_dev eLJ reward of 2026-10-16: hard cutoff, chart Jacobian, density, reduction wall,
   bounding, reward clip) between the 654 archive minima of f_A (mipcas_elj_oct05_hessian_archive.pt, same order):
   max of f_A over 21 points of the minimal-image line minus the HIGHER endpoint. Each archive minimum is mapped to
   a physical class by one short LM polish on enveloped E_phys / kT and the s2 fingerprint identity (D < 1 against
   the 632 stored copies). Per class pair and per crystal pair: the minimum stored bound over the archive pairs
   joining them.
B. Bounds on E_phys itself (enveloped, the current trainer's physical leg): for each class, its 3 nearest other
   classes by the symmetric squared Mahalanobis distance d2 = 0.5 dx (H_a + H_b) dx over all copy pairs (minimal
   image); max of f over 41 points of the line between the closest copies, minus the higher and minus the lower
   endpoint (nats = kT).
C. The NEB sample: the 20 lowest crystals by E; for each, its 2 nearest other crystals among those 20 (copy-pair
   d2, mirror siblings excluded); the closest copy pair as endpoints.
Writes OUT/s3_straight.pt and OUT/s3_straight.json.
"""
import json
import os

import numpy as np
import torch

torch.set_num_threads(3)
from mlib import (ART, OUT, Phys, build_ef, fingerprints, fp_distance, get_mol_and_tsf, lm, log,  # noqa: E402
                  min_image, wrap_chart)

ph = torch.load(os.path.join(ART, 'phys_coverage.pt'), weights_only=False)
X, H = ph['x_minima'].double(), ph['H_minima'].double()
fp = torch.load(os.path.join(OUT, 's2_fingerprint.pt'), weights_only=False)
ce = torch.load(os.path.join(OUT, 's2c_census.pt'), weights_only=False)
E, S, C, kT = fp['E'].numpy(), fp['shell'].numpy(), fp['cont'].numpy(), fp['kT']
cls, cry_of_cls = ce['cls'], ce['cry_of_cls']
cry = cry_of_cls[cls]          # crystal of each copy
n, ncls, ncry = len(X), cls.max() + 1, cry_of_cls.max() + 1
f = E / kT
mol, tsf = get_mol_and_tsf()
ef, kT_, _ = build_ef(tsf)
P = Phys(ef, kT, mol, envelope=1.0, chunk=256)
res = {}

# ------------------------------------------------------------------ A. stored trainer-reward bounds
ar = torch.load(os.path.join(ART, 'mipcas_elj_oct05_hessian_archive.pt'), weights_only=False)
br = torch.load(os.path.join(ART, 'barriers.pt'), weights_only=False)
XA, HA = ar['x'].double(), ar['H'].double()
pairs = br['pairs']
pa = torch.tensor([p[0] for p in pairs]); pb = torch.tensor([p[1] for p in pairs])
dx = min_image(XA[pb] - XA[pa])
d2chk = 0.5 * (torch.einsum('ni,nij,nj->n', dx, HA[pa], dx) + torch.einsum('ni,nij,nj->n', dx, HA[pb], dx))
align = float(((d2chk - br['d2']).abs() / br['d2'].abs().clamp_min(1e-9)).max())
log(f'A. archive order check: stored pair d2 vs recomputed from archive x, H: max relative diff {align:.2e}')
xp, st = lm(P, XA, max_it=60, tol=1e-6)
Sp, Cp, _ = fingerprints(P, xp)
Ep = (P.f(xp) * kT).numpy()
Dp = fp_distance(Ep, Sp, Cp, E, S, C)
near = Dp.argmin(1)
okA = Dp.min(1) < 1
a_cls = np.where(okA, cls[near], -1)
log(f'A. archive minima polished on E_phys: converged {int((st == 1).sum())}/{len(st)}; mapped to a stored class '
    f'{int(okA.sum())}/{len(okA)}; classes hit {len(set(a_cls[okA].tolist()))}/{ncls}')
bar = br['barrier'].numpy()
kind = br['kind']
ca, cb_ = a_cls[pa.numpy()], a_cls[pb.numpy()]
valid = (ca >= 0) & (cb_ >= 0)
same_cls = valid & (ca == cb_)
same_cry = valid & (cry_of_cls[np.maximum(ca, 0)] == cry_of_cls[np.maximum(cb_, 0)]) & ~same_cls
diff = valid & (cry_of_cls[np.maximum(ca, 0)] != cry_of_cls[np.maximum(cb_, 0)])
log(f'A. {len(pairs)} stored pairs: same class {int(same_cls.sum())}, mirror siblings {int(same_cry.sum())}, '
    f'different crystals {int(diff.sum())}, unmapped {int((~valid).sum())}')
storedA = {}
for i in np.nonzero(diff)[0]:
    k = (min(cry_of_cls[ca[i]], cry_of_cls[cb_[i]]), max(cry_of_cls[ca[i]], cry_of_cls[cb_[i]]))
    storedA[k] = min(storedA.get(k, np.inf), bar[i])
vA = np.array(list(storedA.values()))
q = lambda v, p: float(np.quantile(v, p))
res['A'] = dict(order_check_max_rel=align, archive_converged=int((st == 1).sum()), archive_mapped=int(okA.sum()),
                n_archive=len(okA), pairs_total=len(pairs), pairs_same_class=int(same_cls.sum()),
                pairs_mirror=int(same_cry.sum()), pairs_diff_crystal=int(diff.sum()),
                pairs_all_p50=q(bar, .5), pairs_all_p90=q(bar, .9),
                nn_pairs_p50=q(bar[kind == 'nn'], .5), nn_pairs_p90=q(bar[kind == 'nn'], .9),
                crystal_pairs=len(vA), crystal_pair_min_bound_p10=q(vA, .1), p50=q(vA, .5), p90=q(vA, .9),
                share_lt1=float((vA < 1).mean()), share_lt3=float((vA < 3).mean()), share_gt6=float((vA > 6).mean()),
                same_class_pairs_p50=q(bar[same_cls], .5) if same_cls.any() else None)
log('A.', json.dumps(res['A']))

# ------------------------------------------------------------------ copy-pair distances
D2 = torch.zeros(n, n, dtype=torch.float64)
for i in range(0, n, 64):
    dd = min_image(X[None] - X[i:i + 64, None])          # [b, n, 12]
    D2[i:i + 64] = 0.5 * (torch.einsum('bnj,bjk,bnk->bn', dd, H[i:i + 64], dd)
                          + torch.einsum('bnj,njk,bnk->bn', dd, H, dd))
D2 = D2.numpy()
np.fill_diagonal(D2, np.inf)


def closest(group_of, ga, gb):
    """closest copy pair between groups ga and gb (group_of maps copy -> group)."""
    ia, ib = np.nonzero(group_of == ga)[0], np.nonzero(group_of == gb)[0]
    blk = D2[np.ix_(ia, ib)]
    i, j = np.unravel_index(blk.argmin(), blk.shape)
    return ia[i], ib[j], blk[i, j]


# class-level distance matrix (min over copies)
DC = np.full((ncls, ncls), np.inf)
for a in range(ncls):
    ia = cls == a
    DC[a] = np.array([D2[np.ix_(ia, cls == b)].min() if b != a else np.inf for b in range(ncls)])
# crystal-level
DX = np.full((ncry, ncry), np.inf)
for a in range(ncry):
    for b in range(ncry):
        if a != b:
            DX[a, b] = DC[np.ix_(cry_of_cls == a, cry_of_cls == b)].min()


# ------------------------------------------------------------------ B. straight lines on E_phys
def straight(i, j, npts=41):
    """max of f on the minimal-image line between copies i and j: returns profile [len(i), npts]."""
    ts = torch.linspace(0, 1, npts, dtype=torch.float64)
    d = min_image(X[j] - X[i])
    pts = wrap_chart((X[i][:, None] + ts[None, :, None] * d[:, None]).reshape(-1, 12))
    return P.f(pts).reshape(len(i), -1)


cand = set()
for a in range(ncls):
    for b in np.argsort(DC[a])[:3]:
        cand.add((min(a, int(b)), max(a, int(b))))
cand = sorted(cand)
ci, cj, cd2 = zip(*[closest(cls, a, b) for a, b in cand])
ci, cj = torch.tensor(ci), torch.tensor(cj)
prof = straight(ci, cj)
hi = torch.maximum(prof[:, 0], prof[:, -1])
lo = torch.minimum(prof[:, 0], prof[:, -1])
bB_hi, bB_lo = (prof.max(1).values - hi).numpy(), (prof.max(1).values - lo).numpy()
mirror_pair = np.array([cry_of_cls[a] == cry_of_cls[b] for a, b in cand])
nnB = np.array([DC[a].argmin() == b or DC[b].argmin() == a for a, b in cand])
res['B'] = dict(n_pairs=len(cand), n_mirror=int(mirror_pair.sum()),
                d2_p50=q(np.array(cd2)[~mirror_pair], .5),
                hi_p10=q(bB_hi[~mirror_pair], .1), hi_p50=q(bB_hi[~mirror_pair], .5), hi_p90=q(bB_hi[~mirror_pair], .9),
                lo_p50=q(bB_lo[~mirror_pair], .5), lo_p90=q(bB_lo[~mirror_pair], .9),
                nn_hi_p50=q(bB_hi[nnB & ~mirror_pair], .5), nn_hi_p90=q(bB_hi[nnB & ~mirror_pair], .9),
                share_hi_lt1=float((bB_hi[~mirror_pair] < 1).mean()), share_hi_lt3=float((bB_hi[~mirror_pair] < 3).mean()),
                share_hi_gt6=float((bB_hi[~mirror_pair] > 6).mean()),
                mirror_hi_p50=q(bB_hi[mirror_pair], .5) if mirror_pair.any() else None,
                mirror_d2_p50=q(np.array(cd2)[mirror_pair], .5) if mirror_pair.any() else None)
log('B.', json.dumps(res['B']))

# ------------------------------------------------------------------ C. the NEB sample
xE = ce['xE']
low20 = np.argsort(xE)[:20]
neb = set()
for a in low20:
    others = [b for b in np.argsort(DX[a]) if b in set(low20.tolist()) and b != a][:2]
    for b in others:
        neb.add((min(int(a), int(b)), max(int(a), int(b))))
neb = sorted(neb)
neb_i, neb_j, neb_d2 = [], [], []
for a, b in neb:
    ia, ib = np.nonzero(cry == a)[0], np.nonzero(cry == b)[0]
    blk = D2[np.ix_(ia, ib)]
    i, j = np.unravel_index(blk.argmin(), blk.shape)
    neb_i.append(ia[i]); neb_j.append(ib[j]); neb_d2.append(blk[i, j])
log(f'C. NEB sample: {len(neb)} crystal pairs among the 20 lowest; copy-pair d2 p50 {np.median(neb_d2):.1f}, '
    f'max {np.max(neb_d2):.1f}')
res['C'] = dict(n_pairs=len(neb), d2_p50=float(np.median(neb_d2)), d2_max=float(np.max(neb_d2)))
json.dump(res, open(os.path.join(OUT, 's3_straight.json'), 'w'), indent=1)
torch.save(dict(a_cls=a_cls, xp=xp, Dp_min=Dp.min(1), storedA=storedA, D2=D2, DC=DC, DX=DX, candB=cand, ciB=ci, cjB=cj,
                d2B=np.array(cd2), profB=prof, bB_hi=bB_hi, bB_lo=bB_lo, mirrorB=mirror_pair, nnB=nnB,
                neb_pairs=neb, neb_i=np.array(neb_i), neb_j=np.array(neb_j), neb_d2=np.array(neb_d2),
                calls=dict(n_f=P.n_f, n_g=P.n_g, n_h=P.n_h)), os.path.join(OUT, 's3_straight.pt'))
log(f'eLJ rows: forward {P.n_f}, gradient {P.n_g}, Hessian {P.n_h}')
