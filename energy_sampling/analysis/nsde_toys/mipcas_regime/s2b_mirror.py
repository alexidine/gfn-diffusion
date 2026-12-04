"""Step 2b: which fingerprint components are mirror near-copies of each other?  (scratch, 2026-12-03)

    CUDA_VISIBLE_DEVICES=-1 python s2b_mirror.py

MIPCAS is near-planar. In P-1 (Z'=1) the inversion partner of the asymmetric-unit molecule M is its mirror image;
for a planar M that equals Q M, Q = rotation by pi about M's plane normal. So every crystal C has a second chart
description with the partner as the asymmetric unit: centroid (1/2 - c_x, -c_y, -c_z) mod 1 (origin moved to the
inversion centre at (1/2, 0, 0), inside the P-1 asymmetric-unit box x in [0, 1/2]) and rotation R Q. For an exactly
planar M this is the same crystal; for MIPCAS it is the crystal of the mirror-image molecule up to the out-of-plane
displacement, a distinct chart minimum near the original. The owner rule (mirror images are the same crystal) says
to merge the two.

Test: from each fingerprint component's representative, build that partner description, check its unrelaxed
energy against the original (exact for a planar molecule), relax it (LM on enveloped E_phys / kT), and match the
relaxed point's fingerprint to the components (D < 1, s2 identity distance).
Writes OUT/s2b_mirror.pt.
"""
import os

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

torch.set_num_threads(3)
from mlib import ART, OUT, Phys, build_ef, fingerprints, fp_distance, get_mol_and_tsf, lm, log  # noqa: E402

ph = torch.load(os.path.join(ART, 'phys_coverage.pt'), weights_only=False)
X = ph['x_minima'].double()
fp = torch.load(os.path.join(OUT, 's2_fingerprint.pt'), weights_only=False)
E, S, C, kT = fp['E'].numpy(), fp['shell'].numpy(), fp['cont'].numpy(), fp['kT']
D = fp_distance(E, S, C, E, S, C)
ncomp, lab = connected_components(csr_matrix(D < 1), directed=False)
rep = np.array([np.nonzero(lab == k)[0][np.argmin(E[lab == k])] for k in range(ncomp)])
log(f'{ncomp} components at D < 1')

mol, tsf = get_mol_and_tsf()
ef, kT, _ = build_ef(tsf)
P = Phys(ef, kT, mol, envelope=1.0, chunk=128)

# molecule frame: recentred on the heavy-atom centroid (pose_aunit with std_orientation False)
pos = mol.pos.double()
heavy = mol.z != 1 if hasattr(mol, 'z') else mol.x[:, 0] != 1
M = pos - pos[heavy].mean(0)
U, s, Vt = torch.linalg.svd(M - M.mean(0))
nrm = Vt[2]
oop = (M @ nrm)
log(f'molecule plane: out-of-plane displacement rms {float(oop.pow(2).mean().sqrt()):.4f} A, max {float(oop.abs().max()):.4f} A')
Q = 2 * torch.outer(nrm, nrm) - torch.eye(3, dtype=torch.float64)  # rotation by pi about nrm
log(f'|Q M + M| (planar residual of the C2 surrogate for inversion) max {float((M @ Q.T + M).norm(dim=1).max()):.4f} A')


def rotmat(rv):
    from scipy.spatial.transform import Rotation
    return torch.tensor(Rotation.from_rotvec(rv.numpy()).as_matrix())


def rotvec(R):
    """rotation vector in the chart's convention: axis in the upper hemisphere (u_z >= 0), angle in [0, 2 pi)."""
    from scipy.spatial.transform import Rotation
    v = torch.tensor(Rotation.from_matrix(R.numpy()).as_rotvec())
    ang = v.norm(dim=1, keepdim=True)
    u = v / ang.clamp_min(1e-12)
    flip = u[:, 2] < 0
    u[flip] = -u[flip]
    ang[flip] = 2 * torch.pi - ang[flip]
    return u * ang


Xr = X[rep]
cb = P.batch(Xr)
cf = cb.aunit_centroid[:, :3].double()
rv = cb.aunit_orientation[:, :3].double()
R = rotmat(rv)
R2 = R @ Q
rv2 = rotvec(R2)
cf2 = torch.stack([0.5 - cf[:, 0], torch.remainder(-cf[:, 1], 1.0), torch.remainder(-cf[:, 2], 1.0)], 1)
cb.aunit_centroid = cf2.float()
cb.aunit_orientation = rv2.float()
X2 = cb.latent_params(gauge_fix_free_axes=True).double()
# round-trip check: the built partner description's own centroid / orientation
cb2 = P.batch(X2)
rt_c = (cb2.aunit_centroid[:, :3].double() - cf2).abs().max()
R_back = rotmat(cb2.aunit_orientation[:, :3].double())
rt_R = (R_back - R2).abs().max()
log(f'partner description round trip: centroid max |d| {float(rt_c):.2e}, rotation max |d| {float(rt_R):.2e}')
f0 = P.f(Xr)
f2 = P.f(X2)
log(f'unrelaxed partner E - original E (kJ/mol): p50 {float(((f2 - f0) * kT).median()):+.4f}, '
    f'max |d| {float(((f2 - f0) * kT).abs().max()):.4f}')
x2s, st = lm(P, X2, max_it=60, tol=1e-6)
f2s = P.f(x2s)
log(f'relaxed partners: converged {int((st == 1).sum())}/{len(st)}; E change on relax p50 '
    f'{float(((f2s - f2) * kT).median()):+.4f} kJ/mol')
S2, C2, V2 = fingerprints(P, x2s)
E2 = (f2s * kT).numpy()
D2 = fp_distance(E2, S2, C2, E, S, C)  # [ncomp, 632]
best = D2.argmin(1)
bestD = D2.min(1)
match = lab[best]
selfm = match == np.arange(ncomp)
ok = bestD < 1
log(f'relaxed partner matches a component (D < 1): {int(ok.sum())}/{ncomp}; of those, its own component '
    f'{int((ok & selfm).sum())}, another component {int((ok & ~selfm).sum())}')
pairs = sorted({(min(a, b), max(a, b)) for a, b in zip(range(ncomp), match) if ok[a] and a != b})
mut = sum(1 for a, b in pairs if ok[b] and match[b] == a and ok[a] and match[a] == b)
log(f'component pairs linked by the partner map: {len(pairs)}; mutual {mut}')
torch.save(dict(lab=lab, rep=rep, X2=X2, x2s=x2s, st=st, f0=f0, f2=f2, f2s=f2s, S2=S2, C2=C2, E2=E2, D2=D2,
                match=match, bestD=bestD, pairs=pairs, oop_rms=float(oop.pow(2).mean().sqrt()),
                oop_max=float(oop.abs().max())), os.path.join(OUT, 's2b_mirror.pt'))
for a in np.argsort(E[rep])[:30]:
    print(f'comp {a:2d} E+{(E[rep[a]] - E[rep].min()) / kT:5.2f} kT  partner relaxed dE vs own '
          f'{(E2[a] - E[rep[a]]):+.4f} kJ/mol  -> comp {match[a]:2d} D {bestD[a]:6.2f}')
