"""Step 2a: description-invariant fingerprints of the 632 stored MIPCAS physical minima (scratch, 2026-12-03).

    CUDA_VISIBLE_DEVICES=-1 python s2_fingerprint.py

Per minimum, from the crystal the current code builds (instantiate_crystals -> mol2ucell(std_orientation=False),
the analyze route's geometry):
  shell    the 24 smallest distances from molecule 0's centroid to the other molecules' centroids (A);
  contacts the 48 smallest intermolecular atom-atom distances from molecule 0's atoms (A; padded with 6.0);
  E        enveloped E_phys (kJ/mol, from s1_reproduce.pt);
  V        cell volume per molecule (A^3).
Each is invariant under the cell basis, the origin (inversion-centre) choice, the asymmetric-unit choice between a
molecule and its inversion partner, and a mirror image of the whole crystal. Also stored: the trainer's legs at the
minimum (reduction_en, packing coefficient, chart Jacobian energy) from MolecularCrystal.analyze_crystal_batch.
Writes OUT/s2_fingerprint.pt.
"""
import math
import os

import numpy as np
import torch

torch.set_num_threads(3)
from mlib import ART, OUT, Phys, build_ef, get_mol_and_tsf, log  # noqa: E402

N_SHELL, N_CONT, R_SHELL, R_CONT = 24, 48, 14.0, 6.0

ph = torch.load(os.path.join(ART, 'phys_coverage.pt'), weights_only=False)
X = ph['x_minima'].double()
s1 = torch.load(os.path.join(OUT, 's1_reproduce.pt'), weights_only=False)
n = len(X)
mol, tsf = get_mol_and_tsf()
ef, kT, args = build_ef(tsf)
P = Phys(ef, kT, mol)
na = int(mol.num_atoms)


def fingerprint_one(T, upos, molind):
    """T [3,3] columns = lattice vectors; upos [2*na, 3] unit-cell atoms; molind [2*na] local molecule index."""
    A = T.T  # rows = lattice vectors
    V = abs(np.linalg.det(A))
    d = np.array([V / np.linalg.norm(np.cross(A[(i + 1) % 3], A[(i + 2) % 3])) for i in range(3)])
    cen = np.stack([upos[molind == k].mean(0) for k in range(2)])
    R = float(np.linalg.norm(upos[molind == 0] - cen[0], axis=1).max())
    rng = [int(math.ceil((R_SHELL + 2 * R) / d[i])) + 1 for i in range(3)]
    g = np.stack(np.meshgrid(*[np.arange(-r, r + 1) for r in rng], indexing='ij'), -1).reshape(-1, 3)
    tr = g @ A  # [m, 3]
    # centroids of every molecule image
    allc = (cen[None, :, :] + tr[:, None, :]).reshape(-1, 3)
    dc = np.linalg.norm(allc - cen[0], axis=1)
    dc = np.sort(dc)[1:N_SHELL + 1]  # drop self
    # atoms of molecule images whose centroid lies within R_CONT + 2R
    keep = []
    for ti in range(len(tr)):
        for k in range(2):
            if ti == len(tr) // 2 and k == 0 and np.all(g[ti] == 0):
                continue
            if np.all(g[ti] == 0) and k == 0:
                continue
            if np.linalg.norm(cen[k] + tr[ti] - cen[0]) < R_CONT + 2 * R:
                keep.append(upos[molind == k] + tr[ti])
    oth = np.concatenate(keep, 0)
    m0 = upos[molind == 0]
    dd = np.linalg.norm(m0[:, None, :] - oth[None, :, :], axis=-1).ravel()
    dd = np.sort(dd[dd < R_CONT])
    cont = np.full(N_CONT, R_CONT)
    cont[:min(N_CONT, len(dd))] = dd[:N_CONT]
    return dc, cont, V / 2.0


shell = np.zeros((n, N_SHELL))
cont = np.zeros((n, N_CONT))
vol = np.zeros(n)
cellp = np.zeros((n, 6))
for c in range(0, n, 64):
    xc = X[c:c + 64]
    cb = P.batch(xc)
    cb.mol2ucell(std_orientation=False)
    up = cb.unit_cell_pos.double().numpy()
    ub = cb.unit_cell_batch.numpy()
    um = cb.unit_cell_mol_ind.numpy()
    T = cb.T_fc.double().numpy()
    cellp[c:c + len(xc)] = torch.cat([cb.cell_lengths, cb.cell_angles], 1).double().numpy()
    for i in range(len(xc)):
        sel = ub == i
        mi = um[sel]
        mi = mi - mi.min()
        assert sel.sum() == 2 * na and set(mi.tolist()) == {0, 1}, (sel.sum(), set(mi.tolist()))
        shell[c + i], cont[c + i], vol[c + i] = fingerprint_one(T[i], up[sel], mi)
    log(f'fingerprints {min(n, c + 64)}/{n}')

# trainer legs at the minima (reduction wall, packing, chart Jacobian), current trainer route
temps = torch.full((n,), kT, dtype=torch.float32)
red, pk, jac, jr, jt, jf, dens = [], [], [], [], [], [], []
with torch.no_grad():
    for c in range(0, n, 128):
        xc = X[c:c + 128].float()
        _, b = ef.analyze_crystal_batch(xc, P.mol(len(xc)), temps[c:c + len(xc)], return_batch=True)
        red.append(torch.as_tensor(b.reduction_en).double().flatten())
        pk.append(torch.as_tensor(b.packing_coeff).double().flatten())
        jac.append(torch.as_tensor(b.jacobian_energy).double().flatten())
        jr.append(torch.as_tensor(b.rot_r_jacobian_energy).double().flatten())
        jt.append(torch.as_tensor(b.rot_theta_jacobian_energy).double().flatten())
        jf.append(torch.as_tensor(b.frac_jacobian_energy).double().flatten())
        dens.append(torch.as_tensor(b.density_energy).double().flatten())
legs = dict(reduction_en=torch.cat(red), packing_coeff=torch.cat(pk), jacobian_energy=torch.cat(jac),
            rot_r=torch.cat(jr), rot_theta=torch.cat(jt), frac=torch.cat(jf), density_energy=torch.cat(dens))
log(f'legs: reduction_en > 0 share {float((legs["reduction_en"] > 0).double().mean()):.2f}, packing p50 '
    f'{float(legs["packing_coeff"].median()):.3f}, density_energy max {float(legs["density_energy"].max()):.3e}')
torch.save(dict(shell=torch.tensor(shell), cont=torch.tensor(cont), vol=torch.tensor(vol), cellp=torch.tensor(cellp),
                E=s1['E_env'], legs=legs, kT=kT, tsf=tsf), os.path.join(OUT, 's2_fingerprint.pt'))
log('saved')
