"""Shared pieces for the MIPCAS landscape-regime read (scratch analysis, 2026-12-03). CPU only, 3 threads.

E_phys(x) = eLJ(x) * tsf on the trainer's current analyze route (MolecularCrystal.instantiate_crystals ->
stamp_lj_coeff -> analyze(['elj'], cutoff 10, supercell_size 10, std_orientation False, lj_envelope as asked)),
Z' = 1 so no division. tsf = the oct05 MIPCAS prior's thermal_scaling_factor. kT = energy_config.temperature of
configs/mk_dev.yaml (kJ/mol). f = E_phys / kT in nats.

Chart (sg 2, Z'=1, 12 rows): 0-2 log aunit lengths, 3-5 cell angles, 6-8 centroid, 9-11 orientation (theta, phi, r).
Energy periods used for minimal-image differences: row 6 period 2, rows 7, 8 period 1, rows 10, 11 period 2;
row 9 (theta) has the equator seam at +1 (fold: theta -> 2 - theta, phi -> phi + 1, r -> -r).
These are the conventions of artifacts/hessian_search_2026-10-16/hess_core.py, rechecked here by s1_reproduce.py.
"""
import math
import os
import sys
import time

import numpy as np
import torch

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
ES = 'C:/Users/mikem/Projects/mxt_gfn/gfn_diffusion/energy_sampling'
MXT = os.path.abspath(os.path.join(ES, '..', '..', 'mxtaltools'))
for _p in (MXT, os.path.abspath(os.path.join(ES, '..')), ES):
    if _p not in sys.path:
        sys.path.insert(0, _p)
OUT = os.path.join(ES, 'SCRATCH', 'nsde_toys', 'mipcas')
ART = os.path.join(ES, 'artifacts', 'hessian_search_2026-10-16', 'out')
PRIOR = 'D:/crystal_datasets/conditional/priors/mipcas_elj_pooled_oct05_prior.pt'
CONFIG = os.path.join(ES, 'configs', 'mk_dev.yaml')
MOLCACHE = os.path.join(OUT, 'mol_row.pt')
DIM = 12
PERIOD = {6: 2.0, 7: 1.0, 8: 1.0, 10: 2.0, 11: 2.0}
WRAP2 = [6, 7, 8, 10, 11]
THETA, PHI, RMAG = 9, 10, 11


def log(*a):
    print(f'[{time.strftime("%H:%M:%S")}]', *a, flush=True)


def wrap_chart(x):
    """back into the chart: theta equator seam fold, then period-2 wraps on rows 6, 7, 8, 10, 11 (differentiable)."""
    eq = (x[:, THETA] > 1).to(x.dtype)
    th = x[:, THETA] * (1 - eq) + (2 - x[:, THETA]) * eq
    ph = x[:, PHI] + eq
    rm = x[:, RMAG] * (1 - 2 * eq)
    cols = [x[:, j] for j in range(DIM)]
    cols[THETA], cols[PHI], cols[RMAG] = th, ph, rm
    for j in WRAP2:
        cols[j] = torch.remainder(cols[j] + 1, 2) - 1
    return torch.stack(cols, 1)


def min_image(dx):
    dx = dx.clone()
    for j, P in PERIOD.items():
        dx[..., j] = dx[..., j] - P * torch.round(dx[..., j] / P)
    return dx


def get_mol_and_tsf():
    """one molecule row of the oct05 MIPCAS prior and its thermal_scaling_factor (cached under OUT)."""
    if os.path.exists(MOLCACHE):
        d = torch.load(MOLCACHE, weights_only=False)
        return d['mol'], d['tsf']
    p = torch.load(PRIOR, map_location='cpu', weights_only=False)
    b = p['equalized_prior']
    m = p['is_anchor'] & (p['image_id'] == 0)
    i0 = int(torch.nonzero(m).flatten()[0])
    mol = b.subsample_new_batch(np.array([i0]))
    tsf = float(p['thermal_scaling_factor'])
    del p, b
    torch.save(dict(mol=mol, tsf=tsf, prior=PRIOR, prior_row=i0), MOLCACHE)
    return mol, tsf


def build_ef(tsf):
    import utils as gfn_utils
    from energies.molecular_crystal import MolecularCrystal
    args = gfn_utils.get_train_args(['--config', CONFIG])
    ec = {
        'device': 'cpu',
        'energy_function': args.energy_function,
        'mlip_path': args.mlip_path,
        'space_groups': args.space_groups,
        'z_primes': args.z_primes,
        'sg_conditioning': args.sg_conditioning,
        'temperature_conditioning': args.temperature_conditioning,
        'zp_conditioning': args.zp_conditioning,
        'vector_conditioning': getattr(args, 'vector_conditioning', False),
        'vector_conditioning_dim': getattr(args, 'vector_conditioning_dim', None),
        'embedding_conditioning': getattr(args, 'embedding_conditioning', False),
        'embedding_conditioning_dim': getattr(args, 'embedding_conditioning_dim', None),
    }
    ec.update(vars(args.energy_config))
    ec['internal_oom_recovery'] = False
    ef = MolecularCrystal(**ec)
    ef.lj_coeff = float(tsf)
    kT = float(args.energy_config.temperature)
    return ef, kT, args


class Phys:
    """f(x) = E_phys(x) / kT, batched over rows of one molecule. envelope None = hard cutoff."""

    def __init__(self, ef, kT, mol, envelope=1.0, chunk=256):
        self.ef, self.kT, self.mol1, self.chunk = ef, kT, mol, chunk
        self.kw = dict(cutoff=10, supercell_size=10, std_orientation=False)
        if envelope:
            self.kw['lj_envelope'] = envelope
        self._molcache = {}
        self.n_f = 0
        self.n_g = 0
        self.n_h = 0
        self.t = 0.0

    def mol(self, n):
        if n not in self._molcache:
            if len(self._molcache) > 8:
                self._molcache.clear()
            self._molcache[n] = self.mol1.subsample_new_batch(np.zeros(n, dtype=np.int64))
        return self._molcache[n]

    def _f(self, x):
        cb = self.ef.instantiate_crystals(x, self.mol(len(x)))
        self.ef.stamp_lj_coeff(cb)
        out = cb.analyze(['elj'], **self.kw)
        return out['elj'].flatten() / self.kT

    def batch(self, x):
        """crystal batch built from x (no analysis), for cell parameters."""
        return self.ef.instantiate_crystals(x.float(), self.mol(len(x)))

    @torch.no_grad()
    def f(self, x):
        t0 = time.time()
        out = []
        for c in range(0, len(x), self.chunk):
            out.append(self._f(x[c:c + self.chunk].float()).double())
        self.n_f += len(x)
        self.t += time.time() - t0
        return torch.cat(out) if out else torch.zeros(0, dtype=torch.float64)

    def fg(self, x, wrap=True):
        """value and gradient; with wrap, x may be an unwrapped (covering-space) point and the gradient is in x."""
        t0 = time.time()
        F, G = [], []
        for c in range(0, len(x), self.chunk):
            xi = x[c:c + self.chunk].double().clone().requires_grad_(True)
            xe = wrap_chart(xi) if wrap else xi
            fi = self._f(xe.float())
            gi, = torch.autograd.grad(fi.sum(), xi)
            F.append(fi.detach().double())
            G.append(gi.detach().double())
        self.n_g += len(x)
        self.t += time.time() - t0
        return torch.cat(F), torch.cat(G)

    def fgh(self, x):
        t0 = time.time()
        F, G, H = [], [], []
        for c in range(0, len(x), self.chunk):
            xi = x[c:c + self.chunk].float().clone().requires_grad_(True)
            fi = self._f(xi)
            gi, = torch.autograd.grad(fi.sum(), xi, create_graph=True)
            Hi = torch.zeros(len(xi), DIM, DIM, dtype=torch.float64)
            for k in range(DIM):
                hk, = torch.autograd.grad(gi[:, k].sum(), xi, retain_graph=k < DIM - 1, allow_unused=True)
                if hk is not None:
                    Hi[:, k] = hk.detach().double()
            F.append(fi.detach().double())
            G.append(gi.detach().double())
            H.append(0.5 * (Hi + Hi.transpose(1, 2)))
        self.n_h += len(x)
        self.t += time.time() - t0
        return torch.cat(F), torch.cat(G), torch.cat(H)


def cell_matrix(cb):
    """[n, 3, 3] fractional->Cartesian matrix rows = lattice vectors (a, b, c) from a built crystal batch."""
    return cb.T_fc.double()


# ---------------------------------------------------------------- description-invariant fingerprints (Z'=1, P-1)
N_SHELL, N_CONT, R_SHELL, R_CONT = 24, 48, 14.0, 6.0


def _fingerprint_one(T, upos, molind):
    """T [3,3] columns = lattice vectors; upos [2*na, 3] unit-cell atoms; molind local molecule index (0/1).
    shell: 24 smallest centroid-centroid distances from molecule 0; contacts: 48 smallest intermolecular atom-atom
    distances from molecule 0's atoms (padded with R_CONT); vol: cell volume per molecule."""
    A = T.T
    V = abs(np.linalg.det(A))
    d = np.array([V / np.linalg.norm(np.cross(A[(i + 1) % 3], A[(i + 2) % 3])) for i in range(3)])
    cen = np.stack([upos[molind == k].mean(0) for k in range(2)])
    R = float(np.linalg.norm(upos[molind == 0] - cen[0], axis=1).max())
    rng = [int(math.ceil((R_SHELL + 2 * R) / d[i])) + 1 for i in range(3)]
    g = np.stack(np.meshgrid(*[np.arange(-r, r + 1) for r in rng], indexing='ij'), -1).reshape(-1, 3)
    tr = g @ A
    allc = (cen[None, :, :] + tr[:, None, :]).reshape(-1, 3)
    dc = np.sort(np.linalg.norm(allc - cen[0], axis=1))[1:N_SHELL + 1]
    keep = []
    for ti in range(len(tr)):
        for k in range(2):
            if k == 0 and np.all(g[ti] == 0):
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


def fingerprints(P, X, chunk=64):
    n = len(X)
    na = int(P.mol1.num_atoms)
    shell, cont, vol = np.zeros((n, N_SHELL)), np.zeros((n, N_CONT)), np.zeros(n)
    for c in range(0, n, chunk):
        xc = X[c:c + chunk]
        cb = P.batch(xc)
        cb.mol2ucell(std_orientation=False)
        up = cb.unit_cell_pos.double().numpy()
        ub = cb.unit_cell_batch.numpy()
        um = cb.unit_cell_mol_ind.numpy()
        T = cb.T_fc.double().numpy()
        for i in range(len(xc)):
            sel = ub == i
            mi = um[sel] - um[sel].min()
            assert sel.sum() == 2 * na
            shell[c + i], cont[c + i], vol[c + i] = _fingerprint_one(T[i], up[sel], mi)
    return shell, cont, vol


def fp_distance(Ea, Sa, Ca, Eb, Sb, Cb, tolE=0.1, tolS=0.05, tolC=0.05):
    """identity distance D = max(|dE|/tolE, max|d shell|/tolS, max|d contacts|/tolC); same crystal iff D < 1.
    Arrays broadcast: a [n, ...] vs b [m, ...] -> [n, m]."""
    dE = np.abs(Ea[:, None] - Eb[None])
    dS = np.abs(Sa[:, None] - Sb[None]).max(-1)
    dC = np.abs(Ca[:, None] - Cb[None]).max(-1)
    return np.maximum(np.maximum(dE / tolE, dS / tolS), dC / tolC)


# ---------------------------------------------------------------- saddle-free LM polish (as phys_coverage_lib.lm)
def lm(P, x, max_it=60, trust=0.05, tol=1e-6):
    x = x.clone().double()
    n = len(x)
    mu = torch.ones(n, dtype=torch.float64)
    done = torch.zeros(n, dtype=torch.bool)
    st = torch.zeros(n, dtype=torch.long)
    for it in range(max_it):
        ia = torch.nonzero(~done).flatten()
        if not len(ia):
            break
        F, G, H = P.fgh(x[ia])
        lam, V = torch.linalg.eigh(H)
        gv = torch.einsum('nij,ni->nj', V, G)
        conv = (lam[:, 0] > 0) & (0.5 * (gv ** 2 / lam.abs().clamp_min(1e-8)).sum(1) < tol)
        done[ia[conv]] = True
        st[ia[conv]] = 1
        k = ~conv
        ia, lam, V, gv, F = ia[k], lam[k], V[k], gv[k], F[k]
        pend = torch.ones(len(ia), dtype=torch.bool)
        for tr in range(8):
            pj = torch.nonzero(pend).flatten()
            if not len(pj):
                break
            r = ia[pj]
            step = -torch.einsum('nij,nj->ni', V[pj], gv[pj] / (lam[pj].abs() + mu[r, None]))
            s = (trust / step.abs().max(1).values.clamp_min(1e-12)).clamp(max=1.0)
            xn = wrap_chart(x[r] + s[:, None] * step)
            fn = P.f(xn)
            acc = torch.isfinite(fn) & (fn < F[pj])
            x[r[acc]] = xn[acc]
            mu[r[acc]] = (mu[r[acc]] / 3).clamp_min(1e-4)
            mu[r[~acc]] *= 4
            pend[pj[acc]] = False
        done[ia[pend]] = True
        st[ia[pend]] = 2
    return x, st
