"""Difficulty axes of the toy-ladder problems next to the real MIPCAS target (read-only on code and data).

Each problem is described by the same harmonic numbers, all in latent units on the [-1, 1] chart:
  D            rows
  basins       count, and how the probability mass spreads over them: n_eff = exp(entropy of basin masses) and
               n_95 = fewest basins holding 95% of the mass
  widths       a basin's principal widths (sigma along its eigen-axes): narrowest, widest, ratio widest / narrowest
  coupling     how much a basin's rows depend on each other: total correlation TC = -0.5 ln det(corr) (nats; 0 for an
               axis-aligned basin, independent of the flow's row order), and the largest per-row ratio of a row's
               marginal width to its width with every other row held (1 = no coupling; what an autoregressive
               conditioner must shift)

Toys: exact, from analysis/toy_ladder/target.py (basin covariance R diag(sig^2) R^T; masses from mode_mass).
MIPCAS: the prior's search anchors (noised_kind 0) with their stored energies give the basin count and the
Boltzmann masses (kT = 2.5 kJ/mol, mk_dev). For the K lowest distinct-energy anchors a finite-difference Hessian H of
the canonical total energy (analysis/spline_limits/energy_setup.py, mk_dev eLJ scoring) gives the basin covariance
kT H^-1. Anchors are search minima of a slightly different energy (hard LJ cutoff vs mk_dev's envelope), so each
Hessian also reports the Newton step to the true minimum in basin widths.

    CUDA_VISIBLE_DEVICES=-1 python crystal_difficulty.py [K]
Writes TOY_ROOT/difficulty/difficulty.json.
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', 'spline_limits')))

ROOT = os.environ.get('TOY_ROOT', 'D:/crystal_datasets/local_runs/toy_ladder')
OUT = f'{ROOT}/difficulty'
SRC = 'D:/crystal_datasets/conditional/priors/noised_oct28/mipcas_elj_oct05a_k10_v2.pt'
LAT = os.path.abspath(os.path.join(HERE, '..', 'spline_floor', 'out', 'mipcas_latents.pt'))
H_STEP = 1e-3   # finite-difference step (latent); the narrowest measured slice width is 0.0068


def gauss_axes(S):
    """Harmonic numbers of one basin from its covariance S [N, N] (latent units)."""
    S = np.asarray(S, dtype=np.float64)
    ev = np.linalg.eigvalsh(S)
    w = np.sqrt(np.clip(ev, 1e-300, None))
    P = np.linalg.inv(S)
    cond = 1.0 / np.sqrt(np.diag(P))
    marg = np.sqrt(np.diag(S))
    corr = S / np.outer(marg, marg)
    tc = -0.5 * np.linalg.slogdet(corr)[1]
    return dict(w_min=float(w.min()), w_max=float(w.max()), ratio=float(w.max() / w.min()), tc=float(tc),
                row_ratio_max=float((marg / cond).max()), cond_min=float(cond.min()),
                logvol=float(0.5 * np.linalg.slogdet(2 * np.pi * np.e * S)[1]))


def mass_summary(m):
    m = np.asarray(m, dtype=np.float64)
    m = m / m.sum()
    nz = m[m > 0]
    srt = np.sort(m)[::-1]
    return dict(basins=int(len(m)), n_eff=float(np.exp(-(nz * np.log(nz)).sum())),
                n_95=int(np.searchsorted(np.cumsum(srt), 0.95) + 1), top=float(srt[0]),
                log_range=float(np.log(srt[0] / srt[-1])) if srt[-1] > 0 else float('inf'))


def agg(rows):
    keys = ['w_min', 'w_max', 'ratio', 'tc', 'row_ratio_max']
    return {f'{k}_med': float(np.median([r[k] for r in rows])) for k in keys} | \
        dict(w_min_min=float(min(r['w_min'] for r in rows)), ratio_max=float(max(r['ratio'] for r in rows)),
             tc_max=float(max(r['tc'] for r in rows)), row_ratio_max_max=float(max(r['row_ratio_max'] for r in rows)))


def toys():
    import inspect
    os.environ.setdefault('ZOO_LEVEL', '5')
    from target import MixtureTarget
    from ladder import _U, _UP2
    probs = {'U-Base': _U, 'U-Many': _UP2['UM'], 'U-Str': _UP2['US'], 'U-Dim8': _UP2['U8'],
             'U-Rot': dict(_U, kinds='cccc', aniso=10.0, rot=1),
             'U-Many64': dict(_U, M=64, weight_spread=1.0, anchor_mode='equal'),
             'U-Dim12': dict(_U, N=12, kinds='bc' * 6), 'U-Narrow': dict(_U, sigma=0.005),
             'U-RotMany': dict(_U, N=8, kinds='c' * 8, M=16, weight_spread=1.0, anchor_mode='equal', aniso=10.0,
                               rot=1),
             'U-Dim16': dict(_U, N=16, kinds='bc' * 8)}
    keys = set(inspect.signature(MixtureTarget.__init__).parameters) - {'self'}
    out = {}
    for name, p in probs.items():
        t = MixtureTarget(**{k: v for k, v in p.items() if k in keys})
        c = torch.zeros(1, t.d_c, dtype=torch.float64)
        mass = t.mode_mass(c)[0].numpy()
        rows = []
        for m in range(t.M):
            D = np.diag(t.sig[m].numpy() ** 2)
            R = t.R[m].numpy() if t.rot else np.eye(t.N)
            rows.append(gauss_axes(R @ D @ R.T))
        # nearest other basin centre, in units of the basins' geometric-mean width (circular rows wrapped)
        mu = t.mu(c)[0].numpy()
        d = mu[:, None, :] - mu[None, :, :]
        circ = t.circ.numpy()
        d[..., circ] = d[..., circ] - 2.0 * np.round(d[..., circ] / 2.0)
        dist = np.sqrt((d ** 2).sum(-1)) + np.eye(t.M) * 1e9
        out[name] = dict(D=t.N, **mass_summary(mass), **agg(rows),
                         sep_min=float(dist.min() / t.sigma) if t.M > 1 else None)
    return out


def crystal(K):
    import energy_setup as E   # imports spline_limits/common.py, which sets float64 as the default
    torch.set_default_dtype(torch.float32)
    d = torch.load(SRC, map_location='cpu', weights_only=False)
    b = d['prior']
    args, ef, T = E.build(d)
    E.arm_clip(ef, b.gfn_energy.double(), T)
    circ = np.asarray(torch.load(LAT, weights_only=False)['circular'], dtype=bool)
    anc = torch.nonzero(b.noised_kind == 0).flatten()
    ca = b.subsample_new_batch(anc)
    La = ca.latent_params(gauge_fix_free_axes=True).float()
    ea = b.gfn_energy[anc].double().numpy()
    N = La.shape[1]
    # distinct basins by stored energy (0.01 kJ/mol): an upper-bound-free proxy, symmetry images included
    order = np.argsort(ea)
    _, first = np.unique(np.round(ea[order], 2), return_index=True)
    distinct = order[first]
    e0 = ea.min()
    rel = (ea[distinct] - e0) / T
    res = dict(T=T, anchors=int(len(ea)), distinct=int(len(distinct)),
               within_kT={k: int((rel <= k).sum()) for k in (1, 2, 5, 10, 20)},
               boltz_equal_volume=mass_summary(np.exp(-rel)), flat=mass_summary(np.ones(len(distinct))))
    # Hessians at the K lowest distinct anchors whose bounded rows sit >= 2 steps from the walls
    h = H_STEP
    picks = []
    for i in distinct:
        x = La[i].numpy()
        if np.all(circ | (np.abs(x) <= 1 - 2 * h)):
            picks.append(int(i))
        if len(picks) == K:
            break
    I = np.eye(N) * h
    pairs = [(a, c) for a in range(N) for c in range(a + 1, N)]

    def wrap(X):
        X = np.array(X, dtype=np.float64)
        X[..., circ] = X[..., circ] - 2.0 * np.round(X[..., circ] / 2.0)
        return X

    def energy(X, row):
        X = wrap(np.atleast_2d(X))
        cr = b.subsample_new_batch(torch.full((len(X),), row, dtype=torch.long))
        return E.score(ef, torch.tensor(X, dtype=torch.float32), cr, T, chunk=300).numpy().astype(np.float64)

    def fd(x0, row):
        """Energy, gradient and Hessian at x0 by central differences (1 + 2N + 4 N(N-1)/2 energies)."""
        pts = [x0]
        for a in range(N):
            pts += [x0 + I[a], x0 - I[a]]
        for a, c in pairs:
            pts += [x0 + I[a] + I[c], x0 + I[a] - I[c], x0 - I[a] + I[c], x0 - I[a] - I[c]]
        f = energy(np.stack(pts), row)
        f0 = f[0]
        g = np.array([(f[1 + 2 * a] - f[2 + 2 * a]) / (2 * h) for a in range(N)])
        H = np.zeros((N, N))
        for a in range(N):
            H[a, a] = (f[1 + 2 * a] - 2 * f0 + f[2 + 2 * a]) / h ** 2
        base = 1 + 2 * N
        for k, (a, c) in enumerate(pairs):
            pp, pm, mp, mm = f[base + 4 * k: base + 4 * k + 4]
            H[a, c] = H[c, a] = (pp - pm - mp + mm) / (4 * h * h)
        return f0, g, H

    rows, logvol, erel = [], [], []
    t0 = time.time()
    for i in picks:
        row = int(anc[i])
        x = La[i].numpy().astype(np.float64)
        x_start = x.copy()
        # relax to the canonical energy's minimum: damped Newton (Levenberg) with a trust radius of 0.01 latent,
        # bounded rows kept inside the wall margin; stop when the Newton step is < 0.05 basin widths on a convex point
        lam, it, conv = 1.0, 0, False
        f0, g, H = fd(x, row)
        e_first = f0
        for it in range(60):
            ev = np.linalg.eigvalsh(H)
            if ev.min() > 0:
                st = np.linalg.solve(H, g)
                if math.sqrt(max(st @ H @ st, 0) / T) < 0.05:
                    conv = True
                    break
            shift = max(0.0, -ev.min()) * 1.01 + lam * max(abs(ev).max(), 1.0) * 1e-3
            st = -np.linalg.solve(H + shift * np.eye(N), g)
            nrm = np.linalg.norm(st)
            if nrm > 0.01:
                st *= 0.01 / nrm
            xn = x + st
            xn[~circ] = np.clip(xn[~circ], -1 + 2 * h, 1 - 2 * h)
            fn = energy(xn, row)[0]
            if fn < f0:
                x = xn
                lam = max(lam / 3, 1e-3)
                f0, g, H = fd(x, row)
            else:
                lam *= 10
        ev = np.linalg.eigvalsh(H)
        d = wrap(x - x_start)
        rec = dict(prior_row=row, E_stored=float(ea[i]), E_anchor=float(e_first), E_min=float(f0),
                   relax_iters=it, converged=conv, moved=float(np.abs(d).max()),
                   neg_eigs=int((ev <= 0).sum()), lam_min=float(ev.min()), x_min=wrap(x).tolist())
        if ev.min() > 0:
            ax = gauss_axes(T * np.linalg.inv(H))
            rec.update(ax)
            rows.append(ax)
            logvol.append(ax['logvol'])
            erel.append(float(f0))
        res.setdefault('hessians', []).append(rec)
        print(f'anchor {row}: E {e_first:.2f} -> {f0:.2f} (stored {ea[i]:.2f}) in {it} its, conv {conv}, moved '
              f'{rec["moved"]:.4f}, neg eigs {rec["neg_eigs"]} '
              f'{"w %.4f-%.4f ratio %.1f TC %.2f rr %.2f" % (rec["w_min"], rec["w_max"], rec["ratio"], rec["tc"], rec["row_ratio_max"]) if "tc" in rec else ""} '
              f'{time.time() - t0:.0f}s', flush=True)
    if rows:
        res['basin_shape'] = agg(rows)
        lw = -(np.asarray(erel) - min(erel)) / T + np.asarray(logvol)
        res['boltz_with_volume_lowK'] = mass_summary(np.exp(lw - lw.max()))
        res['logvol_spread'] = float(np.ptp(logvol))
    res['D'] = int(N)
    res['circular'] = circ.tolist()
    return res


def main():
    K = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    os.makedirs(OUT, exist_ok=True)
    res = dict(toys=toys())
    print(json.dumps(res['toys'], indent=1), flush=True)
    res['mipcas'] = crystal(K)
    with open(f'{OUT}/difficulty.json', 'w') as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: v for k, v in res['mipcas'].items() if k != 'hessians'}, indent=1))


if __name__ == '__main__':
    main()
