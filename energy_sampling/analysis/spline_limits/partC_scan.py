"""Part C, step 1: 1-D energy scans of MIPCAS anchors along each latent row (CPU).

Anchors: 8 of the prior's 4,012 search anchors (noised_kind 0), by farthest-point sampling on the standardised
latents (circular rows as sin/cos), starting from the lowest-energy anchor. For each anchor and row j, every other
row is held at the anchor's value and row j is swept over its whole interval: 4,000 midpoints (step 5e-4), then
every stretch whose coarse energy is within 20 kT of the slice minimum (dilated by 2 coarse steps) is re-swept at step
1e-4. Energies are the canonical config's total energy (energy_setup.py). Writes out/partC_scans.pt.

    CUDA_VISIBLE_DEVICES=-1 python partC_scan.py
"""
import os
import time

import numpy as np
import torch

from common import HERE
torch.set_default_dtype(torch.float32)
import energy_setup as E  # noqa: E402

SRC = 'D:/crystal_datasets/conditional/priors/noised_oct28/mipcas_elj_oct05a_k10_v2.pt'
OUT = os.path.join(HERE, 'out', 'partC_scans.pt')
N_ANCHORS = 8
COARSE = 4000
FINE_DX = 1e-4
WINDOW_KT = 20.0


def features(L, circ):
    cols = []
    for j in range(L.shape[1]):
        if circ[j]:
            cols += [torch.sin(np.pi * L[:, j]), torch.cos(np.pi * L[:, j])]
        else:
            cols.append(L[:, j])
    F = torch.stack(cols, 1)
    return (F - F.mean(0)) / F.std(0).clamp_min(1e-6)


def fps(F, start, n):
    pick = [start]
    d = ((F - F[start]) ** 2).sum(1)
    for _ in range(n - 1):
        i = int(torch.argmax(d))
        pick.append(i)
        d = torch.minimum(d, ((F - F[i]) ** 2).sum(1))
    return pick


def main():
    torch.set_num_threads(6)
    d = torch.load(SRC, map_location='cpu', weights_only=False)
    b = d['prior']
    args, ef, T = E.build(d)
    E.arm_clip(ef, b.gfn_energy.double(), T)
    lat_file = torch.load(os.path.join(HERE, '..', 'spline_floor', 'out', 'mipcas_latents.pt'), weights_only=False)
    circ = lat_file['circular']
    anc = torch.nonzero(b.noised_kind == 0).flatten()
    ca = b.subsample_new_batch(anc)
    La = ca.latent_params(gauge_fix_free_axes=True).float()
    ea = b.gfn_energy[anc].double()
    pick = fps(features(La, circ), int(torch.argmin(ea)), N_ANCHORS)
    res = dict(T=T, lj_coeff=float(ef.lj_coeff), energy_clip=ef.energy_clip, circular=circ, anchors=[],
               source=SRC, note='E = total energy (kJ/mol), configs/mk_dev.yaml scoring; density = exp(-E / T)')
    for a in pick:
        row_idx = int(anc[a])
        x0 = La[a].clone()
        e0 = float(E.score(ef, x0.view(1, -1), b.subsample_new_batch(torch.tensor([row_idx])), T)[0])
        rec = dict(prior_row=row_idx, latent=x0.numpy(), stored_energy=float(ea[a]), energy=e0, scans={})
        for j in range(12):
            t0 = time.time()
            xc = -1 + (2.0 / COARSE) * (np.arange(COARSE) + 0.5)
            X = x0.view(1, -1).repeat(COARSE, 1)
            X[:, j] = torch.tensor(xc, dtype=torch.float32)
            crystals = b.subsample_new_batch(torch.full((COARSE,), row_idx, dtype=torch.long))
            Ec = E.score(ef, X, crystals, T, chunk=500).numpy()
            low = (Ec - Ec.min()) / T < WINDOW_KT
            low = np.convolve(low.astype(float), np.ones(5), 'same') > 0
            # contiguous stretches -> fine grids
            xs, es = [xc], [Ec]
            edges = np.flatnonzero(np.diff(np.concatenate([[0], low.astype(int), [0]])))
            n_fine = 0
            for lo, hi in zip(edges[::2], edges[1::2]):
                a_ = max(-1.0, xc[lo] - 1.0 / COARSE)
                b_ = min(1.0, xc[hi - 1] + 1.0 / COARSE)
                n = int(np.ceil((b_ - a_) / FINE_DX))
                xf = a_ + (b_ - a_) * (np.arange(n) + 0.5) / n
                Xf = x0.view(1, -1).repeat(n, 1)
                Xf[:, j] = torch.tensor(xf, dtype=torch.float32)
                cr = b.subsample_new_batch(torch.full((n,), row_idx, dtype=torch.long))
                xs.append(xf)
                es.append(E.score(ef, Xf, cr, T, chunk=500).numpy())
                n_fine += n
            x_all = np.concatenate(xs)
            e_all = np.concatenate(es)
            o = np.argsort(x_all)
            rec['scans'][j] = dict(x=x_all[o], E=e_all[o], n_coarse=COARSE, n_fine=n_fine)
            print(f'anchor {row_idx} row {j}: {COARSE}+{n_fine} pts, Emin {e_all.min():.2f} (anchor {e0:.2f}), '
                  f'{time.time() - t0:.1f}s', flush=True)
        res['anchors'].append(rec)
        torch.save(res, OUT)


if __name__ == '__main__':
    main()
