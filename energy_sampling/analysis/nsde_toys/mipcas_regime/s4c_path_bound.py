"""Step 4c: rigorous upper bounds from the final NEB bands (scratch, 2026-12-03).

    CUDA_VISIBLE_DEVICES=-1 python s4c_path_bound.py

A band's image maximum is not itself a bound: an unconverged band can sit off the saddle, and a peak can fall between
images. The piecewise-linear path through the final images is a continuous route between the endpoints, so the
maximum of the energy along it, sampled at 8 points per segment, bounds the minimax barrier from above (up to that
sampling). Done for the E_phys bands (s4_neb.pt, energy E_phys / kT) and the trainer-reward bands (s4b_neb_trainer.pt,
f_T). Also the band barriers recomputed with both endpoints evaluated inside the chart (s4b_neb_trainer.py ran with
endpoint B evaluated unwrapped, which misstated the reference for 12 of its 28 pairs; s4_neb.py was fixed and rerun).
Writes OUT/s4c_path_bound.json and .pt.
"""
import json
import math
import os

import numpy as np
import torch

torch.set_num_threads(3)
from mlib import OUT, Phys, build_ef, get_mol_and_tsf, log, wrap_chart  # noqa: E402

SUB = 8


class TrainerF(Phys):
    def _f(self, x):
        lt = torch.full((len(x),), math.log10(self.kT), dtype=torch.float32)
        return self.ef.energy(x, self.mol(len(x)), lt, keep_grads=True).flatten()


mol, tsf = get_mol_and_tsf()
ef, kT, _ = build_ef(tsf)
PE, PT = Phys(ef, kT, mol, envelope=1.0, chunk=256), TrainerF(ef, kT, mol, envelope=1.0, chunk=256)


def path_bound(Xb, P):
    npair, m, _ = Xb.shape
    s = torch.linspace(0, 1, SUB + 1, dtype=torch.float64)[:-1]
    pts = (Xb[:, :-1, None] + s[None, None, :, None] * (Xb[:, 1:] - Xb[:, :-1])[:, :, None]).reshape(npair, -1, 12)
    pts = torch.cat([pts, Xb[:, -1:]], 1)
    V = P.f(wrap_chart(pts.reshape(-1, 12))).reshape(npair, -1)
    hi = V.max(1).values - torch.maximum(V[:, 0], V[:, -1])
    lo = V.max(1).values - torch.minimum(V[:, 0], V[:, -1])
    return V, hi, lo


s4 = torch.load(os.path.join(OUT, 's4_neb.pt'), weights_only=False)
s4b = torch.load(os.path.join(OUT, 's4b_neb_trainer.pt'), weights_only=False)
res, keep = {}, {}
for name, Xb, P, b_hi in [('ephys', s4['Xband'], PE, s4['b_hi']), ('trainer', s4b['out']['Xband'], PT, s4b['b_hi'])]:
    V, hi, lo = path_bound(Xb, P)
    Vb = V[:, ::SUB]       # the band images with both endpoints evaluated in the chart (every SUB-th path point)
    bhi = Vb.max(1).values - torch.maximum(Vb[:, 0], Vb[:, -1])
    blo = Vb.max(1).values - torch.minimum(Vb[:, 0], Vb[:, -1])
    q = lambda v, p_: float(v.quantile(p_))
    res[name] = dict(path_hi=dict(p10=q(hi, .1), p50=q(hi, .5), p90=q(hi, .9), max=float(hi.max())),
                     path_lo=dict(p10=q(lo, .1), p50=q(lo, .5), p90=q(lo, .9), max=float(lo.max())),
                     path_minus_band_hi=dict(p50=q(hi - b_hi, .5), max=float((hi - b_hi).max())),
                     band_hi=dict(p10=q(bhi, .1), p50=q(bhi, .5), p90=q(bhi, .9), max=float(bhi.max())),
                     band_lo=dict(p10=q(blo, .1), p50=q(blo, .5), p90=q(blo, .9), max=float(blo.max())),
                     per_pair_hi=hi.tolist(), per_pair_lo=lo.tolist(), per_pair_band_hi=bhi.tolist(),
                     per_pair_band_lo=blo.tolist())
    keep[name] = dict(V=V, hi=hi, lo=lo)
    log(name, json.dumps({k: v for k, v in res[name].items() if not k.startswith('per_pair')}))
res['rows'] = dict(ephys=PE.n_f, trainer=PT.n_f)
json.dump(res, open(os.path.join(OUT, 's4c_path_bound.json'), 'w'), indent=1)
torch.save(keep, os.path.join(OUT, 's4c_path_bound.pt'))
