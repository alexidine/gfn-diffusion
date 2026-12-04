"""Step 4b: NEB on the TRAINER REWARD between the same 28 crystal pairs (scratch, 2026-12-03).

    CUDA_VISIBLE_DEVICES=-1 python s4b_neb_trainer.py [N_IMG] [MAX_IT] [CALL_BUDGET]

f_T(x) = -log R(x) = MolecularCrystal.energy(x) on the current mk_dev elj route at kT 2.5 (enveloped E_phys + density +
pressure + reduction wall (reduction_coeff x relu(reduction_en) nats) + chart Jacobian + bounding; reward clip not
armed, it acts only ~250 nats above the floor). The E_phys NEB of s4_neb.py joined the closest copies, most of which
sit past a reduced-cell wall, where f_T carries up to ~50 nats of wall. Here each crystal is represented by its
in-domain copies (stored reduction_en <= 1e-3), relaxed on f_T by LM; per pair the closest relaxed pair (squared
thermal distance under the stored E_phys Hessians, minimal image) are the endpoints. Band as neb_core.neb, whitened
by the mean stored E_phys Hessian of the two start copies. Reported per pair: band maximum above the higher and the
lower endpoint, the straight line on f_T between the same endpoints (97 points), E_phys along the band, the wall and
Jacobian along the band, interior minima, clamp contacts.
Writes OUT/s4b_neb_trainer.pt and .json.
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

torch.set_num_threads(3)
from mlib import ART, OUT, Phys, build_ef, get_mol_and_tsf, lm, log, min_image, wrap_chart  # noqa: E402
from neb_core import band_minima, neb  # noqa: E402

N_IMG = int(sys.argv[1]) if len(sys.argv) > 1 else 24
MAX_IT = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
BUDGET = int(sys.argv[3]) if len(sys.argv) > 3 else 900_000


class TrainerF(Phys):
    """f_T = E_total / kT, the trainer's -log R (MolecularCrystal.energy), raw latents = the evaluated x."""

    def _f(self, x):
        lt = torch.full((len(x),), math.log10(self.kT), dtype=torch.float32)
        return self.ef.energy(x, self.mol(len(x)), lt, keep_grads=True).flatten()


ph = torch.load(os.path.join(ART, 'phys_coverage.pt'), weights_only=False)
X, H = ph['x_minima'].double(), ph['H_minima'].double()
fp = torch.load(os.path.join(OUT, 's2_fingerprint.pt'), weights_only=False)
ce = torch.load(os.path.join(OUT, 's2c_census.pt'), weights_only=False)
s3 = torch.load(os.path.join(OUT, 's3_straight.pt'), weights_only=False)
red = fp['legs']['reduction_en'].numpy()
cry = ce['cry_of_cls'][ce['cls']]
pairs = s3['neb_pairs']
npair = len(pairs)
mol, tsf = get_mol_and_tsf()
ef, kT, _ = build_ef(tsf)
PT = TrainerF(ef, kT, mol, envelope=1.0, chunk=256)   # envelope comes from ef.analyze_kwargs inside energy()
PE = Phys(ef, kT, mol, envelope=1.0, chunk=256)

crys = sorted({c for p in pairs for c in p})
cand = np.array([i for i in range(len(X)) if cry[i] in crys and red[i] <= 1e-3])
log(f'{len(crys)} crystals, {len(cand)} in-domain candidate copies')
xr, st = lm(PT, X[cand], max_it=80, tol=1e-6)
Fr, Gr, Hr = PT.fgh(xr)
lam0 = torch.linalg.eigvalsh(Hr)[:, 0]
dmove = min_image(xr - X[cand])
d2move = torch.einsum('ni,nij,nj->n', dmove, H[cand], dmove)
ok = (lam0 > 0) & (d2move < 25)
log(f'relaxed on f_T: LM converged {int((st == 1).sum())}/{len(st)}; positive-definite {int((lam0 > 0).sum())}; '
    f'moved d2 p50 {float(d2move.median()):.2f}, max {float(d2move.max()):.1f}; usable (PD and d2 < 25) {int(ok.sum())}')
with torch.no_grad():
    _, b = ef.analyze_crystal_batch(xr.float(), PT.mol(len(xr)), torch.full((len(xr),), kT), return_batch=True)
red_after = torch.as_tensor(b.reduction_en).double().flatten()
log(f'reduction_en after relaxation: max {float(red_after.max()):.4f}')

ia, ja, d2p = [], [], []
for a, c in pairs:
    A_ = np.nonzero((cry[cand] == a) & ok.numpy())[0]
    B_ = np.nonzero((cry[cand] == c) & ok.numpy())[0]
    best = (np.inf, -1, -1)
    for i in A_:
        for j in B_:
            dx = min_image(xr[j] - xr[i])
            d2 = float(0.5 * (dx @ H[cand[i]] @ dx + dx @ H[cand[j]] @ dx))
            if d2 < best[0]:
                best = (d2, i, j)
    assert best[1] >= 0, (a, c)
    d2p.append(best[0]); ia.append(best[1]); ja.append(best[2])
ia, ja = torch.tensor(ia), torch.tensor(ja)
xA = xr[ia]
xB = xA + min_image(xr[ja] - xr[ia])
Href = 0.5 * (H[cand[ia]] + H[cand[ja]])
log(f'endpoint pairs: d2 p50 {np.median(d2p):.1f}, max {np.max(d2p):.1f}')
t0 = time.time()
out = neb(PT, xA, xB, Href, n_img=N_IMG, max_it=MAX_IT, budget=BUDGET)
V, Xband = out['V'], out['Xband']
Vmax = V.max(1).values
b_hi = Vmax - torch.maximum(V[:, 0], V[:, -1])
b_lo = Vmax - torch.minimum(V[:, 0], V[:, -1])
loc_min = torch.tensor([len(m) for m in band_minima(V.numpy(), 0.05)])   # prominence >= 0.05 nats
Xw = wrap_chart(Xband.reshape(-1, 12))
clamp = ((Xw[:, :6].abs() > 1).any(-1) | (Xw[:, 9] < -0.99)).reshape(npair, -1).sum(1)
VE = PE.f(Xw).reshape(npair, -1)                     # E_phys / kT along the trainer band
with torch.no_grad():
    lg = []
    for c in range(0, len(Xw), 256):
        _, bb = ef.analyze_crystal_batch(Xw[c:c + 256].float(), PT.mol(len(Xw[c:c + 256])),
                                         torch.full((len(Xw[c:c + 256]),), kT), return_batch=True)
        lg.append(torch.stack([torch.as_tensor(bb.reduction_en).double().flatten().clamp_min(0) * ef.reduction_coeff,
                               torch.as_tensor(bb.jacobian_energy).double().flatten() / kT,
                               torch.as_tensor(bb.density_energy).double().flatten() * ef.density_coeff / kT], 1))
LG = torch.cat(lg).reshape(npair, -1, 3)
tsl = torch.linspace(0, 1, 97, dtype=torch.float64)
SL = wrap_chart((xA[:, None] + tsl[None, :, None] * (xB - xA)[:, None]).reshape(-1, 12))
VS = PT.f(SL).reshape(npair, -1)
s_hi = VS.max(1).values - torch.maximum(VS[:, 0], VS[:, -1])
s_lo = VS.max(1).values - torch.minimum(VS[:, 0], VS[:, -1])
VSE = PE.f(SL).reshape(npair, -1)
e_hi = VE.max(1).values - torch.maximum(VE[:, 0], VE[:, -1])
q = lambda v, p_: float(torch.as_tensor(v, dtype=torch.float64).quantile(p_))
xE = ce['xE']
res = dict(n_pairs=npair, n_img=N_IMG, iterations=out['iterations'], converged=int((out['conv_it'] >= 0).sum()),
           force_final_p50=q(out['fmax_final'], .5), force_final_max=float(out['fmax_final'].max()),
           gradient_rows_neb=out['gradient_rows'], rows_total=dict(f=PT.n_f + PE.n_f, g=PT.n_g, h=PT.n_h),
           endpoints=dict(candidates=len(cand), lm_converged=int((st == 1).sum()), usable=int(ok.sum()),
                          moved_d2_p50=float(d2move.median()), reduction_en_after_max=float(red_after.max()),
                          pair_d2_p50=float(np.median(d2p)), pair_d2_max=float(np.max(d2p))),
           band_hi=dict(p10=q(b_hi, .1), p50=q(b_hi, .5), p90=q(b_hi, .9), max=float(b_hi.max())),
           band_lo=dict(p10=q(b_lo, .1), p50=q(b_lo, .5), p90=q(b_lo, .9), max=float(b_lo.max())),
           line_hi=dict(p10=q(s_hi, .1), p50=q(s_hi, .5), p90=q(s_hi, .9), max=float(s_hi.max())),
           line_lo=dict(p50=q(s_lo, .5), p90=q(s_lo, .9)),
           overestimate_hi_diff=dict(p10=q(s_hi - b_hi, .1), p50=q(s_hi - b_hi, .5), p90=q(s_hi - b_hi, .9)),
           ephys_along_band_hi=dict(p50=q(e_hi, .5), p90=q(e_hi, .9)),
           wall_max_along_band=dict(p50=q(LG[..., 0].max(1).values, .5), p90=q(LG[..., 0].max(1).values, .9),
                                    max=float(LG[..., 0].max())),
           pairs_with_interior_minima=int((loc_min > 0).sum()), pairs_touching_clamp=int((clamp > 0).sum()),
           wall_s=time.time() - t0,
           per_pair=[dict(crystals=[int(a), int(c)], d2=float(d2p[k]), band_hi=float(b_hi[k]), band_lo=float(b_lo[k]),
                          line_hi=float(s_hi[k]), line_lo=float(s_lo[k]), ephys_band_hi=float(e_hi[k]),
                          wall_max=float(LG[k, :, 0].max()), interior_minima=int(loc_min[k]),
                          converged_it=int(out['conv_it'][k]), force=float(out['fmax_final'][k]),
                          fT_endpoints=[float(V[k, 0]), float(V[k, -1])])
                     for k, (a, c) in enumerate(pairs)])
json.dump(res, open(os.path.join(OUT, 's4b_neb_trainer.json'), 'w'), indent=1)
torch.save(dict(out=out, VE=VE, VS=VS, VSE=VSE, LG=LG, b_hi=b_hi, b_lo=b_lo, s_hi=s_hi, s_lo=s_lo, cand=cand, xr=xr,
                st=st, ia=ia, ja=ja, pairs=pairs), os.path.join(OUT, 's4b_neb_trainer.pt'))
log('done', json.dumps({k: v for k, v in res.items() if k != 'per_pair'}))
