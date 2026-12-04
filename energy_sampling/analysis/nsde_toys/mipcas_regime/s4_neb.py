"""Step 4: climbing-image nudged elastic band between neighbouring low-energy MIPCAS crystals (scratch, 2026-12-03).

    CUDA_VISIBLE_DEVICES=-1 python s4_neb.py [N_IMG] [MAX_IT] [CALL_BUDGET]

Energy: f = E_phys / kT on the enveloped eLJ (the current trainer's physical leg), in the trainer chart. Pairs and
endpoints: s3_straight.pt section C (the 20 lowest crystals, each with its 2 nearest others among them; the closest
copy pair). Per pair the band lives in whitened covering-space coordinates y = L^T x, L L^T = (H_A + H_B) / 2 (so
|dy|^2 is the thermal d2), x unwrapped and wrapped into the chart only to evaluate f (theta seam fold and periods;
the gradient is taken through the wrap). Endpoint B is placed at x_A + min_image(x_B - x_A).
Band: N_IMG interior images, improved tangent (Henkelman and Jonsson 2000), spring k = 1 nat per unit^2, FIRE
(per pair, step capped at 0.2 thermal units per image per iteration), climbing image from iteration 150.
Stop per pair when the largest image force is below 0.05 nats per thermal unit, at MAX_IT, or when the call budget
is spent. Reported per pair: the band maximum above the higher and the lower endpoint, the straight line between the
same endpoints (97 points) on the same f, interior local minima along the band, chart-clamp contacts, and the
trainer-reward profile (MolecularCrystal.analyze_crystal_batch total / kT: + reduction wall, chart Jacobian, density,
bounding) along the converged band.
Writes OUT/s4_neb.pt and OUT/s4_neb.json; progress to stdout.
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

torch.set_num_threads(3)
from mlib import ART, OUT, Phys, build_ef, get_mol_and_tsf, log, min_image, wrap_chart  # noqa: E402
from neb_core import band_minima  # noqa: E402

N_IMG = int(sys.argv[1]) if len(sys.argv) > 1 else 24
MAX_IT = int(sys.argv[2]) if len(sys.argv) > 2 else 1200
BUDGET = int(sys.argv[3]) if len(sys.argv) > 3 else 1_200_000
K_SPRING, CI_START, TOL, STEP_CAP = 1.0, 150, 0.05, 0.2
DT0, DT_MAX, N_MIN, F_INC, F_DEC, A0, F_A = 0.05, 0.3, 5, 1.1, 0.5, 0.1, 0.99

ph = torch.load(os.path.join(ART, 'phys_coverage.pt'), weights_only=False)
X, H = ph['x_minima'].double(), ph['H_minima'].double()
s3 = torch.load(os.path.join(OUT, 's3_straight.pt'), weights_only=False)
ce = torch.load(os.path.join(OUT, 's2c_census.pt'), weights_only=False)
pairs, ii, jj = s3['neb_pairs'], torch.tensor(s3['neb_i']), torch.tensor(s3['neb_j'])
npair = len(pairs)
mol, tsf = get_mol_and_tsf()
ef, kT, _ = build_ef(tsf)
P = Phys(ef, kT, mol, envelope=1.0, chunk=256)

xA = X[ii]
xB = xA + min_image(X[jj] - X[ii])
Href = 0.5 * (H[ii] + H[jj])
L = torch.linalg.cholesky(Href)                 # Href = L L^T
LT = L.transpose(1, 2)
LTinv = torch.linalg.inv(LT)                    # x = LTinv y
Linv = torch.linalg.inv(L)                      # g_y = Linv g_x
yA = torch.einsum('pij,pj->pi', LT, xA)
yB = torch.einsum('pij,pj->pi', LT, xB)
ts = torch.linspace(0, 1, N_IMG + 2, dtype=torch.float64)
Y = yA[:, None] + ts[None, :, None] * (yB - yA)[:, None]       # [p, N+2, 12]
fA = P.f(wrap_chart(xA)); fB = P.f(wrap_chart(xB))   # endpoints evaluated in the chart (xB may lie outside the box)
log(f'{npair} pairs, {N_IMG} interior images; |yB - yA| p50 {float((yB - yA).norm(dim=1).median()):.2f}, '
    f'max {float((yB - yA).norm(dim=1).max()):.2f} thermal units; budget {BUDGET} gradient rows')


def to_x(Yi, p_idx):
    return torch.einsum('nij,nj->ni', LTinv[p_idx], Yi)


def energy_grad(Y, act):
    """f and dF/dy for the interior images of the active pairs."""
    pa = torch.nonzero(act).flatten()
    Yi = Y[pa, 1:-1].reshape(-1, 12)
    p_idx = pa.repeat_interleave(N_IMG)
    F, Gx = P.fg(to_x(Yi, p_idx), wrap=True)
    Gy = torch.einsum('nij,nj->ni', Linv[p_idx], Gx)
    return pa, F.reshape(len(pa), N_IMG), Gy.reshape(len(pa), N_IMG, 12)


def tangents(Yp, V):
    """improved tangent for interior images. Yp [p, N+2, 12], V [p, N+2]."""
    tp = Yp[:, 2:] - Yp[:, 1:-1]
    tm = Yp[:, 1:-1] - Yp[:, :-2]
    Vp, V0, Vm = V[:, 2:], V[:, 1:-1], V[:, :-2]
    up = (Vp > V0) & (V0 > Vm)
    dn = (Vp < V0) & (V0 < Vm)
    dmax = torch.maximum((Vp - V0).abs(), (Vm - V0).abs())
    dmin = torch.minimum((Vp - V0).abs(), (Vm - V0).abs())
    mix = torch.where((Vp > Vm)[..., None], tp * dmax[..., None] + tm * dmin[..., None],
                      tp * dmin[..., None] + tm * dmax[..., None])
    tau = torch.where(up[..., None], tp, torch.where(dn[..., None], tm, mix))
    tau = tau / tau.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return tau, tp.norm(dim=-1), tm.norm(dim=-1)


V = torch.zeros(npair, N_IMG + 2, dtype=torch.float64)
V[:, 0], V[:, -1] = fA, fB
vel = torch.zeros(npair, N_IMG, 12, dtype=torch.float64)
dt = torch.full((npair,), DT0, dtype=torch.float64)
alpha = torch.full((npair,), A0, dtype=torch.float64)
npos = torch.zeros(npair, dtype=torch.long)
act = torch.ones(npair, dtype=torch.bool)
conv_it = torch.full((npair,), -1, dtype=torch.long)
fmax_hist = []
t0 = time.time()
it = 0
for it in range(MAX_IT):
    if not act.any() or P.n_g + act.sum() * N_IMG > BUDGET:
        break
    pa, F, G = energy_grad(Y, act)
    V[pa, 1:-1] = F
    tau, ltp, ltm = tangents(Y[pa], V[pa])
    gpar = (G * tau).sum(-1, keepdim=True)
    Fn = -(G - gpar * tau) + K_SPRING * (ltp - ltm)[..., None] * tau
    if it >= CI_START:
        imax = V[pa, 1:-1].argmax(1)
        r = torch.arange(len(pa))
        Fn[r, imax] = -G[r, imax] + 2 * gpar[r, imax] * tau[r, imax]
    fmax = Fn.norm(dim=-1).max(1).values
    done = (fmax < TOL) & (it >= CI_START)
    # FIRE
    v = vel[pa]
    Pw = (Fn * v).sum((1, 2))
    fn_norm = Fn.reshape(len(pa), -1).norm(dim=1).clamp_min(1e-12)
    v_norm = v.reshape(len(pa), -1).norm(dim=1)
    v = (1 - alpha[pa])[:, None, None] * v + (alpha[pa] * v_norm / fn_norm)[:, None, None] * Fn
    pos = Pw > 0
    npos[pa] = torch.where(pos, npos[pa] + 1, torch.zeros_like(npos[pa]))
    grow = pos & (npos[pa] > N_MIN)
    dt[pa] = torch.where(grow, (dt[pa] * F_INC).clamp(max=DT_MAX), torch.where(pos, dt[pa], dt[pa] * F_DEC))
    alpha[pa] = torch.where(grow, alpha[pa] * F_A, torch.where(pos, alpha[pa], torch.full_like(alpha[pa], A0)))
    v = torch.where(pos[:, None, None], v, torch.zeros_like(v))
    v = v + dt[pa][:, None, None] * Fn
    step = dt[pa][:, None, None] * v
    sn = step.norm(dim=-1, keepdim=True)
    step = step * (STEP_CAP / sn.clamp_min(1e-12)).clamp(max=1.0)
    vel[pa] = v
    upd = ~done
    Y[pa[upd], 1:-1] += step[upd]
    conv_it[pa[done]] = it
    act[pa[done]] = False
    if it % 50 == 0:
        bh = (V[:, 1:-1].max(1).values - torch.maximum(V[:, 0], V[:, -1]))
        log(f'it {it}: active {int(act.sum())}/{npair}; image force max p50 {float(fmax.median()):.3f}, max '
            f'{float(fmax.max()):.3f}; band barrier above higher end p50 {float(bh.median()):.2f}; gradient rows {P.n_g}; '
            f'{time.time() - t0:.0f} s')
    fmax_hist.append(fmax.median().item())

# final energies on the band
allp = torch.ones(npair, dtype=torch.bool)
pa, F, G = energy_grad(Y, allp)
V[:, 1:-1] = F
tau, ltp, ltm = tangents(Y, V)
gpar = (G * tau).sum(-1, keepdim=True)
Fn = -(G - gpar * tau)
imax = V[:, 1:-1].argmax(1)
r = torch.arange(npair)
Fn[r, imax] = -G[r, imax] + 2 * gpar[r, imax] * tau[r, imax]
fmax_final = Fn.norm(dim=-1).max(1).values
Xband = torch.stack([to_x(Y[p], torch.full((N_IMG + 2,), p)) for p in range(npair)])   # unwrapped
Vmax = V.max(1).values
b_hi = Vmax - torch.maximum(V[:, 0], V[:, -1])
b_lo = Vmax - torch.minimum(V[:, 0], V[:, -1])
# interior local minima along the band: prominence >= 0.05 nats (neb_core.band_minima; the earlier test against both
# neighbouring images missed minima falling between two near-equal images; s4d_hops.py labels them)
loc_min = torch.tensor([len(m) for m in band_minima(V.numpy(), 0.05)])
# chart clamps: rows 0-5 outside [-1, 1], theta row 9 below -0.99 (after wrap)
Xw = wrap_chart(Xband.reshape(-1, 12)).reshape(npair, N_IMG + 2, 12)
clamp = ((Xw[..., :6].abs() > 1).any(-1) | (Xw[..., 9] < -0.99)).sum(1)
# straight line between the same endpoints on the same f
tsl = torch.linspace(0, 1, 97, dtype=torch.float64)
SL = (xA[:, None] + tsl[None, :, None] * (xB - xA)[:, None]).reshape(-1, 12)
VS = P.f(wrap_chart(SL)).reshape(npair, -1)
s_hi = VS.max(1).values - torch.maximum(VS[:, 0], VS[:, -1])
s_lo = VS.max(1).values - torch.minimum(VS[:, 0], VS[:, -1])
# trainer reward along the converged band
temps = torch.full((len(Xw.reshape(-1, 12)),), kT, dtype=torch.float32)
ft, lg = [], []
with torch.no_grad():
    xw = Xw.reshape(-1, 12)
    for c in range(0, len(xw), 256):
        e, b = ef.analyze_crystal_batch(xw[c:c + 256].float(), P.mol(len(xw[c:c + 256])), temps[c:c + 256],
                                        return_batch=True)
        ft.append(e.double().flatten() / kT)
        lg.append(torch.stack([torch.as_tensor(b.reduction_en).double().flatten().clamp_min(0) * ef.reduction_coeff,
                               torch.as_tensor(b.jacobian_energy).double().flatten() / kT,
                               torch.as_tensor(b.density_energy).double().flatten() * ef.density_coeff / kT], 1))
VT = torch.cat(ft).reshape(npair, N_IMG + 2)
LG = torch.cat(lg).reshape(npair, N_IMG + 2, 3)   # nats: reduction wall, chart Jacobian, density, per image
t_hi = VT.max(1).values - torch.maximum(VT[:, 0], VT[:, -1])
t_lo = VT.max(1).values - torch.minimum(VT[:, 0], VT[:, -1])
# trainer reward on the straight line too
ftl = []
with torch.no_grad():
    sw = wrap_chart(SL)
    tt = torch.full((len(sw),), kT, dtype=torch.float32)
    for c in range(0, len(sw), 256):
        e, _ = ef.analyze_crystal_batch(sw[c:c + 256].float(), P.mol(len(sw[c:c + 256])), tt[c:c + 256],
                                        return_batch=True)
        ftl.append(e.double().flatten() / kT)
VTS = torch.cat(ftl).reshape(npair, -1)
ts_hi = VTS.max(1).values - torch.maximum(VTS[:, 0], VTS[:, -1])

xE = ce['xE']
cry_pairs = [(int(a), int(b)) for a, b in pairs]
q = lambda v, p_: float(torch.as_tensor(v, dtype=torch.float64).quantile(p_))
conv = conv_it >= 0
res = dict(n_pairs=npair, n_img=N_IMG, iterations=it + 1, converged=int(conv.sum()),
           force_final_p50=q(fmax_final, .5), force_final_max=float(fmax_final.max()),
           gradient_rows=P.n_g, forward_rows=P.n_f, wall_s=time.time() - t0,
           band_hi=dict(p10=q(b_hi, .1), p50=q(b_hi, .5), p90=q(b_hi, .9), max=float(b_hi.max())),
           band_lo=dict(p10=q(b_lo, .1), p50=q(b_lo, .5), p90=q(b_lo, .9), max=float(b_lo.max())),
           line_hi=dict(p10=q(s_hi, .1), p50=q(s_hi, .5), p90=q(s_hi, .9), max=float(s_hi.max())),
           line_lo=dict(p50=q(s_lo, .5), p90=q(s_lo, .9)),
           overestimate_hi_ratio_p50=q((s_hi / b_hi.clamp_min(1e-3)), .5),
           overestimate_hi_diff=dict(p10=q(s_hi - b_hi, .1), p50=q(s_hi - b_hi, .5), p90=q(s_hi - b_hi, .9)),
           trainer_band_hi=dict(p50=q(t_hi, .5), p90=q(t_hi, .9), max=float(t_hi.max())),
           trainer_band_lo=dict(p50=q(t_lo, .5), p90=q(t_lo, .9)),
           trainer_line_hi=dict(p50=q(ts_hi, .5), p90=q(ts_hi, .9)),
           band_wall_max_nats=dict(p50=q(LG[..., 0].max(1).values, .5), p90=q(LG[..., 0].max(1).values, .9)),
           band_jac_range_nats=dict(p50=q(LG[..., 1].max(1).values - LG[..., 1].min(1).values, .5),
                                    p90=q(LG[..., 1].max(1).values - LG[..., 1].min(1).values, .9)),
           pairs_with_interior_minima=int((loc_min > 0).sum()), pairs_touching_clamp=int((clamp > 0).sum()),
           per_pair=[dict(crystals=cp, E_kT=[float(xE[cp[0]] - xE.min()) / 1.0, float(xE[cp[1]] - xE.min())],
                          d2=float(s3['neb_d2'][k]), band_hi=float(b_hi[k]), band_lo=float(b_lo[k]),
                          line_hi=float(s_hi[k]), line_lo=float(s_lo[k]), trainer_band_hi=float(t_hi[k]),
                          trainer_band_lo=float(t_lo[k]), trainer_line_hi=float(ts_hi[k]),
                          converged_it=int(conv_it[k]), force=float(fmax_final[k]),
                          interior_minima=int(loc_min[k]), clamp_images=int(clamp[k]))
                     for k, cp in enumerate(cry_pairs)])
json.dump(res, open(os.path.join(OUT, 's4_neb.json'), 'w'), indent=1)
torch.save(dict(LG=LG, Y=Y, Xband=Xband, V=V, VS=VS, VT=VT, VTS=VTS, b_hi=b_hi, b_lo=b_lo, s_hi=s_hi, s_lo=s_lo,
                t_hi=t_hi, t_lo=t_lo, conv_it=conv_it, fmax_final=fmax_final, fmax_hist=fmax_hist, pairs=pairs,
                ii=ii, jj=jj), os.path.join(OUT, 's4_neb.pt'))
log('done', json.dumps({k: v for k, v in res.items() if k != 'per_pair'}))
