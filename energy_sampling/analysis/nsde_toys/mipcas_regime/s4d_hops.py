"""Step 4d: split each E_phys NEB band into elementary hops and label every hop's saddle by steepest descent
(scratch, 2026-12-03).

    CUDA_VISIBLE_DEVICES=-1 python s4d_hops.py

A band between crystals a and b can pass through a third crystal's basin, so its maximum need not be a saddle between
a and b. Here each band profile (s4c_path_bound.pt: the final band at 8 points per segment, endpoints in the chart) is
cut at its interior minima of prominence >= PROM; each piece between two adjacent minima is one elementary hop, and
its maximum the hop's saddle estimate (the climbing image is a converged saddle; other maxima are the band route's
maximum, an upper bound along that route). From each hop maximum two descents start, one on each side of the peak
along the band (at least 0.3 thermal units or 2 fine points from it, never past the adjacent minima), and follow
steepest descent of f = E_phys / kT in the band's whitened metric until |grad_y| < 0.02 (at most MAX_DESC steps). Each
end is polished by LM (mlib.lm), fingerprinted, and matched to the census classes (fingerprint distance D < 1) ->
crystal; an end that converges but matches no class is a minimum missing from the census. Interior band minima are
polished and matched the same way.
Writes OUT/s4d_hops.pt and OUT/s4d_hops.json.
"""
import json
import os
import time

import numpy as np
import torch

torch.set_num_threads(3)
from mlib import ART, OUT, Phys, build_ef, fingerprints, fp_distance, get_mol_and_tsf, lm, log, wrap_chart  # noqa: E402
from neb_core import band_minima  # noqa: E402

PROM, SUB, MAX_DESC, GTOL, DISP = 0.05, 8, 600, 0.02, 0.3

ph = torch.load(os.path.join(ART, 'phys_coverage.pt'), weights_only=False)
H = ph['H_minima'].double()
fp = torch.load(os.path.join(OUT, 's2_fingerprint.pt'), weights_only=False)
ce = torch.load(os.path.join(OUT, 's2c_census.pt'), weights_only=False)
s4 = torch.load(os.path.join(OUT, 's4_neb.pt'), weights_only=False)
s4c = torch.load(os.path.join(OUT, 's4c_path_bound.pt'), weights_only=False)
E, S, C = fp['E'].numpy(), fp['shell'].numpy(), fp['cont'].numpy()
cls_of_copy, cry_of_cls = ce['cls'], ce['cry_of_cls']
mol, tsf = get_mol_and_tsf()
ef, kT, _ = build_ef(tsf)
P = Phys(ef, kT, mol, envelope=1.0, chunk=128)

V, Y, pairs, ii, jj = s4['V'].double(), s4['Y'].double(), s4['pairs'], s4['ii'], s4['jj']
VF = s4c['ephys']['V'].double()                       # [p, (m-1)*SUB + 1]
npair, m = V.shape
assert VF.shape[1] == (m - 1) * SUB + 1
img_dev = float((VF[:, ::SUB] - V).abs().max())
L = torch.linalg.cholesky(0.5 * (H[ii] + H[jj]))
LTinv = torch.linalg.inv(L.transpose(1, 2))
Linv = torch.linalg.inv(L)
seg_len = (Y[:, 1:] - Y[:, :-1]).norm(dim=-1)        # thermal units per band segment


def y_at(k, q):
    """whitened point at fine index q of band k (piecewise linear through the images)."""
    s, r = divmod(int(q), SUB)
    if s >= m - 1:
        return Y[k, -1].clone()
    return Y[k, s] + (r / SUB) * (Y[k, s + 1] - Y[k, s])


# ---------------------------------------------------------------- hops on the fine profile
mins_fine = band_minima(VF.numpy(), PROM)
mins_img = band_minima(V.numpy(), PROM)
hops, starts, start_pid, start_ref = [], [], [], []
band_nodes = []
for k in range(npair):
    vf = VF[k].numpy()
    nodes = [0] + [int(q) for q in mins_fine[k]] + [len(vf) - 1]
    band_nodes.append(nodes)
    for a, b in zip(nodes[:-1], nodes[1:]):
        q = a + int(np.argmax(vf[a:b + 1]))
        h = dict(band=k, q_lo=a, q_hi=b, q_peak=q, S=float(vf[q]), monotone=q in (a, b),
                 ci=bool(abs(q / SUB - (int(V[k, 1:-1].argmax()) + 1)) <= 1))
        if not h['monotone']:
            sp = float(seg_len[k, min(q // SUB, m - 2)]) / SUB       # thermal units per fine point near the peak
            off = max(2, int(np.ceil(DISP / max(sp, 1e-9))))
            ql, qr = max(a + 1, q - off), min(b - 1, q + off)
            ql, qr = min(ql, q - 1), max(qr, q + 1)
            h['q_start'] = (ql, qr)
            for side, qq in ((0, ql), (1, qr)):
                starts.append(y_at(k, qq)); start_pid.append(k); start_ref.append((len(hops), side))
        hops.append(h)
log(f'{npair} bands: interior minima (prominence >= {PROM}) on the fine profile {sum(len(x) for x in mins_fine)} in '
    f'{sum(len(x) > 0 for x in mins_fine)} bands (image profile: {sum(len(x) for x in mins_img)} in '
    f'{sum(len(x) > 0 for x in mins_img)}); {len(hops)} hops, {sum(h["monotone"] for h in hops)} monotone; '
    f'{len(starts)} descents; fine profile vs image energies max |d| {img_dev:.1e}')

# ---------------------------------------------------------------- steepest descent in the band metric
y = torch.stack(starts)
pid = torch.tensor(start_pid)
to_x = lambda yy, pp: torch.einsum('nij,nj->ni', LTinv[pp], yy)
eta = torch.full((len(y),), 0.2, dtype=torch.float64)
f, gx = P.fg(to_x(y, pid), wrap=True)
act = torch.ones(len(y), dtype=torch.bool)
n_it = torch.zeros(len(y), dtype=torch.long)
t0 = time.time()
for it in range(MAX_DESC):
    gy = torch.einsum('nij,nj->ni', Linv[pid], gx)
    act &= gy.norm(dim=1) >= GTOL
    if not act.any():
        break
    ia = torch.nonzero(act).flatten()
    step = -eta[ia, None] * gy[ia]
    step = step * (0.3 / step.norm(dim=1, keepdim=True).clamp_min(1e-12)).clamp(max=1.0)
    yn = y[ia] + step
    fn, gn = P.fg(to_x(yn, pid[ia]), wrap=True)
    acc = fn < f[ia]
    y[ia[acc]], f[ia[acc]], gx[ia[acc]] = yn[acc], fn[acc], gn[acc]
    eta[ia] = torch.where(acc, (eta[ia] * 1.2).clamp(max=1.0), eta[ia] * 0.5)
    n_it[ia] += 1
    if it % 100 == 0:
        log(f'descent it {it}: active {int(act.sum())}/{len(y)}; gradient rows {P.n_g}; {time.time() - t0:.0f} s')
gyn = torch.einsum('nij,nj->ni', Linv[pid], gx).norm(dim=1)
log(f'descent: {int(n_it.max())} steps max, |g_y| p50 {float(gyn.median()):.4f}, max {float(gyn.max()):.4f}, '
    f'unconverged {int((gyn >= GTOL).sum())}')
xd = wrap_chart(to_x(y, pid))

# interior band minima: start at the fine-profile minimum
mins_pts, mins_ref = [], []
for k in range(npair):
    for q in mins_fine[k]:
        mins_pts.append(wrap_chart(to_x(y_at(k, q)[None], torch.tensor([k])))[0]); mins_ref.append((k, int(q)))
allx = torch.cat([xd, torch.stack(mins_pts)]) if mins_pts else xd
xr, st = lm(P, allx, max_it=60, tol=1e-6)
Er = (P.f(xr) * kT).numpy()
Sr, Cr, _ = fingerprints(P, xr)
D = fp_distance(Er, Sr, Cr, E, S, C)
near, Dmin = D.argmin(1), D.min(1)
cls_r = np.where(Dmin < 1, cls_of_copy[near], -1)
# minima missing from the census: converged, unmatched; group them by the same identity distance
new_id = np.full(len(xr), -1)
un = np.nonzero((cls_r < 0) & (st.numpy() == 1))[0]
reps = []
for i in un:
    for r_i, r in enumerate(reps):
        if fp_distance(Er[[i]], Sr[[i]], Cr[[i]], Er[[r]], Sr[[r]], Cr[[r]])[0, 0] < 1:
            new_id[i] = r_i
            break
    else:
        new_id[i] = len(reps)
        reps.append(i)
log(f'labels: {int((cls_r >= 0).sum())}/{len(xr)} matched a census class; {len(un)} converged unmatched '
    f'({len(reps)} distinct new minima); LM converged {int((st == 1).sum())}/{len(st)}')


def node(i):
    """('c', crystal) for a census match, ('n', j) for a new minimum, ('x', -1) when LM did not converge unmatched."""
    if cls_r[i] >= 0:
        return ('c', int(cry_of_cls[cls_r[i]]))
    if new_id[i] >= 0:
        return ('n', int(new_id[i]))
    return ('x', -1)


nd = len(xd)
for di, (h_i, side) in enumerate(start_ref):
    h = hops[h_i]
    h.setdefault('ends', [None, None])
    h['ends'][side] = dict(node=node(di), cls=int(cls_r[di]), f=float(Er[di] / kT), D=float(Dmin[di]),
                           lm=int(st[di]), descent_steps=int(n_it[di]), grad_y=float(gyn[di]))
band_min_labels = {}
for j, (k, q) in enumerate(mins_ref):
    i = nd + j
    band_min_labels[(k, q)] = dict(node=node(i), cls=int(cls_r[i]), f=float(Er[i] / kT), D=float(Dmin[i]),
                                   lm=int(st[i]), f_band=float(VF[k, q]))
# endpoints: the census copies the band was built between
for k, (a, b) in enumerate(pairs):
    band_min_labels[(k, 0)] = dict(node=('c', int(a)), cls=int(cls_of_copy[int(ii[k])]), f=float(VF[k, 0]),
                                   D=0.0, lm=1, f_band=float(VF[k, 0]))
    band_min_labels[(k, VF.shape[1] - 1)] = dict(node=('c', int(b)), cls=int(cls_of_copy[int(jj[k])]),
                                                 f=float(VF[k, -1]), D=0.0, lm=1, f_band=float(VF[k, -1]))
# consistency: does each descent end where the band's adjacent minimum is?
agree = 0
nonmono = [h for h in hops if not h['monotone']]
for h in nonmono:
    lo_lab, hi_lab = band_min_labels[(h['band'], h['q_lo'])]['node'], band_min_labels[(h['band'], h['q_hi'])]['node']
    h['adjacent_nodes'] = [lo_lab, hi_lab]
    h['ends_match_adjacent'] = [h['ends'][0]['node'] == lo_lab, h['ends'][1]['node'] == hi_lab]
    agree += all(h['ends_match_adjacent'])
for h in hops:
    if h['monotone']:
        h['adjacent_nodes'] = [band_min_labels[(h['band'], h['q_lo'])]['node'],
                               band_min_labels[(h['band'], h['q_hi'])]['node']]
ci_own = 0
for k, (a, b) in enumerate(pairs):
    ci = [h for h in nonmono if h['band'] == k and h['q_peak'] == int(VF[k].argmax())]
    if ci and {ci[0]['ends'][0]['node'], ci[0]['ends'][1]['node']} == {('c', int(a)), ('c', int(b))}:
        ci_own += 1
log(f'hop descents ending at the band\'s adjacent minima on both sides: {agree}/{len(nonmono)}; band maxima whose '
    f'descents end at the pair\'s own two crystals: {ci_own}/{npair}')

res = dict(prominence_nats=PROM, n_bands=npair, fine_points_per_segment=SUB,
           bands_with_interior_minima_fine=int(sum(len(x) > 0 for x in mins_fine)),
           bands_with_interior_minima_images=int(sum(len(x) > 0 for x in mins_img)),
           interior_minima_fine=int(sum(len(x) for x in mins_fine)),
           bands_with_minimum_below_both_ends=int(sum(1 for k in range(npair) if len(mins_fine[k]) and
                                                      VF[k, torch.as_tensor(mins_fine[k])].min() < min(VF[k, 0], VF[k, -1]) - PROM)),
           n_hops=len(hops), n_monotone=int(sum(h['monotone'] for h in hops)), n_descents=len(xd),
           descent_unconverged=int((gyn >= GTOL).sum()), lm_converged=int((st == 1).sum()), lm_total=len(st),
           matched=int((cls_r >= 0).sum()), new_minima=len(reps),
           new_minima_E_kT=[float(Er[r] / kT) for r in reps],
           hops_ends_match_adjacent=agree, n_nonmonotone=len(nonmono), band_max_drains_to_pair=ci_own,
           rows=dict(gradient=P.n_g, forward=P.n_f, hessian=P.n_h), wall_s=time.time() - t0,
           fine_vs_image_max_abs=img_dev)
json.dump(dict(res, hops=hops, band_minima={f'{k}:{q}': v for (k, q), v in band_min_labels.items()}),
          open(os.path.join(OUT, 's4d_hops.json'), 'w'), indent=1, default=lambda o: list(o) if isinstance(o, tuple) else str(o))
torch.save(dict(res=res, hops=hops, band_min_labels=band_min_labels, xr=xr, st=st, Er=Er, cls_r=cls_r, new_id=new_id,
                Sr=Sr, Cr=Cr, start_ref=start_ref, mins_ref=mins_ref), os.path.join(OUT, 's4d_hops.pt'))
log('done', json.dumps(res))
