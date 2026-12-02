"""Explanatory figure for the spline-sizing rule (explain_spline.png): (A) where a 16-bin spline's bins sit on U-Base's
4-mode first row, fitted from an even layout vs from flattened-quantile knots; (B) the 1-D floor against bins for 1-16
modes, with the rule B = 8 + 2.5 M marked; (C) the same for narrower modes at M = 4; (D) the bin-height-floor leak,
from an even layout vs a good layout. Reads out/*.jsonl; panel A runs two fits (about a minute, CPU).

  CUDA_VISIBLE_DEVICES=-1 python analysis/spline_floor/explain.py"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ES = os.path.dirname(os.path.dirname(HERE))
for p in (ES, os.path.dirname(ES), HERE, os.path.join(ES, 'analysis', 'toy_ladder')):
    sys.path.insert(0, p)
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import spline1d  # noqa: E402
from toy_floor import row_density  # noqa: E402
from target import MixtureTarget  # noqa: E402

torch.set_default_dtype(torch.float64)
OUT = os.path.join(HERE, 'out')
jl = lambda f: [json.loads(l) for l in open(os.path.join(OUT, f))]
C1, C2, C3 = '#2a6fdb', '#e0702a', '#1a9e77'

fig = plt.figure(figsize=(15, 9.6))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.42, wspace=0.28)

# ---- (A) where the bins sit
t = MixtureTarget(N=4, kinds='bcbc', d_c=0, M=4, sigma=0.02, seed=0)
c = t.sample_conditions(1, seed=1000)
G = 8192
xg = torch.linspace(-1, 1, G + 1)
xg = 0.5 * (xg[1:] + xg[:-1])
dx = 2.0 / G
pg, w_eff, mus, sig = row_density(t, c, 0, None, xg)
K, hmin = 16, 1e-7
inits = dict(spline1d.standard_inits(xg, pg, dx, K, hmin, False))
fits = {}
for name, lab in (('uniform', 'even layout (the flow\'s own start)'), ('q_b0.125_a0.05', 'flattened-quantile knots')):
    r = spline1d.fit(xg, pg, dx, K, False, hmin, inits=[(name, inits[name])], n_polish=1)
    fits[name] = (lab, r)
axA = fig.add_subplot(gs[0, :2])
axA.plot(xg, pg, color='0.2', lw=2.2, label='target marginal p (row 0: 4 basins, width 0.02)')
for (name, col) in (('uniform', C2), ('q_b0.125_a0.05', C1)):
    lab, r = fits[name]
    q = torch.exp(spline1d.log_q_fast(xg, r['theta'], K, False, hmin)).detach()
    wfr, _ = spline1d.bin_layout(r['theta'], K, hmin)
    knots = -1 + 2 * torch.cat([torch.zeros(1), torch.cumsum(wfr, 0)])
    axA.plot(xg, q, color=col, lw=1.3, ls='--', label=f'q, {lab}: KL {r["kl"]:.4f} nats')
    y = -0.06 * float(pg.max()) * (1 if name == 'uniform' else 2)
    axA.plot(knots, np.full(len(knots), y), '|', color=col, ms=14, mew=2)
axA.text(-0.99, -0.06 * float(pg.max()), 'knots (even start)', color=C2, fontsize=8, va='bottom')
axA.text(-0.99, -0.12 * float(pg.max()), 'knots (quantile start)', color=C1, fontsize=8, va='bottom')
axA.set_xlim(-1, 1)
axA.set_ylim(-0.16 * float(pg.max()), 1.1 * float(pg.max()))
axA.set_xlabel('row 0 value (the flow\'s interval [-1, 1])')
axA.set_ylabel('density')
axA.set_title('(A) 16 bins on U-Base row 0: from an even start the knots stay spread out and the basins share too few bins',
              fontsize=10, loc='left')
axA.legend(fontsize=8, loc='upper right')

# ---- (D) the height-floor leak
axD = fig.add_subplot(gs[0, 2])
L = [r for r in jl('leak_check.jsonl') if r['h_min'] == 1e-3]
rows = sorted({(r['problem'], r['row'], r['bins'], r['n_modes']) for r in L})
labels, vu, vb, nu, nb = [], [], [], [], []
for (pr, rw, b, nm) in rows:
    u = [r for r in L if (r['problem'], r['row'], r['bins']) == (pr, rw, b) and r['start'] == 'uniform']
    bb = [r for r in L if (r['problem'], r['row'], r['bins']) == (pr, rw, b) and r['start'] == 'best']
    if u and bb:
        labels.append(f'{pr} row {rw}\n{nm} basin{"s" if nm > 1 else ""}, {b} bins')
        vu.append(u[0]['kl']); vb.append(bb[0]['kl']); nu.append(u[0]['n_floor_bins']); nb.append(bb[0]['n_floor_bins'])
yy = np.arange(len(labels))
axD.barh(yy + 0.2, vu, 0.38, color=C2, label='even start')
axD.barh(yy - 0.2, vb, 0.38, color=C1, label='good start')
for i in range(len(labels)):
    axD.text(vu[i], yy[i] + 0.2, f' {nu[i]} bins at floor', va='center', fontsize=7)
    axD.text(vb[i], yy[i] - 0.2, f' {nb[i]}', va='center', fontsize=7)
axD.set_yticks(yy)
axD.set_yticklabels(labels, fontsize=7)
axD.invert_yaxis()
axD.set_xlabel('KL(p||q) per row (nats), bin-height floor 1e-3')
axD.set_title('(D) floor leak = (bins left in empty space) x h_min', fontsize=10, loc='left')
axD.legend(fontsize=8, loc='lower right')

# ---- (B) bins needed vs number of basins
axB = fig.add_subplot(gs[1, 0])
S = [r for r in jl('sweep_modes_b.jsonl') if r['h_min'] == 1e-7]
cols = plt.cm.viridis(np.linspace(0.05, 0.85, 5))
for i, M in enumerate(sorted({r['M'] for r in S})):
    rr = sorted([r for r in S if r['M'] == M], key=lambda r: r['bins'])
    axB.plot([r['bins'] for r in rr], [max(r['kl'], 1e-5) for r in rr], 'o-', color=cols[i], ms=4, label=f'{M} basin{"s" if M > 1 else ""}')
    rule = 8 + 2.5 * M
    axB.axvline(rule, color=cols[i], lw=0.8, ls=':')
axB.axhline(0.005, color='0.4', lw=0.8, ls='--')
axB.text(8.3, 0.0057, '0.005 nats per row', fontsize=7, color='0.35')
axB.set_xscale('log', base=2); axB.set_yscale('log')
axB.set_xticks([8, 16, 32, 64]); axB.set_xticklabels(['8', '16', '32', '64'])
axB.set_xlabel('bins'); axB.set_ylabel('best 1-D KL per row (nats)')
axB.set_title('(B) basins of width 0.02: dotted = the rule 8 + 2.5 x basins', fontsize=10, loc='left')
axB.legend(fontsize=7)

# ---- (C) narrower basins
axC = fig.add_subplot(gs[1, 1])
S2 = [r for r in jl('sweep_sigma_b.jsonl') if r['h_min'] == 1e-7 and r['M'] == 4]
cols = plt.cm.plasma(np.linspace(0.05, 0.8, 5))
for i, s in enumerate(sorted({r['sigma'] for r in S2}, reverse=True)):
    rr = sorted([r for r in S2 if r['sigma'] == s], key=lambda r: r['bins'])
    axC.plot([r['bins'] for r in rr], [max(r['kl'], 1e-5) for r in rr], 'o-', color=cols[i], ms=4,
             label=f'width {s:g} ({100 * s / 2:.2g}% of interval)')
axC.axvline(18, color='0.5', lw=0.8, ls=':')
axC.axhline(0.005, color='0.4', lw=0.8, ls='--')
axC.set_xscale('log', base=2); axC.set_yscale('log')
axC.set_xticks([8, 16, 32, 64]); axC.set_xticklabels(['8', '16', '32', '64'])
axC.set_xlabel('bins'); axC.set_ylabel('best 1-D KL per row (nats)')
axC.set_title('(C) 4 basins, narrower: more bins needed, and a floor\nnear 0.001-0.002 below width 0.005 (unresolved)', fontsize=10, loc='left')
axC.legend(fontsize=7)

# ---- the rule, as text
axT = fig.add_subplot(gs[1, 2]); axT.axis('off')
axT.text(0, 1, 'Sizing a spline flow (one block, shared bins)', fontsize=11, fontweight='bold', va='top')
axT.text(0, 0.88, (
    '1. For each row j in the flow\'s order, count K_j: the basins\n'
    '   holding >= 0.1% of the mass of that row\'s conditional\n'
    '   (row 0: its marginal; later rows: given the earlier rows).\n\n'
    '2. Bins:  B = max_j (8 + 2.5 K_j)   for <= 0.005 nats per row\n'
    '               (8 + 3 K_j for <= 0.001); add some when basins\n'
    '               are narrower than ~0.5% of the interval (C).\n\n'
    '3. Height floor:  leak ~ rows x (B - bins inside basins) x h_min\n'
    '   keep it < 0.1 x tolerance:  h_min <= 0.1 tol / (rows x B)\n'
    '   (tol 0.01, 12 rows, 32 bins -> h_min <= 2.6e-6; 1e-7 is safe)\n\n'
    '4. Start: knots at the quantiles of a flattened marginal p^(1/8)\n'
    '   (+5% uniform), so each basin and each gap gets bins (A).\n'
    '   An even start leaves bins stranded between basins: the\n'
    '   16-bin stall, and most of the 1e-3 leak (D).'), fontsize=9, va='top', family='monospace')
fig.suptitle('What a rational-quadratic spline row can express, and why where it starts matters (1-D fits, exact '
             'toy densities; KL = best of the fitted starts, an upper bound on the floor)', fontsize=10.5)
fig.savefig(os.path.join(HERE, 'explain_spline.png'), dpi=115, bbox_inches='tight')
print({k: round(v[1]['kl'], 5) for k, v in fits.items()})
