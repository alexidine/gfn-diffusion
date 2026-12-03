"""Part B', the TARGET's conditionals in the flow's order, from a model that joins the data (where the minima are) to
the energy scans (how wide a minimum is at kT):

    p(x) = sum_a w_a prod_j phi_j(x_j; x_a,j, s_j)

over the 4,012 MIPCAS search anchors a, with s_j = the median width (sigma, latent units) of an anchor's own basin on
row j in the 1-D energy scans (Part C, out/partC_slices.jsonl; a conditional width, so the model is if anything too
sharp), and two weightings: 'flat' (every anchor 1: what the MLE phase trains toward, up to the kick shape) and
'boltz' (w_a = exp(-(E_a - E_min) / kT), the anchor's stored energy, kT 2.5 kJ/mol; the TB target if every basin had
the same volume). On a circular row j whose scans show two equal basins 1 latent unit apart (the half-cell image),
phi_j is the average of the blob and its image.

Exact conditionals p(x_j | x_<j) at 24 query points drawn from the model (one block, identity order), on a
16,384-point grid. Basins: basins.py. For the spline fits (fit_jobs.py) each row keeps the query with the most basins
(ties: the narrowest) and the median query.

    python partB_model.py     # -> out/partBm.jsonl, out/partBm_dens.pt
"""
import json
import math
import os

import numpy as np
import torch

from common import HERE
from basins import basins, summary

torch.set_default_dtype(torch.float64)
G = 16384
DX = 2.0 / G
XG = -1 + DX * (torch.arange(G) + 0.5)
NQ = 24


def thermal_widths():
    S = [json.loads(l) for l in open(os.path.join(HERE, 'out', 'partC_slices.jsonl'))]
    s, img = {}, {}
    for j in range(12):
        rows = [r for r in S if r['row'] == j]
        own = []
        two = 0
        for r in rows:
            bs = r['basins']
            if not bs:
                continue
            # own basin = the one whose centre is nearest the anchor's value (circular distance on circular rows)
            d = [abs(((b['centre'] - r['anchor_x']) + 1) % 2 - 1) if r['circular'] else abs(b['centre'] - r['anchor_x'])
                 for b in bs]
            own.append(bs[int(np.argmin(d))]['sigma'])
            if r['circular'] and len(bs) == 2 and abs(abs(bs[0]['centre'] - bs[1]['centre']) - 1) < 0.02 \
                    and abs(bs[0]['mass'] - bs[1]['mass']) < 0.1:
                two += 1
        s[j] = float(np.median(own))
        img[j] = two >= 0.75 * len(rows)
    return s, img


def comp_logpdf(xq, centres, s, image):
    """[A, n] log phi(xq; centre, s) for every anchor, with the half-cell image on a circular row."""
    d = xq[None, :] - centres[:, None]
    d = torch.remainder(d + 1, 2) - 1
    lp = -0.5 * (d / s) ** 2 - math.log(s * math.sqrt(2 * math.pi))
    if image:
        d2 = torch.remainder(d + 2, 2) - 1
        lp2 = -0.5 * (d2 / s) ** 2 - math.log(s * math.sqrt(2 * math.pi))
        lp = torch.logaddexp(lp, lp2) - math.log(2)
    return lp


def main():
    d = torch.load(os.path.join(HERE, '..', 'spline_floor', 'out', 'mipcas_latents.pt'), weights_only=False)
    a = d['kind'] == 0
    L = d['latents'][a].double()
    E = d['gfn_energy'][a].double()
    circ = d['circular']
    T = float(d['temperature'])
    s, img = thermal_widths()
    print('thermal widths', {j: round(v, 4) for j, v in s.items()}, 'image rows', [j for j in img if img[j]])
    out = os.path.join(HERE, 'out', 'partBm.jsonl')
    open(out, 'w').close()
    items = []
    for wname in ('flat', 'boltz'):
        logw = torch.zeros(L.shape[0]) if wname == 'flat' else -(E - E.min()) / T
        logw = logw - torch.logsumexp(logw, 0)
        ess = float(1.0 / torch.exp(2 * logw).sum())
        g = torch.Generator().manual_seed(0)
        qa = torch.multinomial(torch.exp(logw), NQ, replacement=True, generator=g)
        Q = L[qa].clone()
        for j in range(12):
            Q[:, j] = Q[:, j] + s[j] * torch.randn(NQ, generator=g)
            if img[j]:
                Q[:, j] = Q[:, j] + (torch.rand(NQ, generator=g) < 0.5).double()
            if circ[j]:
                Q[:, j] = torch.remainder(Q[:, j] + 1, 2) - 1
            else:
                Q[:, j] = Q[:, j].clamp(-1, 1)
        cond = logw[:, None].repeat(1, NQ)              # [A, NQ] log weight given x_<j
        for j in range(12):
            lp_grid = comp_logpdf(XG, L[:, j], s[j], img[j])         # [A, G]
            recs = []
            for q in range(NQ):
                r = torch.softmax(cond[:, q], 0)
                keep = r > 1e-12
                lpx = torch.logsumexp(torch.log(r[keep])[:, None] + lp_grid[keep], 0)
                p = torch.exp(lpx - lpx.max())
                if not circ[j]:
                    pass   # bounded row: the blob restricted to [-1, 1] (renormalised below)
                p = p / (p.sum() * DX)
                bs = basins(p.numpy(), DX, circ[j], sub_prom=0.05)
                sm = summary(bs)
                rec = dict(set=f'mipcas_model_{wname}', row=j, query=q, circular=bool(circ[j]), s_row=s[j],
                           image=bool(img[j]), ess_anchors=ess, n_anchors_resp_gt_1pct=int((r > 0.01).sum()), **sm)
                recs.append((rec, p))
                with open(out, 'a') as f:
                    f.write(json.dumps(rec) + '\n')
            # update the conditioning with row j at the queries
            cond = cond + comp_logpdf(Q[:, j], L[:, j], s[j], img[j])
            nb = [r[0]['n_basins'] for r in recs]
            print(wname, 'row', j, 'basins over queries: median', float(np.median(nb)), 'max', max(nb),
                  'sig_min', min((r[0]['sig_min'] or 9) for r in recs), flush=True)
            order = sorted(range(NQ), key=lambda i: (recs[i][0]['n_basins'], -(recs[i][0]['sig_min'] or 9)))
            for tag, i in (('max', order[-1]), ('median', order[NQ // 2])):
                rec, p = recs[i]
                items.append(dict(id=f'mipcas_model_{wname}|row{j}|{tag}|q{i}', set=f'mipcas_model_{wname}', row=j,
                                  what=f'cond_{tag}', p=p.float(), circular=bool(circ[j]),
                                  n_basins=rec['n_basins'], sig_min=rec['sig_min']))
    torch.save(dict(dx=DX, items=items, widths=s, image=img), os.path.join(HERE, 'out', 'partBm_dens.pt'))


if __name__ == '__main__':
    main()
