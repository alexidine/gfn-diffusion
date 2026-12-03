"""Part B: what the real latent rows ask of one spline row, from the prior data (survey step; fits by fit_jobs.py).

Sets (each a 1-D sample per latent row, rows in the flow's order = the chart's own order, one block):
  mipcas_anchors       4,012 search anchors of the MIPCAS noised prior (eLJ, P-1)                      [kind 0]
  mipcas_children      their 40,120 noised children (the MLE rows)                                    [kind 1]
  acridine_anchors0    5,290 acridine search anchors (old MACE, P2_1/c), symmetry image 0 only
  acridine_anchors8    the same anchors in all 8 symmetry images (what train.py loads: equalized_prior)
  acridine_flood0      28,600 acridine flood states, image 0
Dead rows (acridine rows 3 and 5, constant) are skipped.

Per row: a Gaussian KDE (reflected at +-1 on a bounded row, wrapped on a circular one) on a 16,384-point grid, its
bandwidth h chosen by held-out likelihood (80/20 split, h in 0.00025 .. 0.064). Basins and widths: basins.py. A basin
sigma near h is bandwidth-limited (the true basin is narrower); `sig_min_deconv` = sqrt(sigma^2 - h^2).
Internal structure: a fine KDE (h_f = h / 3) refitted on 30 bootstrap resamples; a fine sub-peak counts when a peak
within h_f of it appears in >= 80% of them.
Conditionals (anchor and flood sets that are not too big): row j given row 0 in quintile bins (j >= 1); given rows
(0, 1) in 3 x 3 tercile bins (j >= 2); given all earlier rows, the 400 nearest anchors (standardised earlier-row
features, circular rows as sin/cos) of 10 random query anchors (j >= 2). Each conditional gets its own CV KDE.
For the spline fits the survey saves, per row: the marginal KDE and, per conditioning kind, the conditional KDE with
the most basins (ties: the narrowest).

    CUDA_VISIBLE_DEVICES=-1 python partB.py SET      # -> out/partB_SET.jsonl, out/partB_SET_dens.pt
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

from common import HERE
from basins import basins, summary

torch.set_default_dtype(torch.float64)
G = 16384
DX = 2.0 / G
XG = -1 + DX * (torch.arange(G) + 0.5)
HS = (0.00025, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064)


def kde(x, h, circular):
    """Gaussian KDE on the grid by FFT convolution of the histogram: circular rows wrap (period 2), bounded rows
    reflect at +-1 (one reflection each side; h <= 0.064 is far below the interval)."""
    hist = torch.histc(x, bins=G, min=-1.0, max=1.0)
    if circular:
        off = torch.arange(G)
        off = torch.minimum(off, G - off).double() * DX
        k = torch.exp(-0.5 * (off / h) ** 2)
        p = torch.fft.irfft(torch.fft.rfft(hist) * torch.fft.rfft(k / k.sum()), n=G)
    else:
        pad = torch.cat([hist.flip(0), hist, hist.flip(0)])          # 3G
        n = 4 * G
        off = torch.arange(n)
        off = torch.minimum(off, n - off).double() * DX
        k = torch.exp(-0.5 * (off / h) ** 2)
        full = torch.fft.irfft(torch.fft.rfft(pad, n=n) * torch.fft.rfft(k / k.sum()), n=n)
        p = full[G:2 * G]
    p = p.clamp_min(0)
    p = torch.where(p < 1e-14 * p.max(), torch.zeros_like(p), p)
    return p / (p.sum() * DX)




def kde_cv(x, circular, seed=0, groups=None):
    """h by held-out likelihood, the 20% held out by GROUP (a state's symmetry images, an anchor's children): exact
    or near copies on both sides of the split would otherwise drive h to the smallest candidate."""
    g = torch.Generator().manual_seed(seed)
    if groups is None:
        perm = torch.randperm(x.shape[0], generator=g)
        n_te = max(1, x.shape[0] // 5)
        te, tr = x[perm[:n_te]], x[perm[n_te:]]
    else:
        ug, inv = torch.unique(groups, return_inverse=True)
        held = torch.rand(ug.shape[0], generator=g) < 0.2
        m = held[inv]
        if int(m.sum()) == 0 or int((~m).sum()) == 0:
            m = torch.rand(x.shape[0], generator=g) < 0.2
        te, tr = x[m], x[~m]
    best = None
    for h in HS:
        p = kde(tr, h, circular)
        idx = ((te + 1) / DX).long().clamp(0, G - 1)
        ll = float(torch.log(p[idx].clamp_min(1e-12)).mean())
        if best is None or ll > best[1]:
            best = (h, ll)
    return best[0], kde(x, best[0], circular)


def stable_subpeaks(x, h, circular, bs, n_boot=30, seed=0):
    """Per basin: fine-KDE sub-peaks (prominence >= 10% of own height) that recur in >= 80% of bootstraps, minus 1."""
    from scipy.signal import find_peaks
    hf = max(h / 3, 0.0005)

    def peaks(xx):
        a = kde(xx, hf, circular).numpy()
        pk, pr = find_peaks(np.concatenate([[0], a, [0]]), prominence=0)
        pk = pk - 1
        return pk[pr['prominences'] >= 0.1 * a[pk]]

    ref = peaks(x)
    if len(ref) == 0:
        return [0] * len(bs), hf
    g = torch.Generator().manual_seed(seed)
    hits = np.zeros(len(ref))
    tol = max(1, int(round(hf / DX)))
    for _ in range(n_boot):
        pb = peaks(x[torch.randint(0, x.shape[0], (x.shape[0],), generator=g)])
        if len(pb):
            dmin = np.abs(ref[:, None] - pb[None, :]).min(1)
            hits += dmin <= tol
    stable = ref[hits >= 0.8 * n_boot]
    out = []
    for b in bs:
        lo, hi = b['lo'], b['hi']
        # basins.py rolls circular rows to their minimum before indexing; recover positions in grid order
        out.append(int(max(0, ((stable >= lo) & (stable < hi)).sum() - 1)) if not circular else None)
    if circular:   # catchment indices are in the rolled frame: count by centre distance instead
        cen = np.array([b['centre'] for b in bs])
        xs = -1 + DX * (stable + 0.5)
        own = np.argmin(np.abs(((xs[:, None] - cen[None, :]) + 1) % 2 - 1), 1) if len(xs) else np.array([], int)
        out = [int(max(0, (own == i).sum() - 1)) for i in range(len(bs))]
    return out, hf


def row_record(x, circular, with_sub=True, groups=None):
    h, p = kde_cv(x, circular, groups=groups)
    bs = basins(p.numpy(), DX, circular)
    s = summary(bs)
    s.update(n=int(x.shape[0]), h=h)
    if s['sig_min'] is not None:
        s['sig_min_deconv'] = math.sqrt(max(s['sig_min'] ** 2 - h ** 2, 0.0))
        s['bandwidth_limited'] = bool(s['sig_min'] < 1.25 * h)
    if with_sub and bs:
        sub, hf = stable_subpeaks(x, h, circular, bs)
        s['fine_sub_max'] = max(sub)
        s['fine_sub_total'] = int(sum(sub))
        s['h_fine'] = hf
    s['basins'] = [{k: b[k] for k in ('centre', 'sigma', 'mass', 'sub_peaks')} for b in bs]
    return s, p


def feats(L, circ, rows):
    cols = []
    for j in rows:
        if circ[j]:
            cols += [torch.sin(np.pi * L[:, j]), torch.cos(np.pi * L[:, j])]
        else:
            cols.append(L[:, j])
    F = torch.stack(cols, 1)
    return (F - F.mean(0)) / F.std(0).clamp_min(1e-9)


def load_set(name):
    if name.startswith('mipcas'):
        d = torch.load(os.path.join(HERE, '..', 'spline_floor', 'out', 'mipcas_latents.pt'), weights_only=False)
        sel = d['kind'] == (0 if name == 'mipcas_anchors' else 1)
        grp = d['parent'].clone()
        grp[d['kind'] == 0] = torch.arange(int((d['kind'] == 0).sum()))
    else:
        d = torch.load(os.path.join(HERE, 'out', 'acridine_latents.pt'), weights_only=False)
        if name == 'acridine_anchors0':
            sel = (d['kind'] == 0) & (d['image_id'] == 0)
        elif name == 'acridine_anchors8':
            sel = d['kind'] == 0
        else:
            sel = (d['kind'] == 1) & (d['image_id'] == 0)
        grp = d['source_row'].clone()
    return d['latents'][sel].double(), d['circular'], list(d['dead']), grp[sel]


def main(name):
    torch.set_num_threads(4)
    L, circ, dead, grp = load_set(name)
    rows = [j for j in range(12) if j not in dead]
    n = L.shape[0]
    cap = 20000
    out = os.path.join(HERE, 'out', f'partB_{name}.jsonl')
    open(out, 'w').close()
    dens = []
    g = torch.Generator().manual_seed(0)
    sub = torch.randperm(n, generator=g)[:cap] if n > cap else torch.arange(n)
    Lc, Gc = L[sub], grp[sub]
    do_cond = Lc.shape[0] <= cap
    for jj, j in enumerate(rows):
        t0 = time.time()
        rec, p = row_record(Lc[:, j], circ[j], groups=Gc)
        rec.update(set=name, row=j, circular=bool(circ[j]), what='marginal')
        with open(out, 'a') as f:
            f.write(json.dumps(rec) + '\n')
        dens.append(dict(id=f'{name}|row{j}|marginal', set=name, row=j, what='marginal', p=p.float(),
                         circular=bool(circ[j]), n_basins=rec['n_basins'], sig_min=rec['sig_min']))
        print(name, 'row', j, 'marginal', {k: rec[k] for k in ('n_basins', 'sig_min', 'h', 'fine_sub_max')
                                           if k in rec}, f'{time.time() - t0:.1f}s', flush=True)
        if not do_cond or jj == 0:
            continue
        conds = []
        x0 = Lc[:, rows[0]]
        q = torch.quantile(x0, torch.linspace(0, 1, 6))
        for b in range(5):
            m = (x0 >= q[b]) & (x0 <= q[b + 1])
            conds.append(('bin_row0', f'q{b}', m))
        if jj >= 2:
            x1 = Lc[:, rows[1]]
            q0, q1 = torch.quantile(x0, torch.linspace(0, 1, 4)), torch.quantile(x1, torch.linspace(0, 1, 4))
            for a in range(3):
                for b in range(3):
                    m = (x0 >= q0[a]) & (x0 <= q0[a + 1]) & (x1 >= q1[b]) & (x1 <= q1[b + 1])
                    conds.append(('bin_row01', f't{a}{b}', m))
            F = feats(Lc, circ, rows[:jj])
            qi = torch.randperm(Lc.shape[0], generator=torch.Generator().manual_seed(j))[:10]
            for i in qi.tolist():
                dd = ((F - F[i]) ** 2).sum(1)
                m = torch.zeros(Lc.shape[0], dtype=torch.bool)
                m[torch.topk(dd, min(400, Lc.shape[0]), largest=False).indices] = True
                conds.append(('knn400_all_earlier', f'a{i}', m))
        best = {}
        for kind, tag, m in conds:
            if int(m.sum()) < 50:
                continue
            r, pc = row_record(Lc[m, j], circ[j], with_sub=False, groups=Gc[m])
            r.update(set=name, row=j, circular=bool(circ[j]), what=kind, tag=tag)
            with open(out, 'a') as f:
                f.write(json.dumps(r) + '\n')
            score = (r['n_basins'], -(r['sig_min'] or 9))
            if kind not in best or score > best[kind][0]:
                best[kind] = (score, pc, r)
        for kind, (sc, pc, r) in best.items():
            dens.append(dict(id=f'{name}|row{j}|{kind}|{r["tag"]}', set=name, row=j, what=kind, p=pc.float(),
                             circular=bool(circ[j]), n_basins=r['n_basins'], sig_min=r['sig_min']))
        print(name, 'row', j, 'conditionals', {k: (v[2]['n_basins'], round(v[2]['sig_min'] or 0, 4)) for k, v in
                                               best.items()}, f'{time.time() - t0:.1f}s', flush=True)
    torch.save(dict(dx=DX, items=dens), os.path.join(HERE, 'out', f'partB_{name}_dens.pt'))


if __name__ == '__main__':
    main(sys.argv[1])
