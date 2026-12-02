"""Per-row spline needs of a crystal prior's latent rows (extract_latents.py output), three ways.

  marginals  each latent row's empirical 1-D marginal, anchors and children separately: modes and the narrowest
             mode width (cross-validated KDE, peaks of prominence >= 25% of their height and height >= 1% of the
             max), then one spline (spline1d, the NF's parameterisation) fitted by maximum likelihood on the training
             rows across bins K; held-out NLL per K gives each row's knee.
  binned     children only: row j's conditional given row 0 in quintile bins (j = 1..11), and given rows (0, 1) in
             3 x 3 tercile bins (j = 2..11); the same fits per bin, held-out NLL weighted by bin share.
  mixture    a model of the children's density: one Gaussian blob per anchor (per-row width sigma_j = the robust
             scale of the children's offsets from their parent, median |offset| / 0.6745), with the exact half-period
             images on the circular centroid rows (P-1: y and z repeat every half cell, 1 latent unit). Its exact
             conditionals p(x_j | x_<j) in the flow's order (one block, identity order) at conditioning points drawn
             from the held-out children, fitted on a grid by KL as the toys are (toy_floor.py): the floor of a
             one-block flow with an unlimited conditioner on this model.

Split: 20% of anchors (with all their children) held out, seed 0. CPU only.

    CUDA_VISIBLE_DEVICES=-1 python analysis/spline_floor/crystal_rows.py marginals LAT.pt OUT.jsonl [--rows 0,1]
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
from scipy.signal import find_peaks, peak_widths

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
sys.path.insert(0, HERE)
from spline1d import fit, fit_samples, standard_inits, log_q_fast  # noqa: E402

torch.set_default_dtype(torch.float64)
G = 8192
DX = 2.0 / G
XG = -1 + DX * (torch.arange(G) + 0.5)
BINS = [8, 12, 16, 24, 32, 48, 64]


def load(path):
    d = torch.load(path, weights_only=False)
    L = d['latents'].double()
    kind = d['kind']
    parent = d['parent'].clone()
    n_anchor = int((kind == 0).sum())
    assert bool((kind[:n_anchor] == 0).all())
    parent[kind == 0] = torch.arange(n_anchor)
    g = torch.Generator().manual_seed(0)
    test_anchor = torch.zeros(n_anchor, dtype=torch.bool)
    test_anchor[torch.randperm(n_anchor, generator=g)[: n_anchor // 5]] = True
    test = test_anchor[parent]
    return d, L, kind, parent, test


def kde_grid(x, h, circular):
    """Gaussian KDE of samples x [n] on the grid: wrapped (circular) or reflected at +-1 (bounded)."""
    hist = torch.histc(x, bins=G, min=-1.0, max=1.0)
    m = int(math.ceil(6 * h / DX))
    k = torch.exp(-0.5 * ((torch.arange(-m, m + 1) * DX) / h) ** 2)
    k = k / k.sum()
    if circular:
        pad = torch.cat([hist[-m:], hist, hist[:m]]) if m < G else hist.repeat(3)
    else:
        pad = torch.cat([hist[:m].flip(0), hist, hist[-m:].flip(0)])
    p = torch.nn.functional.conv1d(pad.view(1, 1, -1), k.view(1, 1, -1)).view(-1)[:G]
    p = p.clamp_min(1e-300)
    return p / (p.sum() * DX)


def kde_cv(x_tr, x_te, circular):
    best = None
    for h in (0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064):
        p = kde_grid(x_tr, h, circular)
        idx = ((x_te + 1) / DX).long().clamp(0, G - 1)
        ll = float(torch.log(p[idx].clamp_min(1e-12)).mean())
        if best is None or ll > best[1]:
            best = (h, ll, p)
    return best


def modes_of(p, circular):
    """Peaks of a grid density: prominence >= 25% of their own height, height >= 1% of the max. Returns the count
    and each peak's width sigma (FWHM / 2.355, latent units) and mass share (between its half-prominence bases)."""
    a = p.numpy()
    if circular:   # roll so the grid starts at the minimum: no peak straddles the seam
        s = int(np.argmin(a))
        a = np.roll(a, -s)
    pk, pr = find_peaks(a, prominence=0)
    keep = (pr['prominences'] >= 0.25 * a[pk]) & (a[pk] >= 0.01 * a.max())
    pk = pk[keep]
    if len(pk) == 0:
        return 0, [], []
    w = peak_widths(a, pk, rel_height=0.5)
    sig = (w[0] * DX / 2.355).tolist()
    mass = [float(a[int(l):int(r) + 1].sum() * DX) for l, r in zip(w[2], w[3])]
    return len(pk), sig, mass


def done_keys(path, fields):
    if not os.path.exists(path):
        return set()
    return {tuple(json.loads(l)[f] for f in fields) for l in open(path)}


def fit_row(x_tr, x_te, circular, K, hm, p_init):
    inits = standard_inits(XG, p_init, DX, K, hm, circular)
    r = fit_samples(x_tr, K, circular, hm, 2.0, inits, lbfgs_iter=1000)
    with torch.no_grad():
        te = -float(log_q_fast(x_te, r['theta'], K, circular, hm, 2.0).mean())
    return r['kl'], te, r['best_init'], r['per_init'].get('uniform')


def cmd_marginals(args, d, L, kind, parent, test):
    circ = d['circular']
    rows = range(12) if not args.rows else [int(r) for r in args.rows.split(',')]
    done = done_keys(args.out, ('row', 'set', 'bins', 'h_min'))
    for j in rows:
        for set_name, sel in (('anchors', kind == 0), ('children', kind == 1)):
            if all((j, set_name, K, hm) in done for K in (8, 16, 32, 64) for hm in ([1e-7, 1e-3] if K == 32 else [1e-7])):
                continue
            x_tr, x_te = L[sel & ~test, j], L[sel & test, j]
            x_tr = x_tr[torch.randperm(x_tr.shape[0], generator=torch.Generator().manual_seed(1))[:args.cap]]
            h, ll, p = kde_cv(x_tr, x_te, circ[j])
            n_modes, sig, mass = modes_of(kde_grid(torch.cat([x_tr, x_te]), h, circ[j]), circ[j])
            base = dict(row=j, set=set_name, kind='c' if circ[j] else 'b', n_train=int(x_tr.shape[0]),
                        n_test=int(x_te.shape[0]), kde_h=h, kde_test_nll=-ll, n_modes=n_modes,
                        sig_min=min(sig) if sig else None, sigmas=sig, masses=mass,
                        support=[float(x_tr.min()), float(x_tr.max())])
            for K in [8, 16, 32, 64]:
                for hm in ([1e-7, 1e-3] if K == 32 else [1e-7]):
                    if (j, set_name, K, hm) in done:
                        continue
                    t0 = time.time()
                    tr, te, bi, uni = fit_row(x_tr, x_te, circ[j], K, hm, p)
                    rec = dict(base, bins=K, h_min=hm, train_nll=tr, test_nll=te, best_init=bi,
                               train_nll_uniform_init=uni, sec=time.time() - t0)
                    with open(args.out, 'a') as f:
                        f.write(json.dumps(rec) + '\n')
                    print('marg', j, set_name, K, hm, f'modes {n_modes} sig_min {base["sig_min"]}',
                          f'train {tr:.4f} test {te:.4f} kde {-ll:.4f}', f'{rec["sec"]:.1f}s', flush=True)


def cmd_binned(args, d, L, kind, parent, test):
    circ = d['circular']
    ch = kind == 1
    X = L[ch]
    T = test[ch]
    jobs = []
    q5 = torch.quantile(X[:, 0], torch.linspace(0, 1, 6))
    for j in range(1, 12):
        jobs.append((j, 'row0_q5', [((X[:, 0] >= q5[b]) & (X[:, 0] <= q5[b + 1])) for b in range(5)]))
    q3a = torch.quantile(X[:, 0], torch.linspace(0, 1, 4))
    q3b = torch.quantile(X[:, 1], torch.linspace(0, 1, 4))
    for j in range(2, 12):
        cells = [((X[:, 0] >= q3a[a]) & (X[:, 0] <= q3a[a + 1]) & (X[:, 1] >= q3b[b]) & (X[:, 1] <= q3b[b + 1]))
                 for a in range(3) for b in range(3)]
        jobs.append((j, 'row01_q3x3', cells))
    if args.rows:
        keep = {int(r) for r in args.rows.split(',')}
        jobs = [jb for jb in jobs if jb[0] in keep]
    if args.scheme:
        jobs = [jb for jb in jobs if jb[1] == args.scheme]
    for j, scheme, cells in jobs:
        for ci, m in enumerate(cells):
            x_tr, x_te = X[m & ~T, j], X[m & T, j]
            if x_te.shape[0] < 50:
                continue
            h, ll, p = kde_cv(x_tr, x_te, circ[j])
            n_modes, sig, mass = modes_of(kde_grid(torch.cat([x_tr, x_te]), h, circ[j]), circ[j])
            for K in [int(b) for b in args.bins.split(',')]:
                t0 = time.time()
                tr, te, bi, uni = fit_row(x_tr, x_te, circ[j], K, 1e-7, p)
                rec = dict(row=j, scheme=scheme, cell=ci, share=float(m.double().mean()), n_train=int(x_tr.shape[0]),
                           n_test=int(x_te.shape[0]), kde_h=h, kde_test_nll=-ll, n_modes=n_modes,
                           sig_min=min(sig) if sig else None, bins=K, h_min=1e-7, train_nll=tr, test_nll=te,
                           best_init=bi, sec=time.time() - t0)
                with open(args.out, 'a') as f:
                    f.write(json.dumps(rec) + '\n')
                print('bin', j, scheme, ci, K, f'modes {n_modes} train {tr:.4f} test {te:.4f}', f'{rec["sec"]:.1f}s',
                      flush=True)


def mixture_parts(d, L, kind, parent):
    """Anchor centres with their half-period images on circular centroid rows 7, 8, and per-row widths."""
    circ = torch.tensor(d['circular'])
    A = L[kind == 0]
    C = L[kind == 1]
    off = C - A[parent[kind == 1]]
    off = torch.where(circ, torch.remainder(off + 1, 2) - 1, off)
    half = torch.tensor([j in (7, 8) for j in range(12)])
    # the centroid rows' children sit at a half-period image of their parent: fold the offset by 1 latent unit
    off = torch.where(half, torch.remainder(off + 0.5, 1.0) - 0.5, off)
    sig = off.abs().median(0).values / 0.6745
    imgs = [A]
    for dy, dz in ((1, 0), (0, 1), (1, 1)):
        B = A.clone()
        B[:, 7] = torch.remainder(B[:, 7] + dy + 1, 2) - 1
        B[:, 8] = torch.remainder(B[:, 8] + dz + 1, 2) - 1
        imgs.append(B)
    return torch.cat(imgs), sig, circ


def mixture_conditional(cen, sig, circ, j, xc):
    """Grid density of row j given rows < j = xc[:j] under the anchor-blob model, and the components' weights."""
    lw = torch.zeros(cen.shape[0])
    for i in range(j):
        dd = xc[i] - cen[:, i]
        if circ[i]:
            dd = torch.remainder(dd + 1, 2) - 1
        lw += -0.5 * (dd / sig[i]) ** 2
    w = torch.softmax(lw, 0)
    keep = w > 1e-10
    w, c = w[keep], cen[keep, j]
    dd = XG[:, None] - c[None, :]
    if circ[j]:
        dd = torch.remainder(dd + 1, 2) - 1
    lp = torch.logsumexp(torch.log(w)[None, :] - 0.5 * (dd / sig[j]) ** 2, -1)
    p = torch.exp(lp - lp.max())
    return p / (p.sum() * DX), w


def cmd_mixture(args, d, L, kind, parent, test):
    cen, sig, circ = mixture_parts(d, L, kind, parent)
    print('per-row blob width sigma_j (latent units):', [round(float(s), 5) for s in sig], flush=True)
    sig = sig * args.sig_scale
    C = L[(kind == 1) & test]
    g = torch.Generator().manual_seed(7)
    pts = C[torch.randperm(C.shape[0], generator=g)[: args.n_cond]]
    rows = range(12) if not args.rows else [int(r) for r in args.rows.split(',')]
    done = done_keys(args.out, ('row', 'cond', 'bins', 'h_min'))
    for j in rows:
        for ci in range(1 if j == 0 else args.n_cond):
            p, w = mixture_conditional(cen, sig, circ, j, pts[ci])
            ess = float(1.0 / (w ** 2).sum())
            n_modes, sg, mass = modes_of(p, bool(circ[j]))
            for K in [int(b) for b in args.bins.split(',')]:
                for hm in ([1e-7, 1e-3] if K == 32 else [1e-7]):
                    if (j, ci if j else -1, K, hm) in done:
                        continue
                    t0 = time.time()
                    r = fit(XG, p, DX, K, bool(circ[j]), hm, 2.0, standard_inits(XG, p, DX, K, hm, bool(circ[j])))
                    rec = dict(row=j, cond=ci if j else -1, kind='c' if circ[j] else 'b', sig_scale=args.sig_scale,
                               sigma_row=float(sig[j]), ess=ess, n_modes=n_modes, mode_sigmas=sg, mode_masses=mass,
                               bins=K, h_min=hm, kl=r['kl'], kl_uniform_init=r['per_init'].get('uniform'),
                               best_init=r['best_init'], grad=r['grad'], sec=time.time() - t0)
                    with open(args.out, 'a') as f:
                        f.write(json.dumps(rec) + '\n')
                    print('mix', j, ci, K, hm, f'ess {ess:.1f} modes {n_modes} KL {r["kl"]:.5f}',
                          f'uniform-init {rec["kl_uniform_init"]:.5f}', f'{rec["sec"]:.1f}s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['marginals', 'binned', 'mixture'])
    ap.add_argument('latents')
    ap.add_argument('out')
    ap.add_argument('--rows', default='')
    ap.add_argument('--cap', type=int, default=16000)
    ap.add_argument('--n_cond', type=int, default=2)
    ap.add_argument('--bins', default='8,16,32,64')
    ap.add_argument('--sig_scale', type=float, default=1.0)
    ap.add_argument('--scheme', default='')
    args = ap.parse_args()
    torch.set_num_threads(2)
    d, L, kind, parent, test = load(args.latents)
    dict(marginals=cmd_marginals, binned=cmd_binned, mixture=cmd_mixture)[args.cmd](args, d, L, kind, parent, test)


if __name__ == '__main__':
    main()
