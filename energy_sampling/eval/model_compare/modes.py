"""Modes of the acr_nov25 landscapes and how each sampler treats them (no crystal built or scored).

A MODE is a search minimum: each prior state carries the minimum its descent ended in (basin_group, MXtalTools
crystal_search.basin_set: group_id), a state and its C2 image in the same group. A model's minimum is represented by
its lowest prior state. Minima of different models are the same mode when their C2-folded glued FD distance
(fd_knn.knn_graph_folded) is below LINK_A, joined transitively over cross-model links only (a model's own minima are
never merged with each other directly).

Per mode and model:
  landscape   the mode's energy under the model: kT (300 K) above the model's lowest minimum, its lowest member minimum;
              absent when the model's search has no minimum linked to the mode (within its 10 kT band)
  density     the model's exact density at the mode (acr_sweep's L_j, against the common reference measure), its
              highest over the mode's member minima, as a percentile of L_j over the model's own draws
  draw share  the share of the model's draws whose nearest minimum (C2-folded FD) belongs to the mode and lies within
              DRAW_A of the draw

usage: python eval/model_compare/modes.py build [--e_max 10] [--device cuda]    (OUT/modes_<which>.npz, tables)
       python eval/model_compare/modes.py figs [--e_show 3]                     (OUT/figs_<which>_c2/modes*.png)
       python eval/model_compare/modes.py compare                               (marginal and NN-distance histograms)"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1]), 'C:/Users/mikem/Projects/mxt_gfn/gfn_diffusion']
import numpy as np
import torch

import acr_sweep as S
import fd_knn

LINK_A = 0.5         # A: two models' minima closer than this (C2-folded) are one mode
DRAW_A = 1.0         # A: a draw farther than this from every minimum is attributed to no mode
BASINS = S.BAND_OUT + '/basins_{m}.npz'


def minima(m, radius, ef, e_max):
    """model m's minima within e_max kT of its lowest, held-out descent groups included (the search found them; the
    sampler never trained on them): (group ids, [n] kT above lowest, [n, 12] params, [n] hand, chart rows, [n] held)"""
    v = np.load(S.PRIOR_VIZ.format(m=m))
    b = np.load(BASINS.format(m=m))
    good = v['ok'] & (b['basin_group'] >= 0)
    e, grp = v['e'], b['basin_group']
    idx = np.flatnonzero(good)
    order = idx[np.lexsort((e[idx], grp[idx]))]
    first = np.ones(len(order), dtype=bool)
    first[1:] = grp[order][1:] != grp[order][:-1]
    rep = order[first]                                   # the lowest state of each group
    erel = (e[rep] - e[rep].min()) / S.KT
    rep, erel = rep[erel <= e_max], erel[erel <= e_max]
    p, h = S.to_params(ef, torch.as_tensor(v['s'][rep]).float(), radius)
    return grp[rep], erel, p.numpy(), h.numpy(), v['s'][rep], S.prior_split(v)[rep] == 1


def union_find(n, a, b):
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, j in zip(a, b):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    return np.array([find(i) for i in range(n)])


def cmd_build(a):
    dev = a.device
    torch.set_num_threads(4)
    if dev == 'cuda':
        torch.cuda.set_per_process_memory_fraction(0.4)
    pool = np.load(Path(S.OUT) / f'pool_{a.which}.npz')
    models = list(pool['models'])
    nm = len(models)
    ef = S.energy_function(dev)
    rows = {m: S.molecule_row(m) for m in models}
    radius = {m: float(rows[m].radius.reshape(-1)[0]) for m in models}
    # 1. every model's minima
    owner, grp, erel, P, H, s_src, held = [], [], [], [], [], [], []
    for i, m in enumerate(models):
        g, e, p, h, s, hd = minima(m, radius[m], ef, a.e_max)
        owner.append(np.full(len(g), i)), grp.append(g), erel.append(e), P.append(p), H.append(h), s_src.append(s)
        held.append(hd)
        print(f'{m}: {len(g)} minima (descent groups, each image its own) within {a.e_max} kT, {int(hd.sum())} held '
              f'out of training', flush=True)
    owner, grp, erel, held = np.concatenate(owner), np.concatenate(grp), np.concatenate(erel), np.concatenate(held)
    P, H, s_src = np.concatenate(P), np.concatenate(H), np.concatenate(s_src)
    n = len(owner)
    # 2. cross-model links in the C2-folded FD distance
    t0 = time.time()
    gi, gd, npairs = fd_knn.knn_graph_folded(P, H, S.SG, S.RG, fd_knn.C2_ACRIDINE, k=20, candidates=64, device=dev)
    src = np.repeat(np.arange(n), gi.shape[1])
    dst, dd = gi.reshape(-1), gd.reshape(-1)
    ok = (dst >= 0) & np.isfinite(dd) & (dd < LINK_A) & (owner[src] != owner[np.maximum(dst, 0)])
    mode = union_find(n, src[ok], dst[ok])
    _, mode = np.unique(mode, return_inverse=True)
    nmode = mode.max() + 1
    print(f'minima graph: {npairs:,} exact pairs, {time.time() - t0:.0f} s; {int(ok.sum())} cross-model links under '
          f'{LINK_A} A; {nmode} modes from {n} minima', flush=True)
    # per mode and model: the lowest member minimum's energy (NaN: absent)
    E = np.full((nmode, nm), np.nan)
    trained = np.zeros((nmode, nm), dtype=bool)     # some member minimum of the model in training (either image)
    for k in range(n):
        if np.isnan(E[mode[k], owner[k]]) or erel[k] < E[mode[k], owner[k]]:
            E[mode[k], owner[k]] = erel[k]
        trained[mode[k], owner[k]] |= not held[k]
    # 3. every model's exact density at every minimum, as a percentile of its density over its own draws
    L = np.full((n, nm), -np.inf)
    for j, m in enumerate(models):
        okc, s_j, lr = S.to_chart(ef, torch.as_tensor(P), torch.as_tensor(H), radius[m])
        gfn, _, _ = S.load_policy(m, dev, a.which)
        lq = S.log_q(gfn, ef, rows[m], s_j[okc], dev)
        del gfn
        torch.cuda.empty_cache()
        L[okc.numpy(), j] = (lq - lr[okc]).numpy()
    # the C2 image of each minimum is the same crystal: its density counts too (the sampler draws either)
    Pi, Hi = fd_knn.images(P, H, fd_knn.C2_ACRIDINE)
    Li = np.full((n, nm), -np.inf)
    for j, m in enumerate(models):
        # an image is a different chart point: canonicalise it first (the chart map alone needs canonical input)
        from mxtaltools.crystal_fd.metric import canonical
        fc = ef.fd_coordinates_for(S.SG, radius[m])
        r = fc.from_params(torch.as_tensor(Pi), torch.as_tensor(Hi))
        okc = r.ok
        s_j = torch.zeros(n, ef.data_ndim)
        s_j[okc] = ef.fd_layout.pack(S.SG, r.s[okc].float())
        lr = torch.zeros(n, dtype=torch.float64)
        lr[okc] = fc.to_params(r.s[okc].double())[2].double()
        gfn, _, _ = S.load_policy(m, dev, a.which)
        lq = S.log_q(gfn, ef, rows[m], s_j[okc], dev)
        del gfn
        torch.cuda.empty_cache()
        Li[okc.numpy(), j] = (lq - lr[okc]).numpy()
    Lmax = np.maximum(L, Li)
    D = [np.flatnonzero((pool['src'] == j) & (pool['kind'] == S.KIND_DRAW)) for j in range(nm)]
    pct = np.zeros((n, nm))
    for j in range(nm):
        ref = np.sort(pool['L'][D[j], j])
        pct[:, j] = 100 * np.searchsorted(ref, Lmax[:, j]) / len(ref)
    P_mode = np.full((nmode, nm), np.nan)
    for k in range(n):
        P_mode[mode[k]] = np.fmax(P_mode[mode[k]], pct[k])
    # 4. draws -> nearest minimum (C2-folded), its mode when within DRAW_A
    share = np.zeros((nmode, nm))
    attributed = np.zeros(nm)
    for j in range(nm):
        q = D[j]
        i1, d1 = fd_knn.knn(pool['params'][q], pool['hand'][q], P, H, S.SG, S.RG, k=1, candidates=32, device=dev)
        qi, qh = fd_knn.images(pool['params'][q], pool['hand'][q], fd_knn.C2_ACRIDINE)
        i2, d2 = fd_knn.knn(qi, qh, P, H, S.SG, S.RG, k=1, candidates=32, device=dev)
        near = np.where(d1[:, 0] <= d2[:, 0], i1[:, 0], i2[:, 0])
        dmin = np.minimum(d1[:, 0], d2[:, 0])
        inside = dmin < DRAW_A
        attributed[j] = inside.mean()
        np.add.at(share[:, j], mode[near[inside]], 1.0 / len(q))
        print(f'{m if False else models[j]} draws: {inside.mean():.1%} within {DRAW_A} A of a minimum; median nearest '
              f'{np.median(dmin):.2f} A', flush=True)
    # landmarks: which mode holds each known form
    form, lsrc, LP, LH = S.landmark_set(models)
    li1, ld1 = fd_knn.brute(LP, LH, P, H, S.SG, S.RG, k=1, device=dev)
    lpi, lph = fd_knn.images(LP, LH, fd_knn.C2_ACRIDINE)
    li2, ld2 = fd_knn.brute(lpi, lph, P, H, S.SG, S.RG, k=1, device=dev)
    lnear = np.where(ld1[:, 0] <= ld2[:, 0], li1[:, 0], li2[:, 0])
    ld = np.minimum(ld1[:, 0], ld2[:, 0])
    landmarks = [dict(form=form[r], source=('experimental' if lsrc[r] < 0 else models[lsrc[r]]),
                      mode=int(mode[lnear[r]]), distance=float(ld[r])) for r in range(len(LP))]
    np.savez(Path(S.OUT) / f'modes_{a.which}.npz', owner=owner, group=grp, erel=erel, params=P, hand=H, s_src=s_src,
             mode=mode, E=E, P_mode=P_mode, held=held, trained=trained, share=share, attributed=attributed, L=L, Li=Li, pct=pct,
             models=np.array(models))
    (Path(S.OUT) / f'modes_{a.which}_landmarks.json').write_text(json.dumps(landmarks, indent=1))
    summarize(a.which)


def summarize(which):
    z = np.load(Path(S.OUT) / f'modes_{which}.npz')
    models = list(z['models'])
    labels = [S.LABELS[m] for m in models]
    nm = len(models)
    E, P_mode, share = z['E'], z['P_mode'], z['share']
    lm = json.loads((Path(S.OUT) / f'modes_{which}_landmarks.json').read_text())
    print(f'\nModes ({len(E)} from {len(z["owner"])} minima; linked across models under {LINK_A} A, C2-folded FD)')
    present = ~np.isnan(E)
    table = []
    for t in (1, 2, 3, 10):
        row = [int((E[:, i] <= t).sum()) for i in range(nm)]
        table.append(row)
    S.table('Minima (modes) per model by energy band', 'Count of modes whose lowest member minimum under the column '
            'model is within the row band of that model\'s lowest minimum (kT, 300 K).',
            [f'<= {t} kT' for t in (1, 2, 3, 10)], labels, table, fmt='{:8.0f}')
    # agreement of the landscapes: of the modes low (<= 2 kT) under row model, how many each column model has at all,
    # and how many it has low
    has = np.zeros((nm, nm)); low = np.zeros((nm, nm))
    for i in range(nm):
        sel = E[:, i] <= 2
        has[i] = [present[sel, j].mean() for j in range(nm)]
        low[i] = [(E[sel, j] <= 2).mean() for j in range(nm)]
    S.table('Landscape agreement: of the modes within 2 kT under the row model, the share the column model\'s search '
            'found (within its 10 kT band)', 'A minimum is found when one of the column model\'s minima lies within '
            f'{LINK_A} A (C2-folded FD), joined transitively.', labels, labels, has)
    S.table('... and the share the column model also puts within 2 kT', '', labels, labels, low)
    # sampler side: of the modes low under the row model, the share each column sampler abandons (its density there
    # below the 1st percentile of its own draws)
    ab = np.zeros((nm, nm))
    for i in range(nm):
        sel = E[:, i] <= 2
        ab[i] = [(P_mode[sel, j] < 1).mean() for j in range(nm)]
    S.table('Sampler neglect: of the modes within 2 kT under the row model, the share the column SAMPLER abandons',
            'Abandoned: the sampler\'s exact density at the mode (best member minimum or its C2 image) below the 1st '
            'percentile of its density over its own draws. Diagonal: a sampler on its own landscape\'s low modes.',
            labels, labels, ab)
    S.table('Draw share in the low modes', f'Share of each sampler\'s draws whose nearest minimum (within {DRAW_A} A) '
            'belongs to a mode within 2 kT under the row model; last row: draws within 1 A of any minimum.',
            labels + ['any minimum'], labels,
            [[share[E[:, i] <= 2, j].sum() for j in range(nm)] for i in range(nm)] + [list(z['attributed'])])
    tr = z['trained']
    present = ~np.isnan(E)
    S.table('Held out of each sampler\'s training: modes of its own landscape with no member minimum in training',
            'Count of modes within the band under the column model whose every member minimum of that model (both C2 '
            'images) is in a held-out descent group; then the column sampler\'s mean density percentile on them.',
            [f'<= {t} kT held out' for t in (1, 2, 3)] + [f'<= {t} kT: own density percentile' for t in (1, 2, 3)],
            labels, [[int(((E[:, j] <= t) & ~tr[:, j]).sum()) for j in range(nm)] for t in (1, 2, 3)]
            + [[float(np.nanmean(P_mode[(E[:, j] <= t) & ~tr[:, j], j])) if ((E[:, j] <= t) & ~tr[:, j]).any()
                else np.nan for j in range(nm)] for t in (1, 2, 3)])
    for r in lm:
        print(f"  {r['form']} ({r['source']}): mode {r['mode']} at {r['distance']:.3f} A; energies (kT) "
              + ', '.join(f'{labels[j]} {E[r["mode"], j]:.2f}' for j in range(nm))
              + '; density percentile ' + ', '.join(f'{P_mode[r["mode"], j]:.0f}' for j in range(nm)))


def cmd_summary(a):
    summarize(a.which)


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': S.MUTED, 'axes.labelcolor': S.INK, 'xtick.color': S.MUTED,
                         'ytick.color': S.MUTED, 'axes.spines.top': False, 'axes.spines.right': False,
                         'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb', 'legend.frameon': False})
    return plt


def cmd_modefigs(a):
    """heatmap of the low modes: per mode (rows, by best energy over the models) the energy under each model and each
    sampler's density percentile there"""
    plt = _plt()
    z = np.load(Path(S.OUT) / f'modes_{a.which}.npz')
    models = list(z['models'])
    labels = [S.LABELS[m] for m in models]
    nm = len(models)
    E, Pm, share = z['E'], z['P_mode'], z['share']
    lm = json.loads((Path(S.OUT) / f'modes_{a.which}_landmarks.json').read_text())
    best = np.nanmin(E, 1)
    rows = np.flatnonzero(best <= a.e_show)
    rows = rows[np.argsort(best[rows])]
    tags = {}
    for r in lm:
        if r['source'] == 'experimental':
            tags[r['mode']] = r['form']
    h = max(4, 0.16 * len(rows) + 1.5)
    fig, axes = plt.subplots(1, 3, figsize=(15, h), gridspec_kw={'width_ratios': [1, 1, 1]}, sharey=True)
    import matplotlib
    for ax, M, title, cmap, vmin, vmax, lab in (
            (axes[0], E[rows], 'landscape: kT above the model\'s lowest minimum (blank: not found)', 'viridis_r', 0,
             10, 'kT'),
            (axes[1], Pm[rows], 'sampler: exact density at the mode, percentile of its own draws', 'magma', 0, 100,
             'percentile'),
            (axes[2], 100 * share[rows], 'sampler: share of its draws whose nearest minimum is in the mode (%)',
             'Blues', 0, max(0.5, float(np.nanpercentile(100 * share[rows], 99))), '% of draws')):
        cmap = matplotlib.colormaps[cmap].copy()
        cmap.set_bad('white')
        im = ax.imshow(np.ma.masked_invalid(M), aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax,
                       interpolation='nearest')
        ax.set_xticks(range(nm), labels, rotation=30, ha='right')
        ax.set_title(title, loc='left', fontsize=9, color=S.INK)
        fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02).set_label(lab)
    axes[0].set_yticks(range(len(rows)), [f'mode {k}' + (f'  {tags[k]}' if k in tags else '') for k in rows],
                       fontsize=6 if len(rows) > 60 else 8)
    fig.suptitle(f'The low modes of the five landscapes and how each sampler treats them ({len(rows)} modes with a '
                 f'minimum within {a.e_show} kT under some model; {a.which})', x=0.01, ha='left', color=S.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = Path(S.OUT) / f'figs_{a.which}_c2' / f'modes_{a.e_show}kT.png'
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=120)
    print(out)


def cmd_angles(a):
    """three more comparisons: (1) overlap as a function of resolution, from compare's nearest-neighbour distances;
    (2) mode occupancy as a discrete distribution: each draw assigned to its nearest minimum's mode (C2-folded FD,
    within DRAW_A, else 'none'), Jensen-Shannon between the samplers with a split-half noise floor, and the effective
    number of modes exp(H); (3) whether the exact densities rank states alike: Spearman of L_i and L_j over the pooled
    draws of all five"""
    from scipy.stats import spearmanr
    plt = _plt()
    torch.set_num_threads(4)
    if a.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(0.4)
    z = np.load(Path(S.OUT) / f'pool_{a.which}.npz')
    mz = np.load(Path(S.OUT) / f'modes_{a.which}.npz')
    models = list(z['models'])
    labels = [S.LABELS[m] for m in models]
    nm = len(models)
    out_dir = Path(S.OUT) / f'figs_{a.which}_c2'
    res = {}
    # 1. overlap vs resolution: share of row draws with a column draw within r, over the share with an own draw within r
    NN = np.load(out_dir / 'nn_draws.npy')
    rs = np.logspace(-1.3, 0.5, 40)
    fig, axes = plt.subplots(1, nm, figsize=(18, 3.6), sharey=True)
    for i, ax in enumerate(axes):
        own = np.array([(NN[i, i] < r).mean() for r in rs])
        for j in range(nm):
            cov = np.array([(NN[i, j] < r).mean() for r in rs])
            ax.plot(rs, cov, color=S.COL[j], lw=2.2 if i == j else 1.2, label=labels[j])
        ax.set_xscale('log')
        ax.set_xlabel('resolution r (A, C2-folded FD)')
        ax.set_title(f'{labels[i]} draws with a column draw within r', loc='left', fontsize=9, color=S.COL[i])
    axes[0].set_ylabel('share of draws')
    axes[-1].legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    fig.suptitle(f'Overlap at a resolution: how often another sampler has a draw within r of each draw ({NN.shape[2]:,} '
                 f'draws each, the own-draws curve the reference; {a.which})', x=0.01, ha='left', color=S.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out_dir / 'overlap_vs_resolution.png', dpi=120)
    res['overlap_at'] = {f'{r:g}': [[float((NN[i, j] < r).mean()) for j in range(nm)] for i in range(nm)]
                         for r in (0.25, 0.5, 1.0)}
    for r in (0.25, 0.5, 1.0):
        S.table(f'Share of row draws with a column draw within {r} A (C2-folded FD)',
                f'{NN.shape[2]:,} draws per model, equal sets; the diagonal (own draws, self excluded) is the '
                'reference.', labels, labels, res['overlap_at'][f'{r:g}'])
    # 2. mode occupancy
    P, H, mode = mz['params'], mz['hand'], mz['mode']
    nmode = int(mode.max()) + 1
    D = [np.flatnonzero((z['src'] == j) & (z['kind'] == S.KIND_DRAW)) for j in range(nm)]
    assign = []
    for j in range(nm):
        q = D[j]
        i1, d1 = fd_knn.knn(z['params'][q], z['hand'][q], P, H, S.SG, S.RG, k=1, candidates=32, device=a.device)
        qi, qh = fd_knn.images(z['params'][q], z['hand'][q], fd_knn.C2_ACRIDINE)
        i2, d2 = fd_knn.knn(qi, qh, P, H, S.SG, S.RG, k=1, candidates=32, device=a.device)
        near = np.where(d1[:, 0] <= d2[:, 0], i1[:, 0], i2[:, 0])
        dmin = np.minimum(d1[:, 0], d2[:, 0])
        assign.append(np.where(dmin < DRAW_A, mode[near], nmode))   # nmode = no mode
    def dist(x):
        return np.bincount(x, minlength=nmode + 1) / len(x)
    def js(p, q):
        m = 0.5 * (p + q)
        kl = lambda u, v: np.sum(u[u > 0] * np.log(u[u > 0] / v[u > 0]))
        return 0.5 * kl(p, m) + 0.5 * kl(q, m)
    pd = [dist(x) for x in assign]
    J = np.array([[js(pd[i], pd[j]) for j in range(nm)] for i in range(nm)])
    g = np.random.default_rng(0)
    floor = []
    for x in assign:
        perm = g.permutation(len(x))
        h = len(x) // 2
        floor.append(js(dist(x[perm[:h]]), dist(x[perm[h:2 * h]])))
    # the between-model value at the same half size, so it compares with the floor
    Jh = np.zeros((nm, nm))
    for i in range(nm):
        for j in range(nm):
            pi = g.permutation(len(assign[i]))[:len(assign[i]) // 2]
            pj = g.permutation(len(assign[j]))[:len(assign[j]) // 2]
            Jh[i, j] = js(dist(assign[i][pi]), dist(assign[j][pj]))
    neff = [float(np.exp(-np.sum(p[p > 0] * np.log(p[p > 0])))) for p in pd]
    res.update(mode_js=J.tolist(), mode_js_half=Jh.tolist(), mode_js_floor=floor, n_eff_modes=neff,
               none_share=[float(p[nmode]) for p in pd])
    S.table('Jensen-Shannon divergence between the samplers\' mode occupancies (nats; ln 2 = 0.693 is disjoint)',
            f'Each draw assigned to the mode of its nearest minimum (C2-folded FD, within {DRAW_A} A, else a "none" '
            f'bin); {nmode} modes. Computed on half-size sets so the diagonal is the split-half noise floor.',
            labels, labels, [[floor[i] if i == j else Jh[i, j] for j in range(nm)] for i in range(nm)])
    S.table('Mode occupancy per sampler', 'Effective number of modes visited, exp(entropy) of the occupancy over all '
            f'{nmode} modes plus "none"; share of draws farther than {DRAW_A} A from every minimum.', labels,
            ['n_eff modes', 'share none'], [[neff[i], pd[i][nmode]] for i in range(nm)])
    # 3. do the densities rank states alike
    allD = np.concatenate(D)
    L = z['L'][allD]
    rho = np.array([[spearmanr(L[:, i], L[:, j]).correlation for j in range(nm)] for i in range(nm)])
    res['spearman_L'] = rho.tolist()
    S.table('Rank agreement of the exact densities: Spearman of L_row and L_col over all draws pooled',
            f'{len(allD):,} draws of the five samplers, each scored by every model (L against the common reference '
            'measure). 1: the two samplers order these states identically.', labels, labels, rho)
    (Path(S.OUT) / f'angles_{a.which}.json').write_text(json.dumps(res, indent=1))
    print(out_dir / 'overlap_vs_resolution.png')


def cmd_compare(a):
    """per chart row marginal histograms of the draws (and the pooled prior), and nearest-neighbour distance
    histograms (C2-folded glued FD) between the models' draws"""
    plt = _plt()
    torch.set_num_threads(4)
    if a.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(0.4)
    z = np.load(Path(S.OUT) / f'pool_{a.which}.npz')
    models = list(z['models'])
    labels = [S.LABELS[m] for m in models]
    nm = len(models)
    out_dir = Path(S.OUT) / f'figs_{a.which}_c2'
    out_dir.mkdir(exist_ok=True)
    s, ok = z['s_ref'], z['ok_ref']
    D = [np.flatnonzero((z['src'] == i) & (z['kind'] == S.KIND_DRAW) & ok) for i in range(nm)]
    A = np.flatnonzero((z['kind'] == S.KIND_ANCHOR) & (z['split'] == 0) & ok)
    wrap = S.wrap_mask()
    # 1. marginals
    fig, axes = plt.subplots(2, 5, figsize=(16, 5.6), sharex=True)
    bins = np.linspace(-1, 1, 61)
    for k, ax in enumerate(axes.flat):
        if len(A):
            h, _ = np.histogram(s[A, k], bins=bins, density=True)
            ax.fill_between(bins[:-1], h, step='post', color=S.GRID, label='prior states (all five)')
        for i in range(nm):
            h, _ = np.histogram(s[D[i], k], bins=bins, density=True)
            ax.stairs(h, bins, color=S.COL[i], lw=1.2, label=labels[i])
        ax.set_title(S.ROWS[k] + (' (circle)' if wrap[k] else ''), loc='left', fontsize=9, color=S.INK)
    axes[0, 4].legend(fontsize=7, loc='upper right')
    for ax in axes[1]:
        ax.set_xlabel('chart coordinate (reference chart)')
    fig.suptitle(f'1-D marginals of each sampler\'s draws ({len(D[0]):,} per model) against the pooled prior states '
                 f'({len(A):,}); {a.which}', x=0.01, ha='left', color=S.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_dir / 'marginals.png', dpi=120)
    # 2. nearest-neighbour distances between the samplers' draws
    n = a.nn_draws
    sub = [d[np.random.default_rng(3).permutation(len(d))[:n]] for d in D]
    NN = np.zeros((nm, nm, n))
    for i in range(nm):
        qp, qh = z['params'][sub[i]], z['hand'][sub[i]]
        qi, qhi = fd_knn.images(qp, qh, fd_knn.C2_ACRIDINE)
        for j in range(nm):
            dp, dh = z['params'][sub[j]], z['hand'][sub[j]]
            _, d1 = fd_knn.knn(qp, qh, dp, dh, S.SG, S.RG, k=1, candidates=32, device=a.device, exclude_self=(i == j))
            _, d2 = fd_knn.knn(qi, qhi, dp, dh, S.SG, S.RG, k=1, candidates=32, device=a.device)
            if i == j:   # a draw's own C2 image is the same crystal, not a neighbour
                d2 = np.where(d2 < 1e-6, np.inf, d2)
            NN[i, j] = np.minimum(d1[:, 0], d2[:, 0])
        print(f'{models[i]}: median NN distance to ' + ', '.join(f'{models[j]} {np.median(NN[i, j]):.2f}'
                                                                 for j in range(nm)) + ' A', flush=True)
    np.save(out_dir / 'nn_draws.npy', NN)
    fig, axes = plt.subplots(1, nm, figsize=(18, 3.8), sharey=True)
    bins = np.logspace(-2, 1, 61)
    for i, ax in enumerate(axes):
        for j in range(nm):
            h, _ = np.histogram(NN[i, j], bins=bins, density=False)
            ax.stairs(h / n, bins, color=S.COL[j], lw=2.2 if i == j else 1.2, ls='-' if i == j else '-',
                      label=labels[j] + (' (own draws)' if i == j else ''))
        ax.set_xscale('log')
        ax.set_xlabel('nearest draw of the column model (A, C2-folded FD)')
        ax.set_title(f'from {labels[i]} draws', loc='left', fontsize=9, color=S.COL[i])
    axes[0].set_ylabel('fraction of draws')
    axes[-1].legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    fig.suptitle(f'How close each sampler\'s draws come to every sampler\'s draws: nearest-neighbour glued FD distance '
                 f'({n:,} draws each; {a.which})', x=0.01, ha='left', color=S.INK)
    fig.text(0.01, 0.01, 'Equal-size sets, so a curve right of the own-draws curve means the column sampler puts less '
             'mass near the row sampler\'s draws than the row sampler itself does.', color=S.MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(out_dir / 'nn_draws.png', dpi=120)
    print(out_dir)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--which', default='phase1_exit')
    b.add_argument('--e_max', type=float, default=10.0)
    b.add_argument('--device', default='cuda')
    s = sub.add_parser('summary')
    s.add_argument('--which', default='phase1_exit')
    f = sub.add_parser('figs')
    f.add_argument('--which', default='phase1_exit')
    f.add_argument('--e_show', type=float, default=3.0)
    c = sub.add_parser('compare')
    c.add_argument('--which', default='phase1_exit')
    c.add_argument('--nn_draws', type=int, default=2000)
    c.add_argument('--device', default='cuda')
    an = sub.add_parser('angles')
    an.add_argument('--which', default='phase1_exit')
    an.add_argument('--device', default='cuda')
    a = ap.parse_args()
    {'build': cmd_build, 'summary': cmd_summary, 'figs': cmd_modefigs, 'compare': cmd_compare, 'angles': cmd_angles}[a.cmd](a)
