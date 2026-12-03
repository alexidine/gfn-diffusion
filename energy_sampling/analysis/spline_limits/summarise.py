"""Tables and figures for the spline-limit maps (Part A) and the real-row overlay (Parts B, B', C).

    python summarise.py      # -> out/tables.txt, fig/*.png
"""
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
FIG = os.path.join(HERE, 'fig')
THR = (0.005, 0.001)
COL = {8: '#b8b8b8', 12: '#9a9a9a', 16: '#257de0', 24: '#7a5cd6', 32: '#f47230', 48: '#2a9d5c', 64: '#c2185b',
       96: '#8d6e63', 128: '#191919'}
LINES = []


def say(s=''):
    LINES.append(s)
    print(s)


def load(pattern):
    R = []
    for p in sorted(glob.glob(os.path.join(OUT, pattern))):
        R += [json.loads(l) for l in open(p)]
    return R


def kl(r):
    return r.get('kl_fine', r['kl'])


def needed(rs, thr):
    """smallest swept bin count with floor <= thr (upper bound), and whether the floors are monotone in bins."""
    rs = sorted(rs, key=lambda r: r['bins'])
    ok = [r['bins'] for r in rs if kl(r) <= thr]
    vals = [kl(r) for r in rs]
    mono = all(b <= a + 2e-4 for a, b in zip(vals, vals[1:]))
    return (ok[0] if ok else None), mono


def fmt(v):
    return '-' if v is None else (f'{v:.4f}' if v >= 0.0001 else '<1e-4')


def table(title, caption, header, rows):
    say(title)
    say(caption)
    w = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(header)]
    say('  '.join(str(h).rjust(w[i]) for i, h in enumerate(header)))
    for r in rows:
        say('  '.join(str(c).rjust(w[i]) for i, c in enumerate(r)))
    say()


def thr_lines(ax):
    for t, ls in zip(THR, ('--', ':')):
        ax.axhline(t, color='#666666', ls=ls, lw=1)
        ax.text(ax.get_xlim()[1] if False else 1.0, t, f' {t} nats', transform=ax.get_yaxis_transform(),
                va='bottom', ha='right', fontsize=7, color='#666666')


def part_a():
    R = [r for r in load('partA_w*.jsonl')]
    base = [r for r in R if r['arm'] == 'base']
    # ---------- A1 / A1n
    nmax = {}
    for mp, sig in (('A1', 0.02), ('A1n', 0.005), ('A1n', 0.0025)):
        rs = [r for r in base if r['map'] == mp and r['sigma'] == sig]
        if not rs:
            continue
        Ns = sorted({r['N'] for r in rs})
        Bs = sorted({r['bins'] for r in rs})
        cell = {(r['N'], r['bins']): kl(r) for r in rs}
        table(f'A1 count map, basin sigma {sig} (latent units; {sig / 2:g} of the interval)',
              'Floor KL(p||q) (nats per row, upper bound: best of 13 starts + LBFGS) of one bounded spline row '
              'fitted to N equal Gaussian basins; one fit per cell. spacing/sigma < ~4 means the basins overlap.',
              ['N basins', 'spacing/sigma'] + [f'{b} bins' for b in Bs],
              [[N, f'{1.8 / N / sig:.1f}'] + [fmt(cell.get((N, b))) for b in Bs] for N in Ns])
        rowsn = []
        for b in Bs:
            o = []
            for t in THR:
                ok = [N for N in Ns if cell.get((N, b), 9) <= t]
                # largest N such that every N' <= N also passes (a contiguous count)
                cont, allp = 0, True
                for N in [N for N in Ns if 1.8 / N / sig >= 4]:      # separated basins only
                    if cell.get((N, b), 9) <= t:
                        cont = N
                    else:
                        allp = False
                        break
                o.append(f'>={cont}' if allp and cont else cont)
            nmax[(sig, b)] = o
            rowsn.append([b, o[0], o[1]])
        table(f'N_max at sigma {sig}', 'Largest basin count N (of 1,2,4,...,64, separated basins only: spacing >= 4 sigma) '
              'such that every swept N up to it fits within the threshold; >=N = every separated count tested passes. '
              'Floors are upper bounds, so N_max is a lower bound.',
              ['bins', 'N_max <=0.005', 'N_max <=0.001'], rowsn)
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        for b in Bs:
            y = [max(cell.get((N, b), np.nan), 1e-5) for N in Ns]
            ax.plot(Ns, y, 'o-', color=COL[b], label=f'{b} bins', ms=3, lw=1.4)
        ax.set_xscale('log', base=2)
        ax.set_yscale('log')
        ax.set_xlabel('basins on the row (N)')
        ax.set_ylabel('floor KL (nats per row, upper bound)')
        ax.set_title(f'A1: basin count, sigma {sig} latent', fontsize=10)
        thr_lines(ax)
        ax.legend(fontsize=7, ncol=2, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, f'A1_count_sigma{sig}.png'), dpi=150)
        plt.close(fig)
    # ---------- A2
    for N in (1, 4):
        rs = [r for r in base if r['map'] == 'A2' and r['N'] == N]
        if not rs:
            continue
        sigs = sorted({r['sigma'] for r in rs}, reverse=True)
        Bs = sorted({r['bins'] for r in rs})
        cell = {(r['sigma'], r['bins']): kl(r) for r in rs}
        table(f'A2 width map, {N} basin(s)', 'Floor KL (nats per row, upper bound) vs basin sigma (latent units; '
              'fraction of the interval = sigma/2); crystal settings (width floor 1e-3 = 0.002 latent, tied 2).',
              ['sigma'] + [f'{b} bins' for b in Bs],
              [[s] + [fmt(cell.get((s, b))) for b in Bs] for s in sigs])
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        for b in Bs:
            ax.plot(sigs, [max(cell.get((s, b), np.nan), 1e-5) for s in sigs], 'o-', color=COL[b], ms=3,
                    label=f'{b} bins')
        arms = [r for r in R if r['map'] == 'A2' and r['N'] == N and r['arm'] != 'base' and r['bins'] == 32]
        mk = {'high_effort': 's', 'free_slopes': '^', 'tied8': 'v', 'minbin1e-4': 'D', 'minbin1e-5': 'P',
              'minbin1e-5_high': 'X', 'free_minbin1e-5_high': '*'}
        for a in mk:
            pts = sorted((r['sigma'], max(kl(r), 1e-5)) for r in arms if r['arm'] == a)
            if pts:
                ax.plot(*zip(*pts), mk[a], color='#f47230', mfc='none', ms=6, label=f'32 bins, {a}')
        ax.axvline(0.002, color='#999999', lw=0.8)
        ax.text(0.002, 0.98, ' width floor\n 0.002 latent', transform=ax.get_xaxis_transform(), fontsize=6,
                va='top', color='#666666')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.invert_xaxis()
        ax.set_xlabel('basin sigma (latent units)')
        ax.set_ylabel('floor KL (nats per row, upper bound)')
        ax.set_title(f'A2: basin width, {N} basin(s)', fontsize=10)
        thr_lines(ax)
        ax.legend(fontsize=6, ncol=2, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, f'A2_width_N{N}.png'), dpi=150)
        plt.close(fig)
    # arms table
    arms = [r for r in R if r['map'] == 'A2' and (r['arm'] != 'base' or r['sigma'] <= 0.005) and r['bins'] in (32, 64)]
    names = ['base', 'high_effort', 'free_slopes', 'tied8', 'minbin1e-4', 'minbin1e-5', 'minbin1e-5_high',
             'free_minbin1e-5_high']
    cell = {(r['N'], r['sigma'], r['bins'], r['arm']): r for r in arms}
    rows = []
    for N in (1, 4):
        for s in (0.005, 0.0025, 0.00125, 0.0006, 0.0003):
            for b in (32, 64):
                rows.append([N, s, b] + [fmt(kl(cell[(N, s, b, a)])) if (N, s, b, a) in cell else 'n/r'
                                         for a in names])
    table('A2 narrow-basin floor: which change removes it',
          'Floor KL (nats per row, upper bound) for narrow basins under each change; one fit per cell. base = '
          'crystal settings, 13 starts; high_effort = 29 starts, 500 Adam, LBFGS 5000 on 6; free_slopes = untied '
          'knot derivatives (high effort); tied8 = tied factor 8; minbin = bin-width floor (default 1e-3) set at '
          'runtime; fits on a grid with step <= half the smallest allowed bin, checked on an 8x finer grid.',
          ['N', 'sigma', 'bins'] + names, rows)
    # ---------- A3
    rs = [r for r in base if r['map'] == 'A3']
    if rs:
        Bs = sorted({r['bins'] for r in rs})
        cell = {(r['M'], str(r['k']), r['bins']): kl(r) for r in rs}
        rows, need = [], {}
        for M in (1, 2, 4):
            for k in ('0', '1', '2', '4', '8', 'skew', 'flat'):
                if (M, k, Bs[0]) not in cell:
                    continue
                n5, m5 = needed([r for r in rs if r['M'] == M and str(r['k']) == k], THR[0])
                n1, m1 = needed([r for r in rs if r['M'] == M and str(r['k']) == k], THR[1])
                need[(M, k)] = (n5, n1)
                rows.append([M, k] + [fmt(cell.get((M, k, b))) for b in Bs] + [n5, n1, '' if (m5 and m1) else 'non-monotone'])
        table('A3 internal-detail map', 'Floor KL (nats per row, upper bound): M big basins, each a broad Gaussian '
              '(sigma 0.02, 30% of its mass) plus k sub-basins (sigma 0.003, spacing 0.008, 70% of its mass, unequal '
              'weights); k = 0 the plain broad basin; skew = skew-normal (scale 0.02, alpha 6); flat = exp(-|x/0.03|^8). '
              'Last columns: smallest swept bin count reaching each threshold.',
              ['M', 'k'] + [f'{b}' for b in Bs] + ['bins<=0.005', 'bins<=0.001', 'note'], rows)
        rows = []
        for M in (1, 2, 4):
            for k in (1, 2, 4, 8):
                if (M, str(k)) in need and (M, '0') in need:
                    r_ = []
                    for i in range(2):
                        a, b0 = need[(M, str(k))][i], need[(M, '0')][i]
                        r_.append('-' if a is None or b0 is None else f'{(a - b0) / (M * k):.1f}')
                    rows.append([M, k, M * k] + r_)
        table('Bins per sub-basin', '(bins needed with k sub-basins - bins needed for the plain basins) / (M k), at '
              'each threshold; bin counts from the swept grid 8..128, so each value is coarse (+- one grid step).',
              ['M', 'k', 'sub-basins', 'bins/sub <=0.005', 'bins/sub <=0.001'], rows)
        fig, axs = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
        for ax, M in zip(axs, (1, 2, 4)):
            ks = [0, 1, 2, 4, 8]
            for b in Bs:
                ax.plot(ks, [max(cell.get((M, str(k), b), np.nan), 1e-5) for k in ks], 'o-', color=COL[b], ms=3,
                        label=f'{b} bins')
            ax.set_yscale('log')
            ax.set_xlabel('sub-basins per basin (k)')
            ax.set_title(f'A3: {M} big basin(s)', fontsize=10)
            thr_lines(ax)
        axs[0].set_ylabel('floor KL (nats per row, upper bound)')
        axs[-1].legend(fontsize=6, ncol=2, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, 'A3_detail.png'), dpi=150)
        plt.close(fig)
    # ---------- A4 region
    rs = [r for r in base if r['map'] in ('A4', 'A1', 'A1n', 'A2')]
    region = {}
    for b in (16, 32, 64):
        for s in (0.04, 0.02, 0.01, 0.005, 0.0025, 0.00125):
            for t in THR:
                cont = 0
                for N in [N for N in (1, 2, 4, 8, 16, 32, 64) if 1.8 / N / s >= 4]:   # separated only
                    v = [kl(r) for r in rs if r['N'] == N and r['sigma'] == s and r['bins'] == b]
                    if v and min(v) <= t:
                        cont = N
                    elif v:
                        break
                    else:
                        break
                region[(b, s, t)] = cont
    A5 = load('partA5_w*.jsonl')
    if A5:
        cell = {(r['m'], r['w'], r['bins']): kl(r) for r in A5}
        table('A5 wall pile-up', 'Floor KL (nats per row, upper bound, one fit per cell): four Gaussian basins '
              '(sigma 0.02) carrying 1 - m of the mass plus a half-Gaussian of width w (latent units) against the +1 '
              'wall carrying m; crystal settings.',
              ['wall mass m', 'w', '32 bins', '64 bins'],
              [[m, w, fmt(cell.get((m, w, 32))), fmt(cell.get((m, w, 64)))] for m in (0.03, 0.16, 0.4)
               for w in (0.002, 0.0005, 0.0001)])
    rows = [[s] + [region[(b, s, t)] for b in (16, 32, 64) for t in THR] for s in (0.04, 0.02, 0.01, 0.005, 0.0025, 0.00125)]
    table('A4 region: largest basin count handled', 'Largest separated N (spacing >= 4 sigma) in 1,2,4,8,16 (32, 64 where swept) with every count up '
          'to it within the threshold (min over repeated fits of a cell); a lower bound (floors are upper bounds).',
          ['sigma'] + [f'{b} bins {t}' for b in (16, 32, 64) for t in THR], rows)
    return region


def overlay(region):
    """Real rows on the Part A maps: (a) floor at 32 bins vs basins, with the A1 curves; (b) floor at 32 bins vs the
    narrowest basin sigma, with the A2 curves; (c) the (basins, sigma) plane with the 32- and 64-bin region edges."""
    A = [r for r in load('partA_w*.jsonl') if r['arm'] == 'base']
    FB = load('partB_fit*_w*.jsonl') + load('partC_fit*_w*.jsonl') + load('partBm_fit*_w*.jsonl')
    pts = defaultdict(dict)
    for r in FB:
        pts[r['id']][r['bins']] = r
    style = {'mipcas_scan': ('o', '#191919', 'MIPCAS energy slices (C)'),
             'mipcas_model_flat': ('s', '#257de0', "MIPCAS target model, flat (B')"),
             'mipcas_model_boltz': ('D', '#2a9d5c', "MIPCAS target model, Boltzmann (B')"),
             'mipcas_anchors': ('x', '#c2185b', 'MIPCAS anchor data KDE (B)'),
             'mipcas_children': ('1', '#8d6e63', 'MIPCAS children data KDE (B)'),
             'acridine_anchors8': ('+', '#c9a227', 'acridine anchors, 8 images, KDE (B)')}
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    # (a)
    ax = axs[0]
    for mp, sig, ls in (('A1', 0.02, '-'), ('A1n', 0.005, '--'), ('A1n', 0.0025, ':')):
        c = sorted((r['N'], kl(r)) for r in A if r['map'] == mp and r['sigma'] == sig and r['bins'] == 32
                   and 1.8 / r['N'] / sig >= 4)
        if c:
            ax.plot([x for x, _ in c], [max(y, 1e-5) for _, y in c], ls, color='#f47230', lw=1.5,
                    label=f'A1 32 bins, sigma {sig}')
    # (b)
    for N, ls in ((1, '-'), (4, '--')):
        c = sorted((r['sigma'], kl(r)) for r in A if r['map'] == 'A2' and r['N'] == N and r['bins'] == 32)
        if c:
            axs[1].plot([x for x, _ in c], [max(y, 1e-5) for _, y in c], ls, color='#f47230', lw=1.5,
                        label=f'A2 32 bins, {N} basin(s)')
    rng = np.random.default_rng(0)
    seen = set()
    for id_, d in pts.items():
        r = next(iter(d.values()))
        st = style.get(r['set'])
        if st is None or 32 not in d or not r['n_basins'] or r['sig_min'] is None:
            continue
        lab = st[2] if r['set'] not in seen else None
        seen.add(r['set'])
        y = max(kl(d[32]), 1e-5)
        jit = 1 + 0.07 * rng.standard_normal()
        axs[0].plot(r['n_basins'] * jit, y, st[0], color=st[1], mfc='none', ms=4, alpha=0.75, label=lab)
        axs[1].plot(r['sig_min'], y, st[0], color=st[1], mfc='none', ms=4, alpha=0.75)
        axs[2].plot(r['n_basins'] * jit, r['sig_min'], st[0], color=st[1], ms=4, alpha=0.75,
                    mfc=st[1] if y > THR[0] else 'none')
    for ax in axs[:2]:
        ax.set_yscale('log')
        ax.set_ylabel('floor KL at 32 bins (nats per row, upper bound)')
        thr_lines(ax)
    axs[0].set_xscale('log', base=2)
    axs[0].set_xlabel('basins on the row (mass >= 1%)')
    axs[0].set_title('(a) count: real rows on the A1 map', fontsize=9)
    axs[0].legend(fontsize=6, frameon=False, loc='upper left')
    axs[1].set_xscale('log')
    axs[1].invert_xaxis()
    axs[1].axvline(0.002, color='#999999', lw=0.8)
    axs[1].set_xlabel('narrowest basin sigma (latent units)')
    axs[1].set_title('(b) width: real rows on the A2 map (grey: bin-width floor)', fontsize=9)
    axs[1].legend(fontsize=6, frameon=False, loc='upper left')
    sigs = [0.04, 0.02, 0.01, 0.005, 0.0025, 0.00125]
    ax = axs[2]
    for b, t, a_, c in ((64, THR[0], 0.12, '#c2185b'), (32, THR[0], 0.25, '#f47230'), (32, THR[1], 0.45, '#f47230')):
        for k, sg in enumerate(sigs):
            n = region[(b, sg, t)]
            if n:
                ax.fill_between([0.7, n * 1.25], sg / 1.41, sg * 1.41, color=c, alpha=a_, lw=0,
                                label=f'{b} bins, <= {t} nats (A4)' if k == 0 else None)
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.invert_yaxis()
    ax.axhline(0.002, color='#999999', lw=0.8)
    ax.set_xlabel('basins on the row')
    ax.set_ylabel('narrowest basin sigma (latent units)')
    ax.set_title('(c) needs vs region; filled = floor at 32 bins > 0.005', fontsize=9)
    ax.legend(fontsize=6, frameon=False, loc='lower left')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'overlay_needs_vs_limits.png'), dpi=150)
    plt.close(fig)
    return pts

def real_rows():
    """Per-row tables of the real needs and their 32-bin floors (Parts B, B', C)."""
    fits = load('partB_fit*_w*.jsonl') + load('partC_fit*_w*.jsonl') + load('partBm_fit*_w*.jsonl')
    by = defaultdict(dict)
    for r in fits:
        by[r['id']][r['bins']] = kl(r)
    out_rows = []

    def worst(ids, b):
        v = [by[i][b] for i in ids if b in by[i]]
        return max(v) if v else None

    # C: energy slices
    C = load('partC_slices.jsonl')
    rows = []
    for j in range(12):
        rs = [r for r in C if r['row'] == j]
        ids = [f"mipcas_scan|a{r['anchor']}|row{j}" for r in rs]
        nb = [r['n_basins'] for r in rs]
        rows.append([j, f'{min(nb)}/{int(np.median(nb))}/{max(nb)}', f"{min(r['sig_min'] for r in rs):.4f}",
                     max(r['sub_max'] for r in rs)] + [fmt(worst(ids, b)) for b in (16, 32, 64)])
        out_rows.append(('C slice', j, worst(ids, 32), worst(ids, 64)))
    table('C: MIPCAS 1-D energy slices (8 anchors x 12 rows)',
          'Slice density exp(-E/kT) along one row with the other 11 at the anchor (mk_dev eLJ scoring, kT 2.5 '
          'kJ/mol, step 1e-4 near the basins). Basins: min/median/max over the 8 anchors; sigma: narrowest basin '
          'over the anchors (latent units); sub-peaks: largest count of extra density peaks (barrier >= 0.05 kT) '
          'inside one basin; floors: WORST of the 8 slices (nats, upper bound, one fit each).',
          ['row', 'basins', 'sigma_min', 'sub-peaks', 'floor 16', 'floor 32', 'floor 64'], rows)
    # B': thermal-blob model
    M = load('partBm.jsonl')
    for w in ('flat', 'boltz'):
        rows = []
        for j in range(12):
            rs = [r for r in M if r['set'] == f'mipcas_model_{w}' and r['row'] == j]
            if not rs:
                continue
            ids = [i for i in by if i.startswith(f'mipcas_model_{w}|row{j}|')]
            nb = [r['n_basins'] for r in rs]
            rows.append([j, f'{rs[0]["s_row"]:.4f}', f'{int(np.median(nb))}/{max(nb)}',
                         f"{min(r['sig_min'] for r in rs if r['sig_min']):.4f}"] + [fmt(worst(ids, b)) for b in (16, 32, 64)])
            out_rows.append((f"B' {w}", j, worst(ids, 32), worst(ids, 64)))
        table(f"B': MIPCAS target conditionals p(x_j | x_<j) from the thermal-blob model, {w} weights",
              'One Gaussian blob per anchor (4,012), width per row = median own-basin sigma of the energy slices '
              '(column s_row), half-cell image on rows 7-8; exact conditionals at 24 model draws. Basins: '
              'median/max over the 24; floors: worst of the 2 saved conditionals (the max-basin one and the median '
              'one), nats, upper bound.',
              ['row', 's_row', 'basins med/max', 'sigma_min', 'floor 16', 'floor 32', 'floor 64'], rows)
    # B: data KDEs
    for st in ('mipcas_anchors', 'mipcas_children', 'acridine_anchors0', 'acridine_anchors8', 'acridine_flood0'):
        R = load(f'partB_{st}.jsonl')
        if not R:
            continue
        rows = []
        for j in sorted({r['row'] for r in R}):
            mg = [r for r in R if r['row'] == j and r['what'] == 'marginal'][0]
            cd = [r for r in R if r['row'] == j and r['what'] != 'marginal']
            cmax = max([r['n_basins'] for r in cd], default=None)
            csig = min([r['sig_min'] for r in cd if r['sig_min']], default=None)
            ids_m = [f'{st}|row{j}|marginal']
            ids_c = [i for i in by if i.startswith(f'{st}|row{j}|') and not i.endswith('marginal')]
            rows.append([j, mg['n_basins'], fmt(mg['sig_min']), mg['h'], mg.get('fine_sub_max', '-'),
                         cmax if cmax is not None else '-', fmt(csig)]
                        + [fmt(worst(ids_m + ids_c, b)) for b in (16, 32, 64)])
            if ids_m[0] in by:
                out_rows.append((f'B {st}', j, worst(ids_m + ids_c, 32), worst(ids_m + ids_c, 64)))
        table(f'B: data KDE, {st}',
              'Gaussian KDE of the set on one row (bandwidth h by held-out likelihood, split by state/anchor '
              'group); marginal basins and narrowest sigma (latent units; bandwidth-limited when close to h), '
              'stable fine sub-peaks per basin (h/3 KDE, >= 80% of 30 bootstraps); conditionals (row 0 quintiles, '
              'rows 0-1 terciles, 400 nearest on all earlier rows): most basins, narrowest sigma; floors: worst '
              'of the fitted densities (marginal + the most-basin conditional of each kind), nats, upper bound, '
              '"-" where not fitted.',
              ['row', 'marg basins', 'marg sigma', 'h', 'fine sub', 'cond basins max', 'cond sigma'] +
              ['floor 16', 'floor 32', 'floor 64'], rows)
    bad = [r for r in out_rows if r[2] is not None and r[2] > THR[1]]
    say('Rows whose worst 32-bin floor exceeds 0.001 nats (source, row, floor 32, floor 64):')
    for r in sorted(bad, key=lambda r: -r[2]):
        say(f'  {r[0]:<28} row {r[1]:>2}  {fmt(r[2])}  {fmt(r[3])}')
    say()


def main():
    os.makedirs(FIG, exist_ok=True)
    region = part_a()
    real_rows()
    overlay(region)
    with open(os.path.join(OUT, 'tables.txt'), 'w') as f:
        f.write('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    main()
