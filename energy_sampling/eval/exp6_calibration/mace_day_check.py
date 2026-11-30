"""MACE-CSP against the Day group's DFT-corrected landscapes (exp6_calibration_plan.md: defending the MLIP).

Taylor, Butler & Day (Faraday Discuss. 2025) deposit, for 1,007 rigid molecules, every CSP structure within 30 kJ/mol
with its FIT+DMA lattice energy and the same structure's energy corrected toward periodic DFT (B86bPBE+XDM) by their
committee neural-network correction (NNP), at fixed geometry. For molecules whose landscapes were in the NNP's
training (training.txt), the structures within --window kJ/mol of the lowest corrected energy (where the NNP was
trained) are scored by MACE-CSP L + D3(BJ) single points at the same fixed geometries. Per molecule, energies relative
to their mean over the molecule's structures:
    RMS difference and Spearman rank correlation of MACE-CSP against the corrected energies, with FIT+DMA against the
    corrected energies as the reference model; and the MACE-CSP rank of the corrected-lowest structure.
None of these molecules is in pool v1, so none entered the exp-6 fit.

Also (--uma): the within-molecule check of docs/results/mace-csp-transfer-2026-11-23.md drawn as a figure: MACE-CSP
L + D3(zero damping, as UMA-m's OMC training data) against UMA-m 1.1 on 50 searched crystal minima of 10 pool
molecules (9 outside MACE-CSP's training rules); UMA-m relative to its molecule's median, MACE-CSP shifted by the
median of the two models' difference within the molecule (the record's e = d - median(d) is the vertical offset).

usage: python -m eval.exp6_calibration.mace_day_check OUT [--n 20] [--window 8] [--cap 60] [--uma]
Writes OUT/mace_day.json, OUT/fig_mace_day.png (and OUT/fig_mace_uma.png) and prints labelled tables.
"""
import argparse
import json
import os

import numpy as np
import torch

from eval.exp6_calibration import common as C

DELTA = 'D:/crystal_datasets/day1000_deltaml/Delta-ML_Corr_Landscapes'


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def score(out, stems, window, cap):
    from eval.exp6_calibration import structures as S
    from eval.exp6_recall.make_configs import SITES
    from eval.exp6_recall.mirror_test import cap_gpu
    from mxtaltools.crystal_search import minima as mn
    from mxtaltools.mlip_interfaces.AL_mace_utils import load_mace_model
    cap_gpu()
    pred = load_mace_model(SITES['local']['mace_csp'], 'cuda', torch.float32, dispersion=dict(xc='pbe', damping='bj'))
    res = {}
    path = os.path.join(out, 'mace_day.json')
    if os.path.exists(path):
        res = json.load(open(path))
    for stem in stems:
        if stem in res:
            continue
        try:
            got = S.day_structures(stem, max_above_kj=window)[:cap]
        except Exception as e:  # noqa: BLE001  (a missing file or an ingest failure: next molecule)
            print(f'{stem}: {type(e).__name__}: {str(e)[:100]}', flush=True)
            continue
        if len(got) < 3:
            continue
        ids, rows, fd, cor = zip(*got)
        x = torch.stack([r.full_cell_parameters().reshape(-1) for r in rows]).float()
        se = mn.StageEnergy(list(rows), 'mace', 1.0, predictor=pred, device='cuda', chunk=4)
        e = []
        for s in range(0, len(rows), 4):
            sl = list(range(s, min(s + 4, len(rows))))
            with torch.no_grad():
                e.append(se.f(x[sl], sl).double().cpu())
        res[stem] = dict(ids=list(ids), mace=torch.cat(e).tolist(), fit_dma=list(fd), corrected=list(cor),
                         contact=[C.shortest_contact(r) for r in rows])
        json.dump(res, open(path, 'w'))
        print(f'{stem}: {len(rows)} structures scored', flush=True)
    return res


def report(out, res):
    rows = {}
    for stem, r in res.items():
        m, f, c = (np.array(r[k]) for k in ('mace', 'fit_dma', 'corrected'))
        ok = np.isfinite(m) & (np.array(r['contact']) >= C.MIN_CONTACT_A)
        if ok.sum() < 3:
            continue
        m, f, c = m[ok] - m[ok].mean(), f[ok] - f[ok].mean(), c[ok] - c[ok].mean()
        rows[stem] = dict(n=int(ok.sum()), mace_rms=float(np.sqrt(((m - c) ** 2).mean())),
                          fitdma_rms=float(np.sqrt(((f - c) ** 2).mean())), mace_rho=spearman(m, c),
                          fitdma_rho=spearman(f, c), mace_rank_of_corrected_lowest=int((m < m[np.argmin(c)]).sum()))
    print(f'\nMACE-CSP and FIT+DMA against the DFT-corrected energies (Day deposit) of the same structures, '
          f'{len(rows)} molecules; energies relative to each molecule\'s mean; structures within the window of the '
          f'corrected lowest.')
    print(f'{"molecule":9s} {"n":>4s} {"RMS MACE":>9s} {"RMS FIT+DMA":>11s} {"rho MACE":>8s} {"rho FIT+DMA":>11s} '
          f'{"MACE rank of DFT-lowest":>23s}   (RMS in kJ/mol)')
    for s, r in rows.items():
        print(f'{s:9s} {r["n"]:4d} {r["mace_rms"]:9.2f} {r["fitdma_rms"]:11.2f} {r["mace_rho"]:8.2f} '
              f'{r["fitdma_rho"]:11.2f} {r["mace_rank_of_corrected_lowest"]:23d}')
    med = {k: float(np.median([r[k] for r in rows.values()])) for k in ('mace_rms', 'fitdma_rms', 'mace_rho',
                                                                          'fitdma_rho')}
    top = sum(r['mace_rank_of_corrected_lowest'] <= 2 for r in rows.values())
    print(f'median: RMS MACE {med["mace_rms"]:.2f}, FIT+DMA {med["fitdma_rms"]:.2f} kJ/mol; rho MACE '
          f'{med["mace_rho"]:.2f}, FIT+DMA {med["fitdma_rho"]:.2f}; DFT-lowest within MACE top 3: {top} / {len(rows)}')
    json.dump(dict(per_molecule=rows, median=med), open(os.path.join(out, 'mace_day_summary.json'), 'w'), indent=1)
    figure(out, res, rows)


def figure(out, res, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.2), facecolor=SURF, sharey=True)
    for ax, (key, label, col) in zip(axes, (('mace', 'MACE-CSP L + D3', '#2a78d6'),
                                            ('fit_dma', 'FIT + DMA (Day search energy)', '#eb6834'))):
        ax.set_facecolor(SURF)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        xs, ys = [], []
        for stem in rows:
            r = res[stem]
            m, c = np.array(r[key]), np.array(r['corrected'])
            ok = np.isfinite(m) & (np.array(r['contact']) >= C.MIN_CONTACT_A)
            xs.append(c[ok] - c[ok].min())
            ys.append(m[ok] - m[ok].mean() + (c[ok] - c[ok].min()).mean())
        x, y = np.concatenate(xs), np.concatenate(ys)
        ax.scatter(x, y, s=8, c=col, linewidths=0, alpha=0.7, zorder=3)
        lim = max(1.0, float(np.percentile(x, 99)))
        ax.plot([0, lim], [0, lim], color=INK2, linewidth=1, linestyle='--', zorder=2)
        ax.set_xlim(-0.3, lim)
        top = 1.6 * lim
        ax.set_ylim(-0.6 * lim, top)
        n_out = int((y > top).sum())
        if n_out:
            ax.text(0.02, 0.97, f'{n_out} structure(s) above the axis', transform=ax.transAxes, va='top', fontsize=7.5,
                    color=INK2)
        ax.set_title(label, fontsize=9, color=INK, loc='left')
        ax.set_xlabel('DFT-corrected energy above the molecule\'s lowest (kJ/mol)', fontsize=8, color=INK2)
    axes[0].set_ylabel('model energy, aligned per molecule (kJ/mol)', fontsize=8, color=INK2)
    fig.suptitle(f'Same structures, {len(rows)} Day-set molecules: model against the DFT-corrected energy',
                 fontsize=10, color=INK)
    fig.tight_layout()
    p = os.path.join(out, 'fig_mace_day.png')
    fig.savefig(p, dpi=150, bbox_inches='tight', facecolor=SURF)
    print('wrote', p)


UMA_SCORES = 'D:/crystal_datasets/mlip_transfer_nov23/within_molecule/scores.json'


def uma_figure(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
    d = json.load(open(UMA_SCORES))
    owner, e = np.array(d['owner']), {k: np.array(v) for k, v in d['energies'].items()}
    x, y = np.zeros(len(owner)), np.zeros(len(owner))
    for m in set(owner.tolist()):
        k = owner == m
        x[k] = e['uma_m'][k] - np.median(e['uma_m'][k])
        d = e['mace_csp_zero'][k] - e['uma_m'][k]
        y[k] = x[k] + d - np.median(d)  # the record's e = d - median(d) within a molecule is y - x
    rms = float(np.sqrt(((y - x) ** 2).mean()))
    fig, ax = plt.subplots(figsize=(4.4, 4.2), facecolor=SURF)
    ax.set_facecolor(SURF)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.scatter(x, y, s=22, c='#2a78d6', edgecolors=SURF, linewidths=0.6, zorder=3)
    lim = 1.1 * max(np.abs(x).max(), np.abs(y).max())
    ax.plot([-lim, lim], [-lim, lim], color=INK2, linewidth=1, linestyle='--', zorder=2)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel('UMA-m 1.1, relative to molecule median (kJ/mol)', fontsize=8, color=INK2)
    ax.set_ylabel('MACE-CSP L + D3(zero), relative (kJ/mol)', fontsize=8, color=INK2)
    ax.set_title(f'50 crystal minima of 10 pool molecules; RMS difference {rms:.2f} kJ/mol', fontsize=9, color=INK,
                 loc='left')
    p = os.path.join(out, 'fig_mace_uma.png')
    fig.savefig(p, dpi=150, bbox_inches='tight', facecolor=SURF)
    print('wrote', p, f'(RMS {rms:.2f} kJ/mol over {len(x)} structures)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--window', type=float, default=8.0)
    ap.add_argument('--cap', type=int, default=60)
    ap.add_argument('--uma', action='store_true', help='also draw the MACE-CSP against UMA-m figure')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.uma:
        uma_figure(a.out)
    trained = sorted(open(os.path.join(DELTA, 'training.txt')).read().split())
    stems = list(np.random.default_rng(C.SEED).permutation(trained)[:a.n])
    report(a.out, score(a.out, stems, a.window, a.cap))


if __name__ == '__main__':
    main()
