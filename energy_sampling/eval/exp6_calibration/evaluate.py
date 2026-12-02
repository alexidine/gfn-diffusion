"""Evaluation of a fitted exp-6 parameter file against the MLIP on held-out molecules (exp6_calibration_plan.md).

baseline   on the held-out panel's frames (collect.py --role panel: exp-6 search states and minima, MLIP minima,
           MLIP-labelled), per molecule and field (published FIT, tuned): RMS energy error below 10 kJ/mol and over
           all usable frames (each relative to the molecule, the constant offset removed with the fit's weights), and
           the median cosine between the exp-6 and MLIP gradients in the cell coordinates the space group leaves free
           (do the two fields push the crystal the same way). Frames as fit.Frames keeps them.
roundtrip  per held-out molecule, every distinct MLIP minimum within --window kJ/mol of its lowest (from the MLIP
           relaxation of the exp-6 search's low minima) is relaxed under each exp-6 field and then back under the MLIP;
           KEPT when it returns to the same basin (basins.basins, symmetry-aware FD < 0.05 A): the exp-6 field has a
           minimum there that maps back, so an exp-6 search that reaches it recovers the MLIP basin.

usage: python -m eval.exp6_calibration.evaluate OUT TUNED_JSON {baseline,roundtrip,all} [--window 10] [--slots 8]
Writes OUT/eval_baseline.json and OUT/eval_roundtrip.json and prints labelled tables.
"""
import argparse
import contextlib
import json
import os

import numpy as np
import torch

from eval.exp6_calibration import common as C
from eval.exp6_calibration import fit as F


def field_energies(frames, spec_path, device):
    """Energy [n] and gradient [n, 12] (kJ/mol per molecule) of an exp-6 field at every usable frame."""
    from mxtaltools.crystal_search import minima as mn
    kw = {'params': spec_path, 'charges': 'mmff'} if spec_path else C.EXP6_FIT
    e = torch.full((len(frames.name),), float('nan'), dtype=torch.float64)
    g = torch.full((len(frames.name), 12), float('nan'), dtype=torch.float64)
    for mol in dict.fromkeys(frames.name[frames.idx]):
        idx = frames.of(mol)
        x = frames.params[idx].float()
        rows = C.rows_at(frames.templates[mol], x, frames.hand[idx])
        se = mn.StageEnergy(rows, 'exp6', 1.0, exp6_kwargs=kw, device=device, chunk=64)
        for s in range(0, len(rows), 64):
            sl = list(range(s, min(s + 64, len(rows))))
            fi, gi = se.fg(x[sl], sl)
            e[idx[sl]], g[idx[sl]] = fi.double().cpu(), gi.double().cpu()
    return e, g


def baseline(out, tuned, device):
    frames = F.Frames(os.path.join(out, 'frames_panel.pt'), device, 0.0)
    # both fields through one path and on the labels' device: at a clamped cell bound the gradient has a kink, and
    # CPU and GPU land on different sides of it (2026-11-30: 7 of 48 smoke frames, one angle, up to 107 apart)
    cache = os.path.join(out, 'eval_panel_energies.pt')
    if os.path.exists(cache) and torch.load(cache)['tuned_file'] == tuned:
        fields = {k: tuple(v) for k, v in torch.load(cache)['fields'].items()}
    else:
        fields = {'FIT': field_energies(frames, None, device), 'tuned': field_energies(frames, tuned, device)}
        torch.save(dict(tuned_file=tuned, fields=fields), cache)  # also read by plots.parity
    res = {}
    for mol in sorted(frames.emin):
        idx = frames.of(mol)
        em = frames.e_mlip[idx].numpy() - frames.emin[mol]
        w = np.maximum(np.exp(-em / F.T_W), F.W_FLOOR)
        low = em < 10.0
        act = frames.active[idx].numpy()
        gm = frames.g_mlip[idx].numpy()
        row = dict(frames=int(len(idx)), low_frames=int(low.sum()))
        for name, (e, g) in fields.items():
            d = e[idx].numpy() - frames.e_mlip[idx].numpy()
            d = d - (w * d).sum() / w.sum()
            dl = d[low] - d[low].mean()
            row[f'{name}_rms_low_kJ'] = float(np.sqrt((dl ** 2).mean())) if low.sum() > 1 else None
            row[f'{name}_rms_all_kJ'] = float(np.sqrt((w * d ** 2).sum() / w.sum()))
            ge = g[idx].numpy()
            cos = [float(np.dot(a[m], b[m]) / (np.linalg.norm(a[m]) * np.linalg.norm(b[m]) + 1e-12))
                   for a, b, m in zip(ge, gm, act) if m.any()]
            row[f'{name}_grad_cos_median'] = float(np.median(cos)) if cos else None
        res[mol] = row
    json.dump(res, open(os.path.join(out, 'eval_baseline.json'), 'w'), indent=1)
    print('\nExp-6 against MACE-CSP on held-out molecules (frames of collect --role panel); energies relative within '
          'each molecule.')
    print(f'{"molecule":9s} {"sg":>3s} {"frames":>6s} {"RMS<10 FIT":>10s} {"RMS<10 tun":>10s} {"RMSall FIT":>10s} '
          f'{"RMSall tun":>10s} {"cos FIT":>7s} {"cos tun":>7s}   (RMS in kJ/mol; cos = median gradient cosine)')
    panel = json.load(open(os.path.join(out, 'panel.json')))
    fmt = lambda v, p: f'{v:{p}}' if v is not None else '-'  # noqa: E731
    for mol, r in res.items():
        print(f'{mol:9s} {panel[mol]["sg"]:3d} {r["frames"]:6d} {fmt(r["FIT_rms_low_kJ"], "10.2f"):>10s} '
              f'{fmt(r["tuned_rms_low_kJ"], "10.2f"):>10s} {r["FIT_rms_all_kJ"]:10.2f} {r["tuned_rms_all_kJ"]:10.2f} '
              f'{fmt(r["FIT_grad_cos_median"], "7.2f"):>7s} {fmt(r["tuned_grad_cos_median"], "7.2f"):>7s}')
    for k in ('rms_low_kJ', 'rms_all_kJ', 'grad_cos_median'):
        v = {f: np.median([r[f'{f}_{k}'] for r in res.values() if r[f'{f}_{k}'] is not None]) for f in ('FIT', 'tuned')}
        print(f'median over molecules, {k}: FIT {v["FIT"]:.2f}, tuned {v["tuned"]:.2f}')
    return res


@contextlib.contextmanager
def plain_fd():
    """Basin comparison without the molecule's self-symmetries (identity description only): for a molecule over
    basins.self_symmetries' automorphism cap. Stricter -- two descriptions of one crystal related by a molecular
    symmetry count as different -- so a round trip judged this way errs toward 'lost'."""
    from eval.exp6_recall import basins as B
    orig = B.self_symmetries
    B.self_symmetries = lambda *a, **k: [(torch.eye(3, dtype=torch.float64), 0.0, 1.0)]
    try:
        yield
    finally:
        B.self_symmetries = orig


def symmetric_or_plain(fn, *args):
    """fn(*args), retried under plain_fd when the molecule has too many automorphisms; (result, used plain FD)."""
    try:
        return fn(*args), False
    except RuntimeError as e:
        if 'automorphisms' not in str(e):
            raise
        with plain_fd():
            return fn(*args), True


def roundtrip_one(out, name, tuned, window, slots, tag=''):
    """The round trip of one held-out molecule; saved to OUT/eval_parts<tag>/rt_<name>.json (None: nothing to test).
    ``tag`` names a separate evaluation (its own exp-6 and MLIP runs and results) over the same molecules."""
    from eval.exp6_calibration import roundtrip as RT
    from eval.exp6_recall.mirror_test import clean
    from eval.exp6_recall.mlip_basins import window as basin_window
    from eval.exp6_recall.make_configs import KT
    path = os.path.join(out, f'eval_parts{tag}', f'rt_{name}.json')
    if os.path.exists(path):
        return json.load(open(path))
    panel = json.load(open(os.path.join(out, 'panel.json')))
    src = os.path.join(out, f'{name}_{C.MLIP}_seeds_relax_minima.pt')
    if not os.path.exists(src):
        print(f'{name}: no MLIP relaxation, skipped', flush=True)
        return None
    mol = os.path.join(out, panel[name]['mol'])
    mins = list(torch.load(src, weights_only=False))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    (reps, _), plain = symmetric_or_plain(basin_window, mins, C.MLIP, window, 10 ** 6, panel[name]['sg'], mol)
    seeds = os.path.join(out, f'{name}_rt_seeds{"_plain" if plain else ""}.pt')
    if not os.path.exists(seeds):
        torch.save([clean(x) for x in reps], seeds)
    f0 = min(float(x.minimum_f) for x in mins)
    row = dict(sg=panel[name]['sg'], plain_fd=plain, e_kJ=[(float(x.minimum_f) - f0) * KT[C.MLIP] for x in reps])
    for arm, exp6 in (('FIT', None), ('tuned', tuned)):
        e6 = RT.seeds_run(out, name, 'exp6', f'rt{arm}{tag}', seeds, slots, exp6)
        keep = [j for j, x in enumerate(e6) if x is not None]
        back_seeds = os.path.join(out, f'{name}_rt{arm}{tag}_back_seeds.pt')
        if not os.path.exists(back_seeds):
            torch.save([clean(e6[j]) for j in keep], back_seeds)
        back = RT.seeds_run(out, name, C.MLIP, f'rt{arm}{tag}back', back_seeds, slots) if keep else []
        pairs = [(j, b) for j, b in zip(keep, back) if b is not None]
        (lab, _), _ = symmetric_or_plain(RT.labels, panel[name]['sg'], mol, list(reps) + [b for _, b in pairs])
        outcome = ['lost in a relaxation'] * len(reps)
        for k, (j, _) in enumerate(pairs):
            outcome[j] = 'kept' if lab[len(reps) + k] == lab[j] else 'lost'
        row[arm] = outcome
    json.dump(row, open(path, 'w'))
    return row


def roundtrip_summary(out, window, tag=''):
    d = os.path.join(out, f'eval_parts{tag}')
    res = {f[3:-5]: json.load(open(os.path.join(d, f))) for f in sorted(os.listdir(d)) if f.startswith('rt_')}
    res = {k: v for k, v in res.items() if 'skipped' not in v and v.get('e_kJ')}
    json.dump(res, open(os.path.join(out, f'eval_roundtrip{tag}.json'), 'w'), indent=1)
    print(f"\nRound trip of each distinct MACE-CSP minimum within {window:g} kJ/mol of its molecule's lowest "
          f"({len(res)} held-out molecules): exp-6 relax, then MACE-CSP relax back; kept = same basin.")
    print(f'{"field":6s} {"minima":>6s} {"kept":>5s} {"lost":>5s} {"undetermined":>12s} {"lowest kept":>11s}')
    for arm in ('FIT', 'tuned'):
        o = [x for r in res.values() for x in r[arm]]
        lowest = sum(r[arm][int(np.argmin(r['e_kJ']))] == 'kept' for r in res.values())
        print(f'{arm:6s} {len(o):6d} {o.count("kept"):5d} {o.count("lost"):5d} {o.count("lost in a relaxation"):12d} '
              f'{lowest:5d} / {len(res)}')
    return res


def cell_volume(r):
    return float(torch.det(r.T_fc.reshape(3, 3).double()).abs())


def known_prepare(kdir, n_target):
    """Seeds for the known crystals (LOCAL: needs the CSD Python API): Day-set molecules in a seeded order (none is in
    pool v1, so none was fitted) until n_target have an experimental Z' = 1 entry in our space groups
    (structures.csd_experimental); each gets <name>_mol.pt, <name>_exp_seed.pt and a panel.json record."""
    from eval.exp6_calibration import structures as S
    os.makedirs(kdir, exist_ok=True)
    pj = os.path.join(kdir, 'panel.json')
    panel = json.load(open(pj)) if os.path.exists(pj) else {}
    stems = sorted(os.listdir('D:/crystal_datasets/day1000_fitdma/FIT-DMA_Landscapes'))
    for stem in np.random.default_rng(C.SEED).permutation(stems):
        if len(panel) >= n_target:
            break
        name = f'kc_{stem}'
        if name in panel or os.path.exists(os.path.join(kdir, f'{name}_no_entry')):
            continue
        got = S.csd_experimental(stem.upper())
        if got is None:  # no usable Z' = 1 entry in our groups: remembered so a rerun does not search again
            open(os.path.join(kdir, f'{name}_no_entry'), 'w').close()
            continue
        row, info = got
        torch.save([S.write_seed_set(name, row, kdir)], os.path.join(kdir, f'{name}_exp_seed.pt'))
        panel[name] = dict(role='known', sg=int(info['sg']), mol=f'{name}_mol.pt',
                           **{k: v for k, v in info.items() if k not in ('sg', 'skipped')})
        json.dump(panel, open(pj, 'w'), indent=1)
    print(f'{len(panel)} known crystals prepared in {kdir}', flush=True)
    return panel


def known_one(kdir, name, tuned, slots, tag=''):
    """One known crystal: its experimental structure relaxed by the MLIP and by each exp-6 field (volume change), and
    the MLIP-relaxed structure round-tripped through each exp-6 field. Saved to KDIR/eval_parts/<name>.json."""
    from eval.exp6_calibration import roundtrip as RT
    from eval.exp6_recall.mirror_test import clean
    path = os.path.join(kdir, f'eval_parts{tag}', f'{name}.json')
    if os.path.exists(path):
        return json.load(open(path))
    panel = json.load(open(os.path.join(kdir, 'panel.json')))
    seeds = os.path.join(kdir, f'{name}_exp_seed.pt')
    v0 = cell_volume(torch.load(seeds, weights_only=False)[0])
    r = dict(refcode=panel[name].get('refcode'), sg=panel[name]['sg'])
    relaxed = {}
    for arm, energy, exp6 in (('MLIP', C.MLIP, None), ('FIT', 'exp6', None), ('tuned', 'exp6', tuned)):
        # the MLIP's relaxation from experiment does not depend on exp-6: shared by every tag
        x = RT.seeds_run(kdir, name, energy, f'exp{arm}' + (tag if arm != 'MLIP' else ''), seeds, slots, exp6)[0]
        relaxed[arm] = x
        r[f'{arm}_volume_change_pct'] = None if x is None else 100.0 * (cell_volume(x) / v0 - 1.0)
    if relaxed['MLIP'] is not None:
        m_seeds = os.path.join(kdir, f'{name}_mlip_min_seed.pt')
        if not os.path.exists(m_seeds):
            torch.save([clean(relaxed['MLIP'])], m_seeds)
        for arm, exp6 in (('FIT', None), ('tuned', tuned)):
            x6 = RT.seeds_run(kdir, name, 'exp6', f'rt{arm}{tag}', m_seeds, slots, exp6)[0]
            if x6 is None:
                r[f'{arm}_roundtrip'] = 'lost in a relaxation'
                continue
            b_seeds = os.path.join(kdir, f'{name}_rt{arm}{tag}_back_seeds.pt')
            if not os.path.exists(b_seeds):
                torch.save([clean(x6)], b_seeds)
            back = RT.seeds_run(kdir, name, C.MLIP, f'rt{arm}{tag}back', b_seeds, slots)[0]
            if back is None:
                r[f'{arm}_roundtrip'] = 'lost in a relaxation'
                continue
            (lab, _), plain = symmetric_or_plain(RT.labels, panel[name]['sg'], os.path.join(kdir, panel[name]['mol']),
                                                 [relaxed['MLIP'], back])
            r['plain_fd'] = r.get('plain_fd', False) or plain
            r[f'{arm}_roundtrip'] = 'kept' if lab[0] == lab[1] else 'lost'
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(r, open(path, 'w'))
    return r


def known_summary(kdir, tag=''):
    d = os.path.join(kdir, f'eval_parts{tag}')
    res = {f[:-5]: json.load(open(os.path.join(d, f))) for f in sorted(os.listdir(d)) if f.endswith('.json')}
    json.dump(res, open(os.path.join(kdir, f'eval_known{tag}.json'), 'w'), indent=1)
    print(f'\nKnown crystals ({len(res)} experimental CSD structures of Day-set molecules, none fitted): relaxed from '
          f'experiment (cell volume change); round trip of the MACE-CSP-relaxed structure through exp-6 and back.')
    print(f'{"field":6s} {"structures":>10s} {"median |dV| %":>13s} {"|dV| > 5 %":>10s} {"round trip kept":>15s}')
    for arm in ('MLIP', 'FIT', 'tuned'):
        dv = [abs(r[f'{arm}_volume_change_pct']) for r in res.values() if r.get(f'{arm}_volume_change_pct') is not None]
        kept = [r.get(f'{arm}_roundtrip') for r in res.values() if r.get(f'{arm}_roundtrip') is not None]
        rt = f'{kept.count("kept")} / {len(kept)}' if arm != 'MLIP' else '-'
        print(f'{arm:6s} {len(dv):10d} {np.median(dv) if dv else float("nan"):13.1f} {sum(v > 5 for v in dv):10d} '
              f'{rt:>15s}')
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('step', choices=['baseline', 'roundtrip', 'known_prepare', 'known', 'summary'])
    ap.add_argument('--n_known', type=int, default=50)
    ap.add_argument('--device', default='cuda', help='the device the labels were made on (collect.label: cuda)')
    a = ap.parse_args()
    s = json.load(open(os.path.join(a.out, 'settings.json')))
    tuned = os.path.join(a.out, s['tuned'])
    kdir = os.path.join(a.out, s['known_dir'])
    tag = s.get('eval_tag', '')
    if a.step == 'known_prepare':
        known_prepare(kdir, a.n_known)
        return
    if a.device == 'cuda' and a.step != 'summary':
        from eval.exp6_recall.mirror_test import cap_gpu
        cap_gpu()
    if a.step == 'baseline':
        baseline(a.out, tuned, a.device)
    panel = json.load(open(os.path.join(a.out, 'panel.json')))
    if a.step == 'roundtrip':  # every held-out molecule in this process (the array runs them as task items)
        for name in [k for k, v in panel.items() if v['role'] == 'panel']:
            roundtrip_one(a.out, name, tuned, s['relax_window'], s['slots'], tag)
    if a.step == 'known':
        for name in json.load(open(os.path.join(kdir, 'panel.json'))):
            known_one(kdir, name, tuned, s['slots'], tag)
    if a.step in ('roundtrip', 'summary'):
        roundtrip_summary(a.out, s['relax_window'], tag)
    if a.step in ('known', 'summary'):
        known_summary(kdir, tag)


if __name__ == '__main__':
    main()
