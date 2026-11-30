"""Fitting and evaluation data for the exp-6 calibration (docs/design/exp6_calibration_plan.md).

Steps, each resumable (a finished search, relaxation or labelled molecule is reused):
    select  fit set (pool 'train') and held-out panel (pool 'heldout_scaffold'): common.selection
    exp6    per molecule, an exp-6 (FIT + MMFF) search with every evaluated state recorded
    relax   per molecule, every distinct exp-6 minimum within --relax_window kJ/mol of its search's lowest, relaxed
            and polished by the MLIP (MACE-CSP L + D3): the MLIP minima where an exp-6 search sends us (the stream
            sends seeds straight to its polish, which records no trajectory)
    frames  the exp-6 search's states picked by farthest-point sampling in the symmetry-aware FD distance (thin_fd):
            --budget_all over every state within 80 kJ/mol of its lowest (walls, compressed states) and --budget_low
            within 20 kJ/mol (the region the search must get right), overlaps removed, and the minima of both runs within 20 kJ/mol of each run's lowest (at
            most 30 each)
    label   MLIP and FIT exp-6 energy and gradient (kJ/mol per molecule, per cell parameter) at every frame, and the
            shortest intermolecular contact
--role fit collects the fit molecules into frames.pt; --role panel the held-out molecules into frames_panel.pt.

Outputs in OUT: panel.json, conformers, the runs (<name>_exp6_search with its trajectory, <name>_mace_csp_seeds_relax), and the frames file: a dict of per-frame lists/tensors (name, sg, source, params [n, 12], hand, e_mlip,
g_mlip, e_fit, g_fit, contact). A molecule's MLIP lattice energy carries its constant gas leg; the fit compares within
a molecule only.

usage: python -m eval.exp6_calibration.collect OUT {select,exp6,relax,frames,label,all} [--role fit|panel]
           [--n_fit 104] [--n_panel 26] [--exp6_starts 40] [--relax_window 10] [--budget_all 30] [--budget_low 30] [--slots 8] [--limit N]
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from eval.exp6_calibration import common as C

MODULE = 'eval.exp6_calibration.collect'
# kJ/mol above the search's lowest state. Farthest-point sampling picks toward the top of any window (2026-11-30 smoke:
# 80 put 20-22 of 30 picks above 20 kJ/mol), so two pools: everything valid, and the low region
WINDOW_ALL_KJ, WINDOW_LOW_KJ = 80.0, 20.0
MIN_WINDOW_KJ, MIN_CAP = 20.0, 30


def run_names(name):
    """The two runs of a molecule: its exp-6 search and the MLIP relaxation of that search's low minima."""
    return {'exp6': f'{name}_exp6_search', C.MLIP: f'{name}_{C.MLIP}_seeds_relax'}


def search_one(out, name, energy, n, slots, seeds=None):
    from eval.exp6_recall.mirror_test import cap_gpu, run
    cap_gpu()
    rec = json.load(open(os.path.join(out, 'panel.json')))[name]
    _, c = C.search_config(name, rec['sg'], energy, out, n, trajectories=not seeds, slots=slots,
                           mode='seeds' if seeds else 'search', seeds=seeds, tag='relax' if seeds else '')
    run(c)


def launch(out, name, energy, n, slots, seeds=None):
    args = ['search_one', '--name', name, '--energy', energy, '--n', n, '--slots', slots or 0]
    if seeds:
        args += ['--seeds', seeds]
    return C.run_in_subprocess(MODULE, out, args)


def searches(out, names, n):
    for k, name in enumerate(names):
        if os.path.exists(os.path.join(out, run_names(name)['exp6'] + '_minima.pt')):
            continue
        t = time.time()
        code = launch(out, name, 'exp6', n, None)
        print(f'exp6 {name} ({k + 1}/{len(names)}): exit {code}, {time.time() - t:.0f} s', flush=True)


def relaxations(out, names, window, slots):
    """MLIP relaxation of every distinct exp-6 minimum within ``window`` kJ/mol of its search's lowest."""
    from eval.exp6_recall.mirror_test import clean
    from eval.exp6_recall.mlip_basins import window as basin_window
    panel = json.load(open(os.path.join(out, 'panel.json')))
    for k, name in enumerate(names):
        r = run_names(name)
        if os.path.exists(os.path.join(out, r[C.MLIP] + '_minima.pt')):
            continue
        src = os.path.join(out, r['exp6'] + '_minima.pt')
        if not os.path.exists(src):
            print(f'relax {name}: no exp-6 search, skipped', flush=True)
            continue
        seeds = os.path.join(out, f'{name}_relax_seeds.pt')
        if not os.path.exists(seeds):
            mins = list(torch.load(src, weights_only=False))
            try:
                win, _ = basin_window(mins, 'exp6', window, 10 ** 6, panel[name]['sg'],
                                      os.path.join(out, panel[name]['mol']))
            except RuntimeError as e:  # a molecule with too many graph automorphisms for the symmetry-aware merge
                # (basins.py caps them at 20,000): the search's own minima, already distinct, within the window
                from eval.exp6_recall.mlip_basins import E
                e6 = [E(r, 'exp6') for r in mins]
                win = [mins[i] for i in np.argsort(e6) if e6[i] - min(e6) <= window]
                print(f'relax {name}: {e}; {len(win)} search minima within the window, unmerged', flush=True)
            torch.save([clean(x) for x in win], seeds)
        t = time.time()
        code = launch(out, name, C.MLIP, 0, slots, seeds=seeds)
        n = len(torch.load(seeds, weights_only=False))
        print(f'relax {name} ({k + 1}/{len(names)}): {n} exp-6 minima, exit {code}, {time.time() - t:.0f} s',
              flush=True)


def thin_fd(traj, budget, sg, mol_path, window):
    """Indices into a merged trajectory dict: at most ``budget`` states by farthest-point sampling in the symmetry-
    aware FD distance (basins.SymFD; plain glued FD for a molecule with too many automorphisms), starting from the
    lowest state, over the states with finite energy within ``window`` kJ/mol of the lowest. Energy emphasis is left to the
    fit's weights."""
    from eval.exp6_recall import basins as B
    e = traj['f_kT'].numpy() * float(traj['kT'])
    ok = np.isfinite(e)
    if not ok.any():
        return np.zeros(0, dtype=int)
    ok &= e <= e[ok].min() + window
    idx = np.flatnonzero(ok)
    if len(idx) <= budget:
        return idx
    params = traj['params'][idx].double()
    hand = torch.as_tensor([float(h.reshape(-1)[0]) for h in traj['handedness'][idx]])
    try:
        fd = B.SymFD(sg, mol_path, params, hand)
    except RuntimeError:  # too many automorphisms: the identity description only
        orig = B.self_symmetries
        B.self_symmetries = lambda *a, **k: [(torch.eye(3, dtype=torch.float64), 0.0, 1.0)]
        try:
            fd = B.SymFD(sg, mol_path, params, hand)
        finally:
            B.self_symmetries = orig
    n = len(idx)
    pick = [int(np.argmin(e[idx]))]
    dmin = fd.pairs(torch.arange(n), torch.full((n,), pick[0])).numpy()
    while len(pick) < budget:
        j = int(np.argmax(dmin))
        if not dmin[j] > 0:
            break
        pick.append(j)
        dmin = np.minimum(dmin, fd.pairs(torch.arange(n), torch.full((n,), j)).numpy())
    return idx[np.sort(pick)]


def frames(out, names, budgets, path):
    """The frames file without labels: thinned trajectory states and minima of every finished run."""
    from eval.exp6_recall.mlip_basins import E
    rec = {k: [] for k in ('name', 'sg', 'source', 'params', 'hand')}
    templates = {}
    panel = json.load(open(os.path.join(out, 'panel.json')))
    for name in names:
        for energy, run in run_names(name).items():
            base = os.path.join(out, run)
            if not os.path.exists(base + '_minima.pt'):
                continue
            mins = list(torch.load(base + '_minima.pt', weights_only=False))
            if name not in templates and mins:
                templates[name] = C.template(mins[0])
            if os.path.exists(base + '_traj.pt'):
                traj = torch.load(base + '_traj.pt', weights_only=False)
                mp = os.path.join(out, panel[name]['mol'])
                pick = set()
                for budget, window in zip(budgets, (WINDOW_ALL_KJ, WINDOW_LOW_KJ)):
                    pick |= set(thin_fd(traj, budget, panel[name]['sg'], mp, window).tolist())
                for i in sorted(pick):
                    rec['name'].append(name)
                    rec['sg'].append(panel[name]['sg'])
                    rec['source'].append(f'{energy}_traj')
                    rec['params'].append(traj['params'][i].double())
                    rec['hand'].append(float(traj['handedness'][i].reshape(-1)[0]))
            fm = [E(r, energy) for r in mins]
            order = np.argsort(fm)
            for i in order[:MIN_CAP]:
                if fm[i] - fm[order[0]] > MIN_WINDOW_KJ:
                    break
                r = mins[int(i)]
                rec['name'].append(name)
                rec['sg'].append(panel[name]['sg'])
                rec['source'].append(f'{energy}_min')
                rec['params'].append(r.full_cell_parameters().reshape(-1).double())
                rec['hand'].append(float(r.aunit_handedness.reshape(-1)[0]))
    rec['params'] = torch.stack(rec['params']) if rec['params'] else torch.zeros(0, 12, dtype=torch.float64)
    rec['hand'] = torch.tensor(rec['hand'])
    torch.save(dict(frames=rec, templates=templates), path.replace('.pt', '_unlabelled.pt'))
    src = {s: rec['source'].count(s) for s in set(rec['source'])}
    print(f'{len(rec["name"])} frames from {len(templates)} molecules: {src}', flush=True)


def parts_dir(path):
    """Per-molecule label files of a frames file: label_parts/ beside it (their indices are into that file)."""
    return os.path.join(os.path.dirname(path), 'label_parts')


def label_one(out, path, name, chunk=4):
    """One molecule's labels, in its own process (a fresh CUDA context: in one long process, memory fragmented under
    the 40% cap and every later high-symmetry molecule failed, 2026-11-30), saved to label_parts/<name>.pt."""
    from eval.exp6_recall.make_configs import SITES
    from eval.exp6_recall.mirror_test import cap_gpu
    from mxtaltools.crystal_search import minima as mn
    from mxtaltools.mlip_interfaces.AL_mace_utils import load_mace_model
    cap_gpu()
    d = torch.load(path.replace('.pt', '_unlabelled.pt'), weights_only=False)
    fr, templates = d['frames'], d['templates']
    pred = load_mace_model(SITES[C.SITE]['mace_csp'], 'cuda', torch.float32, dispersion=dict(xc='pbe', damping='bj'))
    idx = [i for i, n in enumerate(fr['name']) if n == name]
    x = fr['params'][idx].float()
    rows = C.rows_at(templates[name], x, fr['hand'][idx])
    res = {}
    for tag, kw in (('mlip', dict(optim_target='mace', predictor=pred)),
                    ('fit', dict(optim_target='exp6', exp6_kwargs=C.EXP6_FIT))):
        se = mn.StageEnergy(rows, kT=1.0, device='cuda', chunk=chunk, **kw)
        f, g = [], []
        for s in range(0, len(rows), chunk):
            sl = list(range(s, min(s + chunk, len(rows))))
            try:
                fi, gi = se.fg(x[sl], sl)
            except (RuntimeError, ValueError):  # out of memory or a builder error: one row at a time
                torch.cuda.empty_cache()
                fi, gi = torch.full((len(sl),), float('nan'), dtype=torch.float64),                     torch.full((len(sl), x.shape[1]), float('nan'), dtype=torch.float64)
                for j, q in enumerate(sl):
                    try:
                        a, b = se.fg(x[[q]], [q])
                        fi[j], gi[j] = a[0], b[0]
                    except (RuntimeError, ValueError) as e1:
                        torch.cuda.empty_cache()
                        print(f'{name} frame {idx[q]} {tag}: {type(e1).__name__}: {str(e1)[:80]}', flush=True)
            f.append(fi.double().cpu())
            g.append(gi.double().cpu())
        res[f'e_{tag}'], res[f'g_{tag}'] = torch.cat(f), torch.cat(g)
    res['contact'] = torch.tensor([C.shortest_contact(r) for r in rows])
    # rows too large for the GPU share even one at a time (high-symmetry cells, e.g. R-3 with 18 molecules) are
    # labelled on the CPU, so those groups are not under-represented; collapsed rows (dropped by the fit) are skipped
    redo = [q for q in range(len(rows)) if not torch.isfinite(res['e_mlip'][q]) and res['contact'][q] >= C.MIN_CONTACT_A]
    if redo:
        cpu = load_mace_model(SITES[C.SITE]['mace_csp'], 'cpu', torch.float32, dispersion=dict(xc='pbe', damping='bj'))
        se = mn.StageEnergy([rows[q] for q in redo], 'mace', 1.0, predictor=cpu, device='cpu', chunk=1)
        for j, q in enumerate(redo):
            a, b = se.fg(x[[q]], [j])
            res['e_mlip'][q], res['g_mlip'][q] = a[0].double(), b[0].double()
        print(f'{name}: {len(redo)} frames labelled on the CPU', flush=True)
    res['index'] = torch.tensor(idx)
    torch.save(res, os.path.join(parts_dir(path), f'{name}.pt'))
    print(f'labelled {name}: {len(idx)} frames, {int(torch.isfinite(res["e_mlip"]).sum())} MLIP-finite, '
          f'{int((res["contact"] < C.MIN_CONTACT_A).sum())} below {C.MIN_CONTACT_A} A', flush=True)


def label(out, path):
    """MLIP and FIT exp-6 energy (kJ/mol per molecule) and gradient (per cell parameter) at every frame, and the
    shortest intermolecular contact: each molecule in its own process (label_one), merged into the frames file."""
    d = torch.load(path.replace('.pt', '_unlabelled.pt'), weights_only=False)
    fr, templates = d['frames'], d['templates']
    os.makedirs(parts_dir(path), exist_ok=True)
    names = list(dict.fromkeys(fr['name']))
    for name in names:
        if not os.path.exists(os.path.join(parts_dir(path), f'{name}.pt')):
            C.run_in_subprocess(MODULE, out, ['label_one', '--name', name, '--frames_path', path])
    n = len(fr['name'])
    for k, shape in (('e_mlip', ()), ('g_mlip', (12,)), ('e_fit', ()), ('g_fit', (12,)), ('contact', ())):
        fr[k] = torch.full((n,) + shape, float('nan'), dtype=torch.float64)
    for name in names:
        p = os.path.join(parts_dir(path), f'{name}.pt')
        if not os.path.exists(p):
            print(f'{name}: no labels (its process failed)', flush=True)
            continue
        res = torch.load(p, weights_only=False)
        for k in ('e_mlip', 'g_mlip', 'e_fit', 'g_fit', 'contact'):
            fr[k][res['index']] = res[k].double()
    torch.save(dict(frames=fr, templates=templates), path)
    print(f'{os.path.basename(path)}: {n} frames, {int(torch.isfinite(fr["e_mlip"]).sum())} with MLIP labels',
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('step', choices=['select', 'exp6', 'relax', 'frames', 'label', 'all', 'search_one', 'label_one'])
    ap.add_argument('--role', default='fit', choices=['fit', 'panel'])
    ap.add_argument('--n_fit', type=int, default=104)
    ap.add_argument('--n_panel', type=int, default=26)
    ap.add_argument('--exp6_starts', type=int, default=40)
    ap.add_argument('--relax_window', type=float, default=10.0, help='kJ/mol above the exp-6 search lowest')
    ap.add_argument('--budget_all', type=int, default=30, help='search states by FD farthest-point within 80 kJ/mol')
    ap.add_argument('--budget_low', type=int, default=30, help='the same within 20 kJ/mol')
    ap.add_argument('--slots', type=int, default=8, help='MLIP relaxation slots (exp-6 uses make_configs default)')
    ap.add_argument('--limit', type=int, default=None, help='first N molecules only (smoke runs)')
    ap.add_argument('--name')
    ap.add_argument('--energy')
    ap.add_argument('--n', type=int)
    ap.add_argument('--seeds', default=None)
    ap.add_argument('--frames_path', default=None)
    a = ap.parse_args()
    if a.step == 'label_one':
        label_one(a.out, a.frames_path, a.name)
        return
    if a.step == 'search_one':
        search_one(a.out, a.name, a.energy, a.n, a.slots or None, a.seeds)
        return
    panel = C.selection(a.out, a.n_fit, a.n_panel)
    names = [k for k, v in panel.items() if v['role'] == a.role][:a.limit]
    path = os.path.join(a.out, 'frames.pt' if a.role == 'fit' else 'frames_panel.pt')
    if a.step in ('exp6', 'all'):
        searches(a.out, names, a.exp6_starts)
    if a.step in ('relax', 'all'):
        relaxations(a.out, names, a.relax_window, a.slots)
    if a.step in ('frames', 'all'):
        frames(a.out, names, (a.budget_all, a.budget_low), path)
    if a.step in ('label', 'all'):
        label(a.out, path)


if __name__ == '__main__':
    main()
