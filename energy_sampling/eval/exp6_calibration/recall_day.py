"""Search recall of an exp-6 parameter set against the Day group's saturated landscapes (exp-6 only, CPU).

Question: does a random-start exp-6 search find the low exp-6 minima of a molecule, and after how many starts?
The reference is independent of our search: the Day group's FIT+DMA landscape (Taylor, Butler & Day 2025; every
structure from a saturated CrystalPredictor search, D:/crystal_datasets/day1000_fitdma), in the 26 Day space groups,
each structure relaxed under the exp-6 set. Per molecule (Day stem):

  prepare    Day structures within --day_window kJ/mol of the landscape's lowest FIT+DMA energy (at most --cap,
             lowest first), ingested at Z' = 1 in Day's group (structures.day_structures' route). One rigid molecule
             per stem: the lowest structure's. Each structure's parameters are put on that molecule and the search's
             own build is checked against the CIF (structures.check: largest change among the 30 shortest
             intermolecular distances, dmax); a structure over MAX_DMAX is dropped. One search name per space group,
             <stem>_sg<sg>, all sharing the molecule.
  reference  every kept structure relaxed and polished under exp-6 (a seeds run per group, tag 'dayref')
  search     --n random starts per group present in the reference, polished (tag 'recall'); same molecule file
  readout    per group, the reference and search minima together grouped into basins (basins.basins: symmetry-aware
             FD < 0.05 A, energy within 0.1 kT); in MIRROR_IN_GROUP a crystal and its mirror image are one basin
             (mirror_labels). Energies are exp-6 kJ/mol per molecule above the lowest minimum
             either side found in any group of the stem. A reference basin within --window is FOUND at budget n when
             a search minimum in it came from one of the group's first n starts. Also: in-window search basins with
             no reference member (minima Day's FIT+DMA landscape does not lead to under exp-6).

Recall here is coverage of exp-6's own landscape. Recall of MACE-CSP's minima is about this times the round trip's
keep rate (exp6-calibration-2026-12-02: 94.9% for tuned_v2), if the two are independent.

usage (CPU; CUDA_VISIBLE_DEVICES=-1):
    python -m eval.exp6_calibration.recall_day OUT PARAMS_JSON {prepare,reference,search,compute,readout,all}
        [--stems a,b] [--n 200] [--day_window 20] [--cap 200] [--window 10] [--threads 4] [--worker K --workers W]
OUT is a new folder (or one this script made); every step resumes from what exists. 'compute' = reference then search;
with --workers W, worker K takes every W-th of a stem's space groups (prepare needs the CSD Python API and runs
locally; the rest runs anywhere the folder is).
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from eval.exp6_calibration import common as C

# the 20 Day molecules of mace_day_check (MACE-CSP against the DFT-corrected landscapes), none in the exp-6 fit
STEMS = ('debfoi', 'keqsoq', 'vanlax', 'ocydeo', 'tifxov', 'magxav', 'txctdd', 'waptow', 'spirdo', 'ruhtev',
         'backey', 'hermib', 'eqixei', 'ticjeu', 'fafkom', 'gilxad', 'pigwek', 'caxpun', 'cpflur', 'izalom')
EXP6_Z = {1, 6, 7, 8, 9}  # exp-6 FIT typing covers H, C, N, O, F
MAX_DMAX = 0.1  # A: a seed whose search build moves an intermolecular distance of its CIF by more is dropped
BUDGETS = (10, 30, 100, 300, 1000, 2000)
# Day groups whose mirror image is in the same group and setting: the Sohncke groups whose operations are unchanged by
# (W, w) -> (W, -w) (every translation 0 or 1/2). The other Sohncke groups (76, 96, 145, 154, 169) send a crystal's
# mirror image to their enantiomorph; in the non-Sohncke groups the mirror image is the same crystal.
MIRROR_IN_GROUP = (1, 4, 5, 18, 19, 20)


def names_of(out, stem):
    panel = json.load(open(os.path.join(out, 'panel.json')))
    return [n for n, v in panel.items() if v['stem'] == stem]


def prepare(out, stem, day_window, cap):
    """Seeds and molecule files of one stem; its panel.json entries. Returns the stem's names."""
    from eval.day_bench.day_landscape import block_to_atoms
    from eval.exp6_calibration import structures as S
    from eval.exp6_recall.mirror_test import clean
    path = os.path.join(out, 'panel.json')
    panel = json.load(open(path)) if os.path.exists(path) else {}
    if any(v['stem'] == stem for v in panel.values()) or os.path.exists(os.path.join(out, f'{stem}_skipped.json')):
        return names_of(out, stem) if any(v['stem'] == stem for v in panel.values()) else []
    t = time.time()
    try:
        from ccdc import io as ccdc_io
        from eval.day_bench.day_landscape import family_smiles
        smiles = family_smiles(ccdc_io.EntryReader('CSD'), stem.upper())
    except (ImportError, KeyError):
        smiles = None
    ids = S._day_ids(stem)
    e0 = min(e for _, e in ids.values())
    chosen = sorted((i for i, (sg, e) in ids.items() if sg in C.SGS and e - e0 <= day_window),
                    key=lambda i: ids[i][1])[:cap]
    blocks = S._day_blocks(stem, chosen)
    got, dropped = [], []
    for i in chosen:
        atoms = block_to_atoms(blocks[i])
        row, r = S._ingest(atoms, smiles, i, ids[i][0])
        if row is None:
            dropped.append((i, f'ingest ok={r.ok} sg={r.sg} zp={r.z_prime}'))
            continue
        got.append((i, row, atoms))
    if not got or not set(int(z) for z in got[0][1].z.tolist()) <= EXP6_Z:
        why = 'no structure ingested' if not got else 'elements outside exp-6 typing'
        json.dump(dict(reason=why, dropped=dropped), open(os.path.join(out, f'{stem}_skipped.json'), 'w'))
        print(f'{stem}: skipped ({why})', flush=True)
        return []
    ref = got[0][1]
    seeds, info = {}, {}
    for i, row, atoms in got:
        sg = int(row.sg_ind)
        name = f'{stem}_sg{sg}'
        S.write_seed_set(name, ref, out)  # the stem's one molecule, under this group's name
        seed = clean(row)
        seed.identifier = name
        chk = S.check(name, seed, atoms, out)
        if chk['dmax_search'] > MAX_DMAX or not chk['key_match']:
            dropped.append((i, f"search build dmax {chk['dmax_search']:.3f} A, key {chk['key_match']}"))
            continue
        seeds.setdefault(name, []).append(seed)
        info.setdefault(name, []).append(dict(id=i, fit_dma_kJ=ids[i][1] - e0, dmax=chk['dmax_search']))
    for name, rows in seeds.items():
        torch.save(rows, os.path.join(out, f'{name}_day_seeds.pt'))
        panel[name] = dict(stem=stem, sg=int(rows[0].sg_ind), mol=f'{name}_mol.pt', smiles=smiles, day=info[name])
    json.dump(panel, open(path, 'w'), indent=1)
    json.dump(dict(dropped=dropped), open(os.path.join(out, f'{stem}_dropped.json'), 'w'), indent=1)
    print(f'{stem}: {sum(map(len, seeds.values()))} of {len(chosen)} Day structures kept in {len(seeds)} groups '
          f'({len(dropped)} dropped), {time.time() - t:.0f} s', flush=True)
    return list(seeds)


def config(out, name, params, mode, n=0):
    rec = json.load(open(os.path.join(out, 'panel.json')))[name]
    seeds = os.path.join(out, f'{name}_day_seeds.pt') if mode == 'seeds' else None
    tag = 'dayref' if mode == 'seeds' else 'recall'
    _, c = C.search_config(name, rec['sg'], 'exp6', out, n, exp6={'params': os.path.abspath(params),
                                                                   'charges': 'mmff'},
                           mode=mode, seeds=seeds, tag=tag)
    c['device'] = 'cpu'
    c['run_name'] = f'{name}_exp6_{mode}_{tag}'
    return c


def run(out, name, params, mode, n=0):
    from eval.exp6_recall.mirror_test import run as run_search
    c = config(out, name, params, mode, n)
    t = time.time()
    done = os.path.exists(os.path.join(out, c['run_name'] + '_minima.pt'))
    m, s = run_search(c)
    if not done:
        print(f"{c['run_name']}: {len(m)} minima from {len(s)} rows, {time.time() - t:.0f} s", flush=True)
    return m, s


def mirror_labels(sg, mol, rows):
    """Basin label [n] of each row (RT.labels' grouping) with a crystal and its mirror image one structure, and
    whether plain FD was used. In MIRROR_IN_GROUP the mirror image (every atom inverted through the origin,
    mirror_test.mirrored) is a crystal of the same group in the same setting with the same energy, but FD tells the
    two apart: rows and their mirrors are labelled together, and a basin joins the basin of its members' mirrors.
    Elsewhere the labels are RT.labels' own."""
    from eval.exp6_calibration.evaluate import symmetric_or_plain
    from eval.exp6_calibration import roundtrip as RT
    from eval.exp6_recall.mirror_test import mirrored
    if int(sg) not in MIRROR_IN_GROUP:
        (lab, _), plain = symmetric_or_plain(RT.labels, sg, mol, rows)
        return np.asarray(lab), plain
    n = len(rows)
    (lab, _), plain = symmetric_or_plain(RT.labels, sg, mol, list(rows) + mirrored(rows, int(sg)))
    lab = np.asarray(lab)
    parent = {int(b): int(b) for b in lab}

    def find(b):
        while parent[b] != b:
            parent[b] = parent[parent[b]]
            b = parent[b]
        return b

    for i in range(n):
        parent[find(int(lab[i]))] = find(int(lab[n + i]))
    roots = np.array([find(int(b)) for b in lab])
    return roots[:n], plain


def group_basins(out, mol, sg, ref, srch, e0, window, fold=True):
    """In-window basins of one group: reference rows ``ref`` and search rows ``srch`` [(row, first start)] grouped
    together; energies in kJ/mol above ``e0``."""
    from eval.exp6_calibration.evaluate import symmetric_or_plain
    from eval.exp6_calibration import roundtrip as RT
    from eval.exp6_recall.mlip_basins import E
    rows = ref + [x for x, _ in srch]
    if fold:
        lab, plain = mirror_labels(sg, os.path.join(out, mol), rows)
    else:
        (lab, _), plain = symmetric_or_plain(RT.labels, sg, os.path.join(out, mol), rows)
        lab = np.asarray(lab)
    e = np.array([E(x, 'exp6') for x in rows]) - e0
    nr = len(ref)
    basins = []
    for b in sorted(set(lab.tolist()), key=lambda b: float(e[lab == b].min())):
        idx = np.flatnonzero(lab == b)
        if float(e[idx].min()) > window:
            continue
        in_ref = bool((idx < nr).any())
        starts = [srch[i - nr][1] for i in idx if i >= nr]
        basins.append(dict(e_kJ=float(e[idx].min()), reference=in_ref,
                           first_start=int(min(starts)) if starts else None))
    return basins, plain


def load_group(out, name, n_day):
    """(reference minima, [(search minimum, earliest start reaching it)], starts) of one group; None if not run."""
    from eval.exp6_recall.mirror_test import paired_minima
    base = os.path.join(out, f'{name}_exp6_')
    if not (os.path.exists(base + 'seeds_dayref_minima.pt') and os.path.exists(base + 'search_recall_minima.pt')):
        return None
    rm = list(torch.load(base + 'seeds_dayref_minima.pt', weights_only=False))
    rs = list(torch.load(base + 'seeds_dayref.pt', weights_only=False))
    ref = [x for x in paired_minima(rm, rs, n_day) if x is not None]
    sm = list(torch.load(base + 'search_recall_minima.pt', weights_only=False))
    ss = list(torch.load(base + 'search_recall.pt', weights_only=False))
    first = {}  # minimum id -> earliest start index reaching it
    for s in ss:
        if 'minimum_id' in s.keys() and int(s.minimum_id) >= 0 and int(s.start_index) >= 0:
            k = int(s.minimum_id)
            first[k] = min(first.get(k, 10 ** 9), int(s.start_index))
    srch = [(x, first.get(int(x.minimum_id), 10 ** 9)) for x in sm]
    n_starts = len({int(s.start_index) for s in ss if int(s.start_index) >= 0})
    return ref, srch, n_starts


def readout(out, stem, window, fold=True):
    from eval.exp6_recall.mlip_basins import E
    panel = json.load(open(os.path.join(out, 'panel.json')))
    groups = {}
    for name in names_of(out, stem):
        g = load_group(out, name, len(panel[name]['day']))
        if g is None:
            return None
        groups[name] = g + (len(panel[name]['day']),)
    e_all = [E(x, 'exp6') for ref, srch, _, _ in groups.values() for x in ref + [x for x, _ in srch]]
    e0 = min(e_all)
    res = dict(stem=stem, mirror_fold=fold, groups={})
    for name, (ref, srch, n_starts, n_day) in groups.items():
        basins, plain = group_basins(out, panel[name]['mol'], panel[name]['sg'], ref, srch, e0, window, fold)
        res['groups'][name] = dict(sg=panel[name]['sg'], day_structures=n_day, reference_minima=len(ref),
                                   search_minima=len(srch), starts=n_starts, plain_fd=plain, basins=basins)
    json.dump(res, open(os.path.join(out, f'{stem}_recall.json'), 'w'), indent=1)
    return res


def summary(out, stems, window):
    rows = [json.load(open(os.path.join(out, f'{s}_recall.json'))) for s in stems
            if os.path.exists(os.path.join(out, f'{s}_recall.json'))]
    if not rows:
        return
    n = min(g['starts'] for r in rows for g in r['groups'].values())
    budgets = [b for b in BUDGETS if b <= n] + ([n] if n not in BUDGETS else [])
    print(f'\nSearch recall of exp-6 reference basins (Day FIT+DMA structures relaxed under exp-6) within {window:g} '
          f'kJ/mol of the stem\'s lowest exp-6 minimum, by random starts per space group; {len(rows)} Day molecules, '
          f'none in the fit. New: in-window search basins no Day structure relaxed into.')
    print(f'{"molecule":9s} {"groups":>6s} {"ref basins":>10s} ' + ' '.join(f'{"@" + str(b):>6s}' for b in budgets)
          + f' {"lowest@" + str(n):>10s} {"new":>5s}')
    tot = np.zeros(len(budgets))
    tot_ref = tot_new = low_found = 0
    for r in rows:
        bs = [b for g in r['groups'].values() for b in g['basins']]
        ref = [b for b in bs if b['reference']]
        found = [sum(1 for b in ref if b['first_start'] is not None and b['first_start'] < k) for k in budgets]
        lowest = min(ref, key=lambda b: b['e_kJ']) if ref else None
        lf = lowest is not None and lowest['first_start'] is not None
        new = sum(1 for b in bs if not b['reference'])
        tot += np.array(found)
        tot_ref += len(ref)
        tot_new += new
        low_found += lf
        print(f'{r["stem"]:9s} {len(r["groups"]):6d} {len(ref):10d} ' + ' '.join(f'{f:6d}' for f in found)
              + f' {"yes" if lf else "no":>10s} {new:5d}')
    print(f'{"all":9s} {"":6s} {tot_ref:10d} ' + ' '.join(f'{f / max(tot_ref, 1):6.0%}' for f in tot)
          + f' {low_found:>6d}/{len(rows):<3d} {tot_new:5d}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('params')
    ap.add_argument('step', choices=['prepare', 'reference', 'search', 'compute', 'readout', 'all'])
    ap.add_argument('--stems', default=None)
    ap.add_argument('--n', type=int, default=200, help='random starts per space group')
    ap.add_argument('--day_window', type=float, default=20.0, help='Day structures within this of the FIT+DMA lowest')
    ap.add_argument('--cap', type=int, default=200, help='at most this many Day structures per molecule')
    ap.add_argument('--window', type=float, default=10.0, help='kJ/mol above the lowest exp-6 minimum')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--workers', type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    stems = a.stems.split(',') if a.stems else list(STEMS)
    for stem in stems:
        if a.step in ('prepare', 'all'):
            prepare(a.out, stem, a.day_window, a.cap)
        mine = (names_of(a.out, stem) if os.path.exists(os.path.join(a.out, 'panel.json')) else [])[a.worker::a.workers]
        if a.step in ('reference', 'compute', 'all'):
            for name in mine:
                run(a.out, name, a.params, 'seeds')
        if a.step in ('search', 'compute', 'all'):
            for name in mine:
                run(a.out, name, a.params, 'search', a.n)
        if a.step in ('readout', 'all'):
            readout(a.out, stem, a.window)
    if a.step in ('readout', 'all'):
        summary(a.out, stems, a.window)


if __name__ == '__main__':
    main()
