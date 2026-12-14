"""Store files from a crystal search's prior nets (MXtalTools configs/crystal_searches/pool8x6_dec03/net_from_slim.py,
format 'net_rows/1'): the rows in the row store's own layout on disk (store_file.py), so a run seeds its store with a
straight array read and no per-row crystal build or energy call (train.py::Modeller._load_store_file).

    python -m data_processing.net_to_store shard NET.pt|DIR [...] --out_dir SHARDS --split SPLIT.tsv [--radius 0.3]
        [--window_kT 10]
    python -m data_processing.net_to_store merge SHARDS --out_dir OUT [--test_window_kT 5] [--test_per_molecule 8]
        [--test_molecules 500] [--seed 0]

SHARD (one per net file; a directory takes every *_net.pt in it). Per condition (identifier, space group, Z'):
  1. window: rows with E - E_min <= --window_kT x kT, kT the search's (the net file's kT), E_min the condition's
     lowest search minimum;
  2. coarsening (--radius r A, when r is above the net's own net_A): a greedy ball net over ALL of the condition's
     window rows, whatever their descent group, taken in ascending energy (mxtaltools crystal_search.minima.ball_net,
     FD identity metric: metric_factor with the molecule's radius of gyration molecule_rg, nearest centre image). The
     search's net was greedy within each descent group; across groups two kept rows may lie closer than its net_A,
     and this net removes them too, so anchors are about r apart over the whole condition;
  3. chart: each kept row's identity description (crystal_fd canonical form, handedness +1) to the trainer's FD
     chart point s (energies/fd_coordinates.py::FDCoordinates.from_params at the condition's space group and molecule
     radius, the chart MolecularCrystal.fd_rows_of uses), its log reference density, and its packing coefficient
     from the cell the chart maps s back to. A row with no chart point is dropped and counted;
  4. split: each molecule goes to the 'train' or 'heldout' part by the split table (columns key = identifier, smiles,
     split in train / heldout_random / heldout_scaffold; the v1 pool8_mols.tsv or a later split). A molecule missing
     from the table, or whose table SMILES differs from the one the search scored, stops the shard: the trainer's exp6
     route takes charges from the table (energy_config.exp6_smiles).
Writes SHARDS/<run>_train.pt and SHARDS/<run>_heldout.pt (store files; empty parts are written too, so a finished
task is recognised) and skips a task whose two files exist.

MERGE concatenates every shard of SHARDS into OUT/store_train.pt and OUT/store_heldout.pt (one store file each; a
molecule must have the same atoms and frame in every shard), and writes from them
  OUT/conditions.pt   cfg:molecules_path: one crystal per training molecule, its lowest-energy stored row in any group
  OUT/test.pt         cfg:test_molecules_path: --test_molecules held-out molecules drawn (seeded) from those with a row
                      within --test_window_kT of their floor in every group, at most --test_per_molecule rows each per
                      group (lowest first), the floor and window read on E + 10 x density_penalty (T 2.5), as
                      molecule_split_files.py heldout_groups
  OUT/manifest.json   provenance and counts
Both crystal files are built from the stored chart points on each molecule's stored frame and carry the stored energy
as their scored energy column (stored_scores), as a scored prior's rows do, so the trainer's prebuilt-reward readouts read
them without an energy call. The SMILES table the exp6 route needs (energy_config.exp6_smiles) is the split table.
"""
import argparse
import datetime
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import store_file as SF  # noqa: E402

NET_FORMAT = 'net_rows/1'
TRAIN_SPLITS = ('train',)
HELDOUT_SPLITS = ('heldout_random', 'heldout_scaffold')
#: Angstrom / radians: a stored row whose chart round trip moves a cell parameter further is counted as recanonicalised
ROUND_TRIP_TOL = 1e-4
TEST_T, TEST_DENSITY_COEFF = 2.5, 10.0
PART_NAMES = ('train', 'heldout')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def git_commit():
    try:
        return subprocess.check_output(['git', '-C', HERE, 'rev-parse', '--short=12', 'HEAD'], text=True).strip()
    except Exception:
        return None


def read_split(path):
    """{identifier: (split, smiles)} of a tab-separated split table with columns key, smiles, split."""
    out = {}
    with open(path) as f:
        head = f.readline().rstrip('\n').split('\t')
        ik, ism, isp = head.index('key'), head.index('smiles'), head.index('split')
        for line in f:
            p = line.rstrip('\n').split('\t')
            if len(p) > max(ik, ism, isp):
                out[p[ik]] = (p[isp], p[ism])
    return out


def empty_part():
    part = dict(format=SF.FORMAT, keys=[], molecules=[], mol_of_key=torch.zeros(0, dtype=torch.int32),
                E_min=torch.zeros(0), split=[])
    for name, dt in SF.ROW_COLUMNS:
        part[name] = torch.zeros((0, SF.CHART_WIDTH) if name == 's' else (0,), dtype=dt)
    return part


def coarsen(x, cond, E, keys, rg_of_key, radius):
    """Indices (ascending) of the greedy ball net at `radius` A over each condition's rows, all descent groups
    together, taken in ascending E (minima.ball_net; module docstring step 2)."""
    from mxtaltools.crystal_search.minima import ball_net
    order = torch.argsort(E.double(), stable=True)
    c = cond[order]
    id_keys = [tuple(keys[int(k)]) + ((1,),) for k in c.tolist()]
    kept = ball_net(x[order], id_keys, rg_of_key[c], float(radius))
    return order[kept].sort().values


def chart_points(x, sg, radius):
    """(s [n, CHART_WIDTH] float32, ok [n], log_ref [n] float32, packing-free params [n, 12], moved [n]) of identity
    descriptions x [n, 12] at handedness +1: FDCoordinates.from_params, then to_params for the cell and log reference.
    moved: rows whose chart round trip moved a parameter by more than ROUND_TRIP_TOL (canonicalised again)."""
    from energies.fd_coordinates import FDCoordinates
    n = x.shape[0]
    s = torch.zeros(n, SF.CHART_WIDTH, dtype=torch.float32)
    ok = torch.zeros(n, dtype=torch.bool)
    log_ref = torch.zeros(n, dtype=torch.float32)
    params = torch.full((n, 12), float('nan'))
    moved = torch.zeros(n, dtype=torch.bool)
    r = SF.rounded_radius(radius)
    for g in torch.unique(sg).tolist():
        rows = torch.nonzero(sg == g).flatten()
        for lo in range(0, rows.numel(), 50000):
            rr = rows[lo:lo + 50000]
            fc = FDCoordinates(int(g), r[rr])
            res = fc.from_params(x[rr].double(), torch.ones(rr.numel(), dtype=torch.float64))
            good = rr[res.ok]
            if not good.numel():
                continue
            sg_s = res.s[res.ok]
            p, h, lr = FDCoordinates(int(g), r[good]).to_params(sg_s)
            if bool((h != 1).any()):
                raise RuntimeError(f'sg {g}: a chart point maps back to handedness -1')
            ok[good] = True
            s[good, :fc.dim] = sg_s.float()
            log_ref[good] = lr.float()
            params[good] = p
            moved[good] = (p.double() - x[good].double()).abs().max(1).values > ROUND_TRIP_TOL
    return s, ok, log_ref, params, moved


def shard(net_path, split, radius=0.3, window_kT=10.0, split_path=None, net_rows=False):
    """{'train': part, 'heldout': part} store-file dicts of one net file, and its record (module docstring). net_rows:
    also {'train': [n] long, 'heldout': [n] long}, each part row's index into the net file's rows (store_forces.py)."""
    from mxtaltools.crystal_search.minima import molecule_rg
    t0 = time.time()
    net = torch.load(net_path, weights_only=False, map_location='cpu')
    if net.get('format') != NET_FORMAT:
        raise ValueError(f"{net_path}: format {net.get('format')!r}, not {NET_FORMAT}")
    keys = [tuple(k) for k in net['keys']]
    if any(int(k[2]) != 1 for k in keys):
        raise NotImplementedError(f"{net_path}: a condition with Z' != 1 (the FD chart is Z' = 1 only)")
    mols = {str(m.identifier): m for m in net['molecules']}
    absent = sorted({k[0] for k in keys} - set(mols))
    if absent:
        raise ValueError(f'{net_path}: conditions with no molecule in the file: {absent[:5]}')
    bad_hand = int((net['hand'] != 1).sum())
    if bad_hand:
        raise ValueError(f'{net_path}: {bad_hand} rows at handedness -1 (the trainer reads every Z\' = 1 row at +1)')
    no_split = sorted({k[0] for k in keys if k[0] not in split})
    if no_split:
        raise ValueError(f'{net_path}: {len(no_split)} molecules are not in the split table, e.g. {no_split[:5]}')
    smiles_off = sorted({k[0] for k in keys if str(getattr(mols[k[0]], 'smiles', '')) != split[k[0]][1]})
    if smiles_off:
        raise ValueError(f'{net_path}: {len(smiles_off)} molecules have another SMILES in the split table than the '
                         f'search scored, e.g. {smiles_off[:3]}: the exp6 route reads charges from the table')
    kT = float(net['kT'])
    cond = net['condition'].long()
    x, E = net['x'].float(), net['E'].float()
    e_min_key = torch.full((len(keys),), float('inf'))
    e_min_key = e_min_key.scatter_reduce(0, cond, net['E_min'].float(), reduce='amin')
    n_in = int(E.numel())
    in_window = torch.isfinite(E) & (E - e_min_key[cond] <= window_kT * kT)
    rows = torch.nonzero(in_window).flatten()
    rg_of_key = torch.tensor([molecule_rg(mols[k[0]]) for k in keys], dtype=torch.float64)
    radius_of_key = torch.tensor([float(mols[k[0]].radius) for k in keys], dtype=torch.float64)
    net_A = float(net['settings']['net_A'])
    t1 = time.time()
    if radius is not None and radius > net_A:
        rows = rows[coarsen(x[rows], cond[rows], E[rows], keys, rg_of_key, radius)]
    t2 = time.time()
    sg_key = torch.tensor([int(k[1]) for k in keys])
    s, ok, log_ref, params, moved = chart_points(x[rows], sg_key[cond[rows]], radius_of_key[cond[rows]])
    t3 = time.time()
    n_no_chart = int((~ok).sum())
    rows, s, log_ref, params, moved = rows[ok], s[ok], log_ref[ok], params[ok], moved[ok]
    c = cond[rows]
    mol_volume = torch.tensor([float(mols[k[0]].mol_volume) for k in keys], dtype=torch.float64)
    mult = torch.tensor([SF.sym_mult(int(k[1])) for k in keys], dtype=torch.float64)
    packing = (mol_volume[c] * mult[c] / SF.cell_volume(params)).float()
    record = dict(net=os.path.abspath(net_path), net_settings=net.get('settings'), net_record=net.get('record'),
                  energy=net.get('energy'), search=net.get('search'), identity=net.get('identity'), kT=kT,
                  mxt_commit_search=net.get('mxt_commit_search'), radius=radius, window_kT=window_kT,
                  split=None if split_path is None else os.path.abspath(split_path),
                  rows_in=n_in, rows_in_window=int(in_window.sum()), rows_net=int(ok.numel()),
                  rows_no_chart=n_no_chart, rows_recanonicalised=int(moved.sum()), rows_out=int(rows.numel()),
                  wall_s=dict(read_window=round(t1 - t0, 2), coarsen=round(t2 - t1, 2), chart=round(t3 - t2, 2)),
                  gfn_commit=git_commit())
    parts, rows_of_part = {}, {}
    for name, labels in (('train', TRAIN_SPLITS), ('heldout', HELDOUT_SPLITS)):
        key_ok = torch.tensor([split[k[0]][0] in labels for k in keys], dtype=torch.bool)
        sel = key_ok[c]
        used = torch.unique(c[sel])
        part = empty_part()
        if used.numel():
            new_of_old = torch.full((len(keys),), -1, dtype=torch.long)
            new_of_old[used] = torch.arange(used.numel())
            idents = list(dict.fromkeys(keys[int(k)][0] for k in used.tolist()))
            mol_index = {m: i for i, m in enumerate(idents)}
            part.update(keys=[keys[int(k)] for k in used.tolist()], molecules=[mols[m] for m in idents],
                        mol_of_key=torch.tensor([mol_index[keys[int(k)][0]] for k in used.tolist()], dtype=torch.int32),
                        E_min=e_min_key[used].float(), split=[split[m][0] for m in idents],
                        condition=new_of_old[c[sel]].to(torch.int32), s=s[sel], E=E[rows][sel],
                        packing=packing[sel], log_ref=log_ref[sel], group=net['group'][rows][sel].to(torch.int32))
        part['record'] = dict(record, part=name, rows=int(part['E'].numel()))
        parts[name] = part
        rows_of_part[name] = rows[sel]
    if net_rows:
        return parts, record, rows_of_part
    return parts, record


def net_files(paths):
    out = []
    for p in paths:
        out += sorted(glob.glob(os.path.join(p, '*_net.pt'))) if os.path.isdir(p) else [p]
    return out


def run_shards(paths, out_dir, split_path, radius, window_kT):
    split = read_split(split_path)
    os.makedirs(out_dir, exist_ok=True)
    for path in net_files(paths):
        run = os.path.basename(path)[:-len('_net.pt')]
        outs = {name: os.path.join(out_dir, f'{run}_{name}.pt') for name in PART_NAMES}
        if all(os.path.exists(o) for o in outs.values()):
            print(f'{run}: done before', flush=True)
            continue
        t0 = time.time()
        parts, rec = shard(path, split, radius, window_kT, split_path)
        for name, o in outs.items():
            torch.save(parts[name], o + '.tmp')
            os.replace(o + '.tmp', o)
        print(f"{run}: {rec['rows_in']:,} net rows, {rec['rows_in_window']:,} in the window, {rec['rows_net']:,} after "
              f"the {radius} A net, {rec['rows_no_chart']} without a chart point, {rec['rows_recanonicalised']} "
              f"recanonicalised; train {parts['train']['E'].numel():,}, heldout {parts['heldout']['E'].numel():,}; "
              f"{time.time() - t0:.1f} s ({rec['wall_s']})", flush=True)


def concat(parts):
    """One store-file dict of several (conditions and molecules merged by key and identifier). Raises when one
    molecule has other atoms, or atoms more than 1e-5 A apart, in two parts."""
    out = empty_part()
    key_index, mol_index = {}, {}
    cols = {name: [] for name, _ in SF.ROW_COLUMNS}
    e_min, mol_of_key, records = [], [], []
    for p in parts:
        records.append(p.get('record'))
        for m, lab in zip(p['molecules'], p['split']):
            ident = str(m.identifier)
            if ident in mol_index:
                ref = out['molecules'][mol_index[ident]]
                if not torch.equal(ref.z, m.z) or float((ref.pos - m.pos).abs().max()) > 1e-5:
                    raise ValueError(f'molecule {ident}: another frame or atoms in two shards')
                continue
            mol_index[ident] = len(out['molecules'])
            out['molecules'].append(m)
            out['split'].append(lab)
        remap = []
        for k, km, em in zip(p['keys'], p['mol_of_key'].tolist(), p['E_min'].tolist()):
            k = tuple(k)
            if k not in key_index:
                key_index[k] = len(out['keys'])
                out['keys'].append(k)
                mol_of_key.append(mol_index[str(p['molecules'][km].identifier)])
                e_min.append(em)
            else:
                e_min[key_index[k]] = min(e_min[key_index[k]], em)
            remap.append(key_index[k])
        remap = torch.tensor(remap, dtype=torch.int32)
        for name, _ in SF.ROW_COLUMNS:
            v = p[name]
            cols[name].append(remap[v.long()] if name == 'condition' and v.numel() else v)
    for name, dt in SF.ROW_COLUMNS:
        out[name] = torch.cat(cols[name]).to(dt) if cols[name] else out[name]
    out['mol_of_key'] = torch.tensor(mol_of_key, dtype=torch.int32)
    out['E_min'] = torch.tensor(e_min, dtype=torch.float32)
    out['record'] = dict(shards=records)
    return out


def _row_params(part, rows):
    """([k, 12] params, [k] sg, [k] molecule index) of rows of a store-file dict."""
    c = part['condition'][rows].long()
    sg = torch.tensor([int(k[1]) for k in part['keys']])[c]
    mi = part['mol_of_key'][c].long()
    radius = torch.tensor([float(part['molecules'][int(i)].radius) for i in mi.tolist()], dtype=torch.float64)
    params, _, _ = SF.chart_params(part['s'][rows], sg, radius)
    return params, sg, mi


def energy_target(part):
    """The energy compute the part's rows were scored with (the search's energy record 'target', e.g. 'exp6')."""
    recs = (part.get('record') or {}).get('shards') or [part.get('record') or {}]
    targets = {str(r['energy']['target']) for r in recs if r and r.get('energy')}
    if len(targets) != 1:
        raise ValueError(f'store rows scored under {sorted(targets)}: expected one energy')
    return targets.pop()


def stored_scores(batch, E, target):
    """Attach to crystals built from stored rows the analysis columns a prebuilt reward reads
    (MolecularCrystal.prebuilt_sample_to_reward): the stored energy as the energy compute's column `target`, the
    reduction penalty 0 (every chart point is a reduced cell) and lj_coeff 1 (exp6 and the MLIPs take no coefficient;
    an eLJ search's energy would need the run's). Packing and cell volume come from the built cell."""
    if target in ('elj', 'lj', 'qlj'):
        raise NotImplementedError(f'stored {target} energies carry an lj_coeff this converter does not know')
    n = int(batch.num_graphs)
    batch.add_graph_attr(torch.as_tensor(E, dtype=torch.float32).reshape(n), target)
    batch.add_graph_attr(torch.zeros(n), 'reduction_en')
    batch.add_graph_attr(torch.ones(n), 'lj_coeff')
    return batch


def _seed_energy(part):
    from energies.molecular_crystal import density_penalty
    return part['E'].double() + TEST_DENSITY_COEFF * density_penalty(part['packing'].float()).double()


def conditions_file(train, out):
    """One crystal per training molecule: its lowest stored row (seed energy) in any group."""
    e = _seed_energy(train)
    mi = train['mol_of_key'][train['condition'].long()].long()
    best = torch.full((len(train['molecules']),), -1, dtype=torch.long)
    order = torch.argsort(e, descending=True, stable=True)       # the last write per molecule is its lowest row
    best[mi[order]] = order
    rows = best[best >= 0]
    params, sg, m = _row_params(train, rows)
    batch = SF.crystal_rows([train['molecules'][int(i)] for i in m.tolist()], sg.tolist(), params,
                            [str(train['molecules'][int(i)].identifier) for i in m.tolist()])
    batch.smiles = [str(train['molecules'][int(i)].smiles) for i in m.tolist()]
    stored_scores(batch, train['E'][rows], energy_target(train))
    torch.save({'prior': batch, 'note': 'one crystal per training molecule: its lowest stored row (E + 10 x density '
                                        'wall) in any space group, built from the store file (net_to_store.py)'}, out)
    return int(rows.numel()), int((best < 0).sum())


def test_file(held, out, window_kT, per_molecule, molecules, seed):
    """heldout_groups' draw over the held-out store rows (module docstring)."""
    from mxtaltools.dataset_utils.utils import collate_data_list  # noqa: F401  (crystal_rows collates)
    e = _seed_energy(held)
    c = held['condition'].long()
    sg_key = torch.tensor([int(k[1]) for k in held['keys']])
    groups = sorted(set(sg_key.tolist()))
    floor = torch.full((len(held['keys']),), float('inf'), dtype=torch.float64).scatter_reduce(0, c, e, reduce='amin')
    du = (e - floor[c]) / TEST_T
    lo, hi = 0.55, 0.95
    ok = (du <= window_kT) & (held['packing'] >= lo) & (held['packing'] <= hi)
    mi = held['mol_of_key'][c].long()
    have = [set(mi[ok & (sg_key[c] == g)].tolist()) for g in groups]
    common = sorted(set.intersection(*have)) if have else []
    if not common:
        return 0, 0, 0
    pick = np.sort(np.random.default_rng(seed).choice(np.asarray(common), size=min(molecules, len(common)),
                                                      replace=False))
    chosen = torch.zeros(len(held['molecules']), dtype=torch.bool)
    chosen[torch.as_tensor(pick)] = True
    rows = []
    for g in groups:
        r = torch.nonzero(ok & chosen[mi] & (sg_key[c] == g)).flatten()
        r = r[np.lexsort((du[r].numpy(), mi[r].numpy()))]
        rank = torch.zeros(r.numel(), dtype=torch.long)
        for i in range(1, r.numel()):
            rank[i] = rank[i - 1] + 1 if mi[r[i]] == mi[r[i - 1]] else 0
        rows.append(r[rank < per_molecule].sort().values)
    rows = torch.cat(rows)
    params, sg, m = _row_params(held, rows)
    batch = SF.crystal_rows([held['molecules'][int(i)] for i in m.tolist()], sg.tolist(), params,
                            [str(held['molecules'][int(i)].identifier) for i in m.tolist()])
    batch.smiles = [str(held['molecules'][int(i)].smiles) for i in m.tolist()]
    stored_scores(batch, held['E'][rows], energy_target(held))
    torch.save({'prior': batch, 'note': f'held-out molecules over space groups {groups}, uniform: the same {len(pick)} '
                                        f'molecules (seed {seed}) in every group, at most {per_molecule} crystals each '
                                        f'within {window_kT:g} kT (T {TEST_T}) of the molecule floor in that group, '
                                        f'packing in ({lo}, {hi}); built from the store file (net_to_store.py)'}, out)
    return int(rows.numel()), len(pick), len(common)


def merge(shard_dir, out_dir, test_window_kT=5.0, test_per_molecule=8, test_molecules=500, seed=0):
    os.makedirs(out_dir, exist_ok=True)
    manifest = dict(created=datetime.datetime.now().isoformat(timespec='seconds'), gfn_commit=git_commit(),
                    shard_dir=os.path.abspath(shard_dir), files={})
    merged = {}
    for name in PART_NAMES:
        paths = sorted(glob.glob(os.path.join(shard_dir, f'*_{name}.pt')))
        if not paths:
            raise SystemExit(f'{shard_dir}: no *_{name}.pt shards')
        t0 = time.time()
        part = concat([torch.load(p, weights_only=False, map_location='cpu') for p in paths])
        part['record'].update(shard_files=[os.path.basename(p) for p in paths], gfn_commit=git_commit())
        out = os.path.join(out_dir, f'store_{name}.pt')
        torch.save(part, out + '.tmp')
        os.replace(out + '.tmp', out)
        merged[name] = part
        groups = sorted({int(k[1]) for k in part['keys']})
        manifest['files'][f'store_{name}'] = dict(path=out, rows=int(part['E'].numel()), conditions=len(part['keys']),
                                                  molecules=len(part['molecules']), space_groups=groups,
                                                  shards=len(paths), bytes=os.path.getsize(out),
                                                  bytes_per_row=os.path.getsize(out) / max(part['E'].numel(), 1),
                                                  wall_s=round(time.time() - t0, 1))
        print(f'{out}: {SF.describe(part)}; {os.path.getsize(out) / 2 ** 20:.1f} MiB on disk', flush=True)
    shards = merged['train']['record']['shards']
    first = next((r for r in shards if r), {})
    manifest['source'] = {k: first.get(k) for k in ('energy', 'kT', 'radius', 'window_kT', 'split', 'net_settings',
                                                     'identity', 'mxt_commit_search')}
    manifest['shard_totals'] = {k: sum(int(r.get(k, 0)) for r in shards if r)
                                for k in ('rows_in', 'rows_in_window', 'rows_net', 'rows_no_chart',
                                          'rows_recanonicalised')}
    n, missing = conditions_file(merged['train'], os.path.join(out_dir, 'conditions.pt'))
    manifest['files']['conditions'] = dict(path=os.path.join(out_dir, 'conditions.pt'), crystals=n)
    nt, nm, nc = test_file(merged['heldout'], os.path.join(out_dir, 'test.pt'), test_window_kT, test_per_molecule,
                           test_molecules, seed)
    manifest['files']['test'] = dict(path=os.path.join(out_dir, 'test.pt') if nt else None, crystals=nt,
                                     molecules=nm, eligible_molecules=nc, window_kT=test_window_kT,
                                     per_molecule=test_per_molecule, seed=seed)
    manifest['exp6_smiles'] = manifest['source'].get('split')
    with open(os.path.join(out_dir, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=1, default=str)
    print(f'conditions.pt: {n} crystals; test.pt: {nt} crystals of {nm} molecules ({nc} eligible); '
          f'manifest {os.path.join(out_dir, "manifest.json")}', flush=True)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('shard')
    s.add_argument('nets', nargs='+')
    s.add_argument('--out_dir', required=True)
    s.add_argument('--split', required=True)
    s.add_argument('--radius', type=float, default=0.3)
    s.add_argument('--window_kT', type=float, default=10.0)
    m = sub.add_parser('merge')
    m.add_argument('shard_dir')
    m.add_argument('--out_dir', required=True)
    m.add_argument('--test_window_kT', type=float, default=5.0)
    m.add_argument('--test_per_molecule', type=int, default=8)
    m.add_argument('--test_molecules', type=int, default=500)
    m.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv)
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', torch.get_num_threads())))
    if a.cmd == 'shard':
        run_shards(a.nets, a.out_dir, a.split, a.radius, a.window_kT)
    else:
        merge(a.shard_dir, a.out_dir, a.test_window_kT, a.test_per_molecule, a.test_molecules, a.seed)
    return 0


if __name__ == '__main__':
    sys.exit(main())
