"""Per-row forces for a store file (store_file.py) from the crystal search's own gradients: no energy call.

The search (MXtalTools configs/crystal_searches/pool8x6_dec03) records, for every descent state in <run>_slim.pt, the
gradient of E/kT with respect to the cell parameters it was evaluated at (``traj['grad_kT']`` [n, 12]: lengths A, angles
rad, centroid fractional, orientation rotation vector rad, in that stage's own description, before the hard cell clean).
A store row is one of those states (net_from_slim.py -> net_to_store.py), so its force on the trainer's FD chart point s
follows by the chain rule: with s = F(p) the chart map of the raw parameters p (energies/fd_coordinates.py::
FDCoordinates.from_params, which canonicalises any description) and J = dF/dp on the space group's live coordinates
(a square d x d matrix, d the chart width), dE/ds = kT J^-T (d(E/kT)/dp). J is taken by central differences of F (step
--h), so the reduction and fold choices are whatever F makes; a row whose forward and backward differences disagree (a
choice that flips within the step: a seam) gets no force.

    python -m data_processing.store_forces task NET.pt SLIM.pt --split SPLIT.tsv --radius 0.5 --window_kT 5
        --out_dir FORCES [--device cpu] [--h 1e-5] [--chunk 20000]
    python -m data_processing.store_forces attach FORCES STORE.pt OUT.pt --part train
    python -m data_processing.store_forces check NET.pt SLIM.pt --split SPLIT.tsv --config CFG.yaml [--rows 300]

TASK re-runs net_to_store.shard on the net file (the same rows, in the same order, as the store's shard of that task)
with each row's net-row index, matches every row to its slim state by (condition, start_index, stage, step) (the net
records them; an unmatched row or a matched energy off by more than E_TOL stops the task), and writes
FORCES/<run>_force.pt, format FORMAT: per part ('train', 'heldout') the force [n, CHART_WIDTH] float32 (dE/ds in kJ/mol
per chart unit, the gradient, not its negative, as build_noised_prior.py --forces stores it; chart order, 0 past the
group's width) and, for the attach step's alignment check, the row's s and E as the shard computes them. A row gets NaN
over its chart width when
  clipped    a live raw coordinate's gradient is exactly 0: the search's hard cell clean held it at its bound (a
             monoclinic beta at its upper bound is the common case), so its true slope is unknown
  moved      the raw parameters' chart point lies further than S_TOL from the row's s
  seam       a forward and a backward difference of F disagree (FLIP_REL, FLIP_ABS)
  singular   J^T is singular or the result is not finite
and the counts go in the file's record. Rows without a force take the three-point curvature kick (docs/wiki/row-store.md,
owner 2026-12-14: a stored force -> two-point, none -> three-point).

ATTACH concatenates the task files in the order of the store's record['shard_files'] (the merge's order), checks that
the rows line up (same count; every row's E equal to the store's, bit for bit), and writes OUT.pt: the store with a
'force' column. A row whose stored s differs from the task's (store_frame_repair.py rewrote it onto another frame of the
molecule, where the search's gradient does not apply) or whose stored E is NaN gets NaN, counted.

CHECK: the TASK conversion on --rows rows of one net file against autograd on the trainer's own energy at the stored s on
the stored molecule (--config: the run config whose energy the store feeds), as a relative error table. The only energy
calls this tool makes.
"""
import argparse
import datetime
import glob
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import store_file as SF  # noqa: E402
from data_processing import net_to_store as N2S  # noqa: E402

FORMAT = 'store_forces/1'
SLIM_FORMAT = 'stream_slim/1'
E_TOL = 1e-3      # kJ/mol: a store row's E against its matched slim state's f_kT x kT
S_TOL = 1e-3      # chart units: the raw parameters' chart point against the row's stored s
FLIP_REL, FLIP_ABS = 1e-3, 1e-4   # forward vs backward difference agreement, per entry of J
REASONS = ('clipped', 'moved', 'seam', 'singular')


def live_columns(sg: int):
    """The raw cell-parameter columns a Z' = 1 crystal of space group sg moves along: triclinic all 12; monoclinic
    (b unique) without alpha, gamma; orthorhombic without the three angles."""
    sg = int(sg)
    if 1 <= sg <= 2:
        return list(range(12))
    if 3 <= sg <= 15:
        return [0, 1, 2, 4] + list(range(6, 12))
    if 16 <= sg <= 74:
        return [0, 1, 2] + list(range(6, 12))
    raise NotImplementedError(f'space group {sg}: no live-column rule (triclinic, monoclinic, orthorhombic only)')


def state_key(condition, start, stage, step):
    """[n] int64 key of a descent state."""
    return ((torch.as_tensor(condition).long() * 100_000 + torch.as_tensor(start).long()) * 16
            + torch.as_tensor(stage).long()) * 1_000_000 + torch.as_tensor(step).long()


def match_states(net, net_rows, traj):
    """[n] long: the slim state of each net row; raises on an unmatched row."""
    ks = state_key(traj['condition'], traj['start_index'], traj['stage'], traj['step'])
    order = torch.argsort(ks)
    sk = ks[order]
    if bool((sk[1:] == sk[:-1]).any()):
        raise ValueError('slim: two states share (condition, start_index, stage, step)')
    kq = state_key(net['condition'][net_rows], net['start_index'][net_rows], net['stage'][net_rows],
                   net['step'][net_rows])
    pos = torch.searchsorted(sk, kq).clamp(max=max(len(sk) - 1, 0))
    found = sk[pos] == kq if len(sk) else torch.zeros(len(kq), dtype=torch.bool)
    if not bool(found.all()):
        raise ValueError(f'{int((~found).sum())} store rows have no slim state')
    return order[pos]


def chart_forces(sg, radius, p, hand, g, s_row, kT, h=1e-5, device=None):
    """([n, CHART_WIDTH] float32 dE/ds, {reason: [n] bool}) of rows of one space group: raw parameters p [n, 12], their
    handedness [n], d(E/kT)/dp g [n, 12], the rows' stored chart points s_row [n, >= d], molecule radii [n]."""
    from energies.fd_coordinates import FDCoordinates
    live = live_columns(sg)
    fc = FDCoordinates(int(sg), SF.rounded_radius(radius))
    d = fc.dim
    if len(live) != d:
        raise NotImplementedError(f'space group {sg}: chart width {d}, {len(live)} live raw columns')
    p, hand, g = p.double(), hand.double(), g.double()
    n = p.shape[0]
    why = {r: torch.zeros(n, dtype=torch.bool) for r in REASONS}
    why['clipped'] = (g[:, live] == 0).any(1)
    r0 = fc.from_params(p, hand, device=device)
    s0 = r0.s
    why['moved'] = ~r0.ok | ~((s0 - s_row[:, :d].double()).abs() <= S_TOL).all(1)
    J = torch.zeros(n, d, d, dtype=torch.float64)
    for j, k in enumerate(live):
        pp, pm = p.clone(), p.clone()
        pp[:, k] += h
        pm[:, k] -= h
        rp, rm = fc.from_params(pp, hand, device=device), fc.from_params(pm, hand, device=device)
        fwd, bwd = (rp.s - s0) / h, (s0 - rm.s) / h
        agree = ((fwd - bwd).abs() <= FLIP_REL * (fwd.abs() + bwd.abs()) + FLIP_ABS).all(1)
        why['seam'] |= ~(rp.ok & rm.ok & agree)
        J[:, :, j] = (rp.s - rm.s) / (2 * h)
    bad = why['clipped'] | why['moved'] | why['seam']
    J[bad] = torch.eye(d, dtype=torch.float64)
    sol, info = torch.linalg.solve_ex(J.transpose(1, 2), g[:, live].unsqueeze(-1))
    f = float(kT) * sol.squeeze(-1)
    why['singular'] = ~bad & ((info != 0) | ~torch.isfinite(f).all(1))
    out = torch.zeros(n, SF.CHART_WIDTH, dtype=torch.float32)
    out[:, :d] = f.float()
    none = bad | why['singular']
    out[none, :d] = float('nan')
    return out, why


def task_forces(net_path, slim_path, split, radius, window_kT, split_path=None, h=1e-5, device=None, chunk=20000):
    """{part: dict(force, s, E)}, record of one task (module docstring, TASK)."""
    t0 = time.time()
    parts, rec, net_rows = N2S.shard(net_path, split, radius, window_kT, split_path, net_rows=True)
    net = torch.load(net_path, weights_only=False, map_location='cpu')
    slim = torch.load(slim_path, weights_only=False, map_location='cpu')
    if slim.get('format') != SLIM_FORMAT:
        raise ValueError(f"{slim_path}: format {slim.get('format')!r}, not {SLIM_FORMAT}")
    if [tuple(k) for k in net['keys']] != [tuple(k) for k in slim['keys']]:
        raise ValueError(f'{net_path} and {slim_path}: other conditions')
    tr = slim['traj']
    kT = float(slim['kT'])
    if abs(kT - float(net['kT'])) > 1e-9:
        raise ValueError(f"kT {kT} in the slim, {net['kT']} in the net")
    n_all = len(tr['f_kT'])
    hand_all = torch.as_tensor(tr['handedness']).reshape(n_all, -1)[:, 0]
    out, counts = {}, {}
    t1 = time.time()
    for name, part in parts.items():
        n = int(part['E'].numel())
        force = torch.zeros(n, SF.CHART_WIDTH, dtype=torch.float32)
        why = {r: torch.zeros(n, dtype=torch.bool) for r in REASONS}
        if n:
            idx = match_states(net, net_rows[name], tr)
            e_slim = torch.as_tensor(tr['f_kT'])[idx].double() * kT
            off = (part['E'].double() - e_slim).abs()
            if float(off.max()) > E_TOL:
                raise ValueError(f'{name}: a matched slim state is {float(off.max()):.3g} kJ/mol off its row')
            sg_row = SF.key_space_groups(part)[part['condition'].long()]
            rad_row = SF.key_radius(part)[part['condition'].long()]
            p_all, g_all = torch.as_tensor(tr['params'])[idx], torch.as_tensor(tr['grad_kT'])[idx]
            h_all = hand_all[idx]
            for g_ in torch.unique(sg_row).tolist():
                rows = torch.nonzero(sg_row == g_).flatten()
                for lo in range(0, rows.numel(), chunk):
                    r = rows[lo:lo + chunk]
                    f, w = chart_forces(g_, rad_row[r], p_all[r], h_all[r], g_all[r], part['s'][r], kT, h, device)
                    force[r] = f
                    for k in REASONS:
                        why[k][r] = w[k]
        out[name] = dict(force=force, s=part['s'].clone(), E=part['E'].clone())
        counts[name] = dict(rows=n, **{k: int(v.sum()) for k, v in why.items()},
                            no_force=int(torch.isnan(force[:, 0]).sum()))
    record = dict(net=os.path.abspath(net_path), slim=os.path.abspath(slim_path), radius=radius, window_kT=window_kT,
                  split=None if split_path is None else os.path.abspath(split_path), h=h, kT=kT, counts=counts,
                  wall_s=dict(shard=round(t1 - t0, 1), forces=round(time.time() - t1, 1)),
                  gfn_commit=N2S.git_commit(), device=str(device or 'cpu'))
    return out, record


def run_task(net_path, slim_path, split_path, radius, window_kT, out_dir, h, device, chunk):
    run = os.path.basename(net_path)[:-len('_net.pt')]
    out = os.path.join(out_dir, f'{run}_force.pt')
    if os.path.exists(out):
        print(f'{run}: done before ({out})', flush=True)
        return
    os.makedirs(out_dir, exist_ok=True)
    parts, rec = task_forces(net_path, slim_path, N2S.read_split(split_path), radius, window_kT, split_path, h,
                             device, chunk)
    torch.save(dict(format=FORMAT, run=run, record=rec, **parts), out + '.tmp')
    os.replace(out + '.tmp', out)
    c = rec['counts']
    print(f"{run}: " + '; '.join(f"{k} {v['rows']:,} rows, {v['no_force']:,} without a force "
                                  f"({', '.join(f'{r} {v[r]}' for r in REASONS)})" for k, v in c.items())
          + f"; {rec['wall_s']}", flush=True)


def attach(force_dir, store_path, out_path, part='train'):
    """Write store_path with a 'force' column from the task files in force_dir (module docstring, ATTACH)."""
    if os.path.exists(out_path):
        raise SystemExit(f'{out_path} exists')
    data = SF.load(store_path)
    if data is None:
        raise SystemExit(f'{store_path} is not a store file')
    key_sg = SF.key_space_groups(data)
    shard_files = (data.get('record') or {}).get('shard_files')
    if not shard_files:
        raise SystemExit(f"{store_path}: its record names no shard_files, so the row order is unknown")
    suffix = f'_{part}.pt'
    if any(not f.endswith(suffix) for f in shard_files):
        raise SystemExit(f'{store_path}: shard files are not all *{suffix}: pass the right --part')
    n = int(data['E'].numel())
    force = torch.full((n, SF.CHART_WIDTH), float('nan'), dtype=torch.float32)
    at, rewritten, nan_e, no_force = 0, 0, 0, 0
    for f in shard_files:
        run = f[:-len(suffix)]
        tf = torch.load(os.path.join(force_dir, f'{run}_force.pt'), weights_only=False, map_location='cpu')
        if tf.get('format') != FORMAT:
            raise SystemExit(f'{run}_force.pt: format {tf.get("format")!r}')
        blk = tf[part]
        m = int(blk['E'].numel())
        if at + m > n:
            raise SystemExit(f'{run}: the task files hold more rows than the store ({n:,})')
        E = data['E'][at:at + m]
        same_e = (E == blk['E']) | torch.isnan(E)
        if not bool(same_e.all()):
            raise SystemExit(f'{run}: {int((~same_e).sum())} rows whose E differs from the store: the rows do not line up')
        moved = ~(data['s'][at:at + m] == blk['s']).all(1)
        nan_row = torch.isnan(E)
        keep = ~moved & ~nan_row
        force[at:at + m][keep] = blk['force'][keep]
        sg = key_sg[data['condition'][at:at + m].long()]
        width = torch.zeros(m, dtype=torch.long)
        for g in torch.unique(sg).tolist():
            width[sg == g] = SF.chart_dim(int(g))
        past = torch.arange(SF.CHART_WIDTH)[None, :] >= width[:, None]
        force[at:at + m][past] = 0.0
        rewritten += int((moved & ~nan_row).sum())
        nan_e += int(nan_row.sum())
        at += m
    if at != n:
        raise SystemExit(f'the task files hold {at:,} rows, the store {n:,}')
    no_force = int(torch.isnan(force[:, 0]).sum())
    data['force'] = force
    data['record'] = dict(data.get('record') or {}, forces=dict(
        source=os.path.abspath(force_dir), created=datetime.datetime.now().isoformat(timespec='seconds'),
        column='force', of='E (the search energy, kJ/mol per molecule)', wrt='s (chart order, 0 past the width)',
        units='kJ/mol per chart unit', sign='gradient dE/ds', rows=n, without_force=no_force,
        rewritten_rows=rewritten, nan_energy_rows=nan_e, gfn_commit=N2S.git_commit()))
    torch.save(data, out_path + '.tmp')
    os.replace(out_path + '.tmp', out_path)
    print(f'{out_path}: {n:,} rows, {n - no_force:,} with a force, {no_force:,} without ({rewritten:,} rewritten by '
          f'frame repair, {nan_e:,} with NaN E, the rest from the task files)', flush=True)


def check(net_path, slim_path, split_path, config, radius, window_kT, rows=300, h=1e-5, device=None, seed=0):
    """Relative error of the converted force against autograd on the run's energy at the stored s (module docstring)."""
    from energies.molecular_crystal import MolecularCrystal
    from train import energy_function_kwargs
    from utils import get_train_args
    parts, rec = task_forces(net_path, slim_path, N2S.read_split(split_path), radius, window_kT, split_path, h, device)
    part = N2S.shard(net_path, N2S.read_split(split_path), radius, window_kT, split_path)[0]['train']
    f_conv = parts['train']['force']
    has = ~torch.isnan(f_conv[:, 0])
    pick = torch.nonzero(has).flatten()
    pick = pick[torch.randperm(pick.numel(), generator=torch.Generator().manual_seed(seed))[:rows]]
    sg = SF.key_space_groups(part)[part['condition'][pick].long()]
    args = get_train_args(['--config', config])
    args.space_groups = sorted(set(sg.tolist()))
    ef = MolecularCrystal(**energy_function_kwargs(args, 'cpu'))
    T = float(args.energy_config.temperature)
    tmpl = SF.condition_templates(part)
    x = SF.pack(ef.fd_layout, part['s'][pick], sg).clone().requires_grad_(True)
    with torch.enable_grad(), ef.allow_unreferenced(), ef.capture_mol_energy() as got:
        _, b = ef.batched_analyze_crystal_batch(x, tmpl.subsample_new_batch(part['condition'][pick].long()),
                                                T * torch.ones(len(pick)), return_batch=True, keep_grads=True)
        ga, = torch.autograd.grad(torch.cat([e.reshape(-1) for e in got]).sum(), x)
    e_off = float((b.mol_energy.double().flatten() - part['E'][pick].double()).abs().max())
    rel, ab, mag = [], [], []
    for g in torch.unique(sg).tolist():
        r = torch.nonzero(sg == g).flatten()
        d = SF.chart_dim(g)
        fa = ga[r][:, ef.fd_layout.slots[g]].double()
        fc = f_conv[pick][r][:, :d].double()
        ab.append((fc - fa).norm(dim=1))
        mag.append(fa.norm(dim=1))
        rel.append(ab[-1] / mag[-1].clamp_min(1e-6))
    qs = torch.tensor([0.5, 0.9, 0.99, 1.0], dtype=torch.float64)
    print(f"{os.path.basename(net_path)}: train rows {rec['counts']['train']}")
    print(f'converted force against autograd on the run energy at the stored s, {len(pick)} rows with a force (seed '
          f'{seed}); live energy vs stored E max |diff| {e_off:.2e} kJ/mol. Quantiles over rows:')
    print(f'  {"quantity":<44} {"P50":>9} {"P90":>9} {"P99":>9} {"max":>9}')
    out = {}
    for name, v in (('|autograd| (kJ/mol per chart unit)', torch.cat(mag)),
                    ('|converted - autograd| (kJ/mol per chart unit)', torch.cat(ab)),
                    ('|converted - autograd| / |autograd|', torch.cat(rel))):
        q = torch.quantile(v, qs).tolist()
        out[name] = q
        print(f'  {name:<44} ' + ' '.join(f'{x:>9.2e}' for x in q))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('task')
    t.add_argument('net')
    t.add_argument('slim')
    t.add_argument('--split', required=True)
    t.add_argument('--radius', type=float, required=True)
    t.add_argument('--window_kT', type=float, required=True)
    t.add_argument('--out_dir', required=True)
    t.add_argument('--h', type=float, default=1e-5)
    t.add_argument('--device', default=None)
    t.add_argument('--chunk', type=int, default=20000)
    a_ = sub.add_parser('attach')
    a_.add_argument('force_dir')
    a_.add_argument('store')
    a_.add_argument('out')
    a_.add_argument('--part', default='train', choices=list(N2S.PART_NAMES))
    c = sub.add_parser('check')
    c.add_argument('net')
    c.add_argument('slim')
    c.add_argument('--split', required=True)
    c.add_argument('--config', required=True)
    c.add_argument('--radius', type=float, required=True)
    c.add_argument('--window_kT', type=float, required=True)
    c.add_argument('--rows', type=int, default=300)
    c.add_argument('--h', type=float, default=1e-5)
    c.add_argument('--device', default=None)
    a = ap.parse_args(argv)
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', torch.get_num_threads())))
    if a.cmd == 'task':
        run_task(a.net, a.slim, a.split, a.radius, a.window_kT, a.out_dir, a.h, a.device, a.chunk)
    elif a.cmd == 'attach':
        attach(a.force_dir, a.store, a.out, a.part)
    else:
        check(a.net, a.slim, a.split, a.config, a.radius, a.window_kT, a.rows, a.h, a.device)
    return 0


if __name__ == '__main__':
    sys.exit(main())
