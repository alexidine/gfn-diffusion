"""P1 searches of one rigid molecule in boxes of N molecules, and their readout against a check set.

Search: an MXtalTools streaming search (``run_search.crystal_search``) in space group P1 at Z' = N, every unit at
handedness +1 (cfg ``init_keep_handedness``), under exp-6 tuned_v2 with MMFF charges and the cutoff envelope
(``EXP6``), with the exp-6 recall stages (``eval/exp6_recall/make_configs.py::stages``: Rprop, then per-row BFGS) and
the Newton polish to minima with Hessians (cfg ``minima``). The search's own minimum library compares parameter
vectors under a key of molecule, group, Z' and hands, so at N > 1 it does not recognise one crystal under relabelled
molecules or another box basis, and its minima file holds repeats; the readout decides identity afterwards.

Check set (``check_set``): the reference crystals a readout matches against, each with its exp-6 energy (kJ/mol per
molecule) and a label: the converged space-group minima of a reference file and any further crystals (e.g. P1 minima
reached from space-group saddles), deduplicated by ``same``.

Identity (``same``): two crystals of the molecule are one when their envwise RDF fingerprints (``p1_rows.rdfs``) are
within ``MATCH_RDF`` in ``rdf_distance_matrix`` and their energies within ``MATCH_DE``. On coumarin (2026-12-14, 633
relaxed Day structures) every pair under 0.01 was within 0.05 kJ/mol, and pairs of distinct minima were about 0.2 and
more apart; the a(k) boxes of one crystal are 1e-5 apart.

Readout (``readout``): every start's output row is fingerprinted and given the nearest check-set crystal it matches,
else grouped with the other unmatched rows (lowest energy first); per run it prints the polish statuses, the
check-set minima found within the first n starts by energy band, the first start reaching the lowest crystal and each
labelled one, and the new minima with the space group and Z' spglib reads off them.

usage (from energy_sampling, MXtalTools on PYTHONPATH):
    python -m eval.p1_search.search make NAME N N_STARTS OUT_DIR MOL_ROW_FILE [--seeds FILE] [--slots S] [--tag T]
    python -m eval.p1_search.search run CONFIG.yaml
    python -m eval.p1_search.search readout OUT_DIR RUN CHECK_SET.pt
"""
import argparse
import os
import sys

import torch
import yaml

EXP6 = dict(params='energies/exp6_params/tuned_v2.json', charges='mmff', envelope=1.0)
MATCH_RDF = 0.05  # rdf_distance_matrix units
MATCH_DE = 0.05  # kJ/mol per molecule
BANDS = ((0.0, 2.0), (2.0, 5.0), (5.0, 10.0))  # kJ/mol per molecule above the check set's lowest
STARTS = (10, 30, 100, 300, 1000, 3000, 10000, 30000)
# A (cfg min_intermolecular_contact): rows nearer are dropped before the polish. Coumarin, 100 random starts of 4
# (2026-12-15): three jammed rows of interpenetrating molecules at 1.23-1.27 A ended 4,700-5,200 kJ/mol per molecule
# above the lowest minimum; every other end and every space-group minimum had its closest pair at >= 2.03 A.
MIN_CONTACT_A = 1.6
# share of the card's memory a local search may hold: the allocator then raises out-of-memory (the stream search halves
# its rows per call) instead of spilling into Windows shared GPU memory; owner, 2026-12-15: never 100% of the card,
# never into shared memory (a 128-row local relax took the machine to 15.9 of 16.3 GB)
GPU_FRACTION = 0.4


def exp6_kwargs():
    return dict(EXP6, params=os.path.abspath(EXP6['params']))


def config(name: str, n_molecules: int, n_starts: int, out_dir: str, mol_path: str, seeds=None, slots: int = 100,
           trajectories: bool = False, tag: str = '', device: str = 'cuda') -> tuple:
    """(run name, config dict) of a P1 search of ``n_molecules`` units of the molecule in ``mol_path`` (identifier
    ``name``); ``n_starts`` random starts (0 with ``seeds``: only the seeds, polished)."""
    from eval.exp6_recall.make_configs import KT, POLISH_TOL, stages
    run = f'{name}_p1_N{n_molecules}' + (f'_{tag}' if tag else '')
    opt = []
    for st in stages('exp6'):
        opt.append(dict(st, exp6_kwargs=exp6_kwargs()))
    stream = dict(slots=int(slots), check_every=5, seeds=seeds, stop_p=None, stop_band_kT=4.0)
    if trajectories:
        stream['trajectories'] = {'every': 1}
    c = dict(device=device, mol_path=mol_path, dataset_path=None, target_path=None, out_dir=out_dir, run_name=run,
             target_identifier=None, save_trajs=False, init_sample_method='random', init_reduced=True,
             init_keep_handedness=True, force_restart_run=False, mol_seed=0, opt_seed=1000000000, sampling_mode='all',
             mols_to_sample=1, num_samples=int(n_starts), sgs_to_search=[1], zp_to_search=[int(n_molecules)],
             batch_size=int(slots), grow_batch_size=False, init_target_cp='std', oom_ceiling=False,
             min_intermolecular_contact=MIN_CONTACT_A,
             minima=dict(kT=KT['exp6'], capture_d2=9.0, tol=POLISH_TOL['exp6']), stream=stream, opt=opt)
    return run, c


def write_molecule(row, out_dir: str, name: str) -> str:
    """Write ``<out_dir>/<name>_mol.pt`` from a crystal row's molecule (``exp6_calibration.structures.write_seed_set``;
    it refuses to overwrite another geometry); returns the path."""
    from eval.exp6_calibration.structures import write_seed_set
    write_seed_set(name, row, out_dir)
    return os.path.join(out_dir, f'{name}_mol.pt')


def gpu_cap(fraction: float = GPU_FRACTION):
    """Cap this process at ``fraction`` of the card's memory; refuse when less than that is free now (the cap does not
    create memory: what other processes hold is not available)."""
    free, total = torch.cuda.mem_get_info()
    if free < fraction * total:
        raise RuntimeError(f'GPU: {free / 2 ** 30:.1f} GB free of {total / 2 ** 30:.1f}; this job may take '
                           f'{fraction * total / 2 ** 30:.1f} ({fraction:.0%}). Not started.')
    torch.cuda.set_per_process_memory_fraction(fraction)
    print(f'GPU: capped at {fraction:.0%} of {total / 2 ** 30:.1f} GB; {free / 2 ** 30:.1f} GB free at start', flush=True)


def run(config_path: str, gpu_fraction: float = GPU_FRACTION):
    from mxtaltools.crystal_search import run_search
    c = yaml.safe_load(open(config_path))
    if str(c.get('device', '')).startswith('cuda'):
        gpu_cap(gpu_fraction)
    run_search.crystal_search(run_search.dict2namespace(c))


def fingerprints(rows, device='cuda') -> torch.Tensor:
    """[n, channels, bins] envwise RDFs of crystal rows of one molecule, in row order; rows are batched with others of
    the same Z' and attribute set (collation needs both equal)."""
    import p1_rows as P1
    kinds = {}
    for i, r in enumerate(rows):
        kinds.setdefault((int(r.z_prime), tuple(sorted(r.keys()))), []).append(i)
    out = [None] * len(rows)
    for idx in kinds.values():
        for c0 in range(0, len(idx), 512):
            part = idx[c0:c0 + 512]
            fp = P1.rdfs([rows[i].clone().to(device) for i in part], True).cpu()
            for j, i in enumerate(part):
                out[i] = fp[j]
    return torch.stack(out)


def same(fa, ea, fb, eb) -> torch.Tensor:
    """[na, nb] bool: crystals a and b are one (``MATCH_RDF``, ``MATCH_DE``)."""
    from mxtaltools.crystal_search.coordinator import rdf_distance_matrix
    D = rdf_distance_matrix(fa, fb)
    return (D < MATCH_RDF) & ((ea[:, None] - eb[None, :]).abs() < MATCH_DE)


def group(f, e) -> torch.Tensor:
    """[n] long: identity groups of crystals by ``same``, the lowest energy of each group first; a row joins the
    first group whose leader it matches."""
    order = torch.argsort(e)
    lab = torch.full((len(e),), -1, dtype=torch.long)
    leaders = []
    for i in order.tolist():
        if leaders:
            hit = same(f[i:i + 1], e[i:i + 1], f[leaders], e[leaders])[0]
            if bool(hit.any()):
                lab[i] = lab[leaders[int(torch.nonzero(hit)[0])]]
                continue
        lab[i] = len(leaders)
        leaders.append(i)
    return lab


def check_set(sg_minima_path: str, extra=(), out: str = None) -> dict:
    """The check set: the converged representative of each identity basin in ``sg_minima_path`` (a dict with
    minima, src (per row: e, basin, status, source, id), reps; as eval/p1_search's coumarin first step writes) plus
    the crystals in ``extra`` ((row, e, label) tuples), deduplicated by ``same``. Returns and optionally saves
    dict(rows, e, label, fp); a basin's label names its experimental entries."""
    A = torch.load(sg_minima_path, weights_only=False)
    rows, e, lab = [], [], []
    for k in A['reps']:
        s = A['src'][k]
        if s['status'] != 1:
            continue
        exp = sorted(t['id'] for t in A['src'] if t['basin'] == s['basin'] and t['source'] == 'exp')
        rows.append(A['minima'][k].cpu())
        e.append(s['e'])
        lab.append(f"sg{s['sg']}" + (' exp ' + '/'.join(exp) if exp else ''))
    for r, en, la in extra:
        rows.append(r.cpu())
        e.append(float(en))
        lab.append(la)
    e = torch.tensor(e, dtype=torch.float64)
    fp = fingerprints(rows)
    g = group(fp, e)
    groups = [[i for i in range(len(rows)) if g[i] == j] for j in range(int(g.max()) + 1)]
    keep = [min(m, key=lambda i: float(e[i])) for m in groups]
    labels = ['; '.join(sorted({lab[i] for i in m})) for m in groups]  # a merged crystal keeps every member's label
    res = dict(rows=[rows[i] for i in keep], e=e[keep], label=labels, fp=fp[keep])
    if out:
        torch.save(res, out)
    return res


def load_run(out_dir: str, run_name: str):
    """(rows, minima rows, effort dict) of a finished stream run."""
    import json
    rows = list(torch.load(os.path.join(out_dir, run_name + '.pt'), weights_only=False))
    minima = list(torch.load(os.path.join(out_dir, run_name + '_minima.pt'), weights_only=False))
    effort = json.load(open(os.path.join(out_dir, run_name + '_stream_effort.json')))
    return rows, minima, effort


def checks(rows, seeds=None, device='cuda') -> dict:
    """The smoke's tests on a run's output rows: every hand of a random start +1 (a seed keeps its own hands: an
    expanded crystal's units related by an improper operation carry -1); every row rescores (StageEnergy, as the
    polish evaluates) at its reported energy; with ``seeds`` (the seed rows, start index -(j+1) for seed j), each
    seed's output row is its own crystal: fingerprint distance and energy difference to its seed."""
    from mxtaltools.crystal_search.minima import StageEnergy
    from eval.exp6_recall.make_configs import KT
    out = {}
    drawn = [r for r in rows if int(r.start_index) >= 0]
    if drawn:
        hands = torch.cat([r.aunit_handedness.reshape(-1)[:int(r.z_prime)].float() for r in drawn])
        out['random_start_hands_all_plus'] = bool((hands == 1).all())
    E = StageEnergy(rows, 'exp6', KT['exp6'], exp6_kwargs=exp6_kwargs(), device=device, chunk=64)
    x = torch.stack([r.full_cell_parameters().reshape(-1) for r in rows]).double()
    fresh = E.f(x, torch.arange(len(rows))) * KT['exp6']
    rep = torch.tensor([float(r.minimum_f) for r in rows], dtype=torch.float64) * KT['exp6']
    ok = torch.isfinite(rep)
    out['rescore_max_abs_kJ'] = float((fresh - rep)[ok].abs().max()) if bool(ok.any()) else float('nan')
    out['rows_without_energy'] = int((~ok).sum())
    if seeds is not None:
        idx = [int(r.start_index) for r in rows]
        pairs = [(-(i + 1), s) for i, s in enumerate(seeds)]
        got = [(rows[idx.index(k)], s) for k, s in pairs if k in idx]
        from mxtaltools.crystal_search.coordinator import rdf_distance_matrix
        fo = fingerprints([g for g, _ in got], device)
        fs = fingerprints([s for _, s in got], device)
        eo = torch.tensor([float(g.minimum_f) * KT['exp6'] for g, _ in got], dtype=torch.float64)
        Es = StageEnergy([s for _, s in got], 'exp6', KT['exp6'], exp6_kwargs=exp6_kwargs(), device=device, chunk=64)
        es = Es.f(torch.stack([s.full_cell_parameters().reshape(-1) for _, s in got]).double(),
                  torch.arange(len(got))) * KT['exp6']
        out['seed_rows_returned'] = len(got)
        out['seed_rdf_to_own'] = [round(v, 5) for v in rdf_distance_matrix(fo, fs).diagonal().tolist()]
        out['seed_dE_kJ'] = [round(v, 4) for v in (eo - es).tolist()]
    return out


def readout(out_dir: str, run_name: str, check_path: str, device='cuda') -> dict:
    """Match a run's output rows to the check set and print the run's tables; returns the per-row assignment."""
    from eval.exp6_recall.make_configs import KT
    from mxtaltools.crystal_building.p1_expansion import box_symmetry, primitive_content
    from mxtaltools.constants.space_group_info import SYM_OPS
    rows, minima, effort = load_run(out_dir, run_name)
    C = torch.load(check_path, weights_only=False)
    rows = [r for r in rows if int(r.start_index) >= 0]  # random starts only
    rows.sort(key=lambda r: int(r.start_index))
    status = torch.tensor([int(r.polish_status) for r in rows])
    e = torch.tensor([float(r.minimum_f) for r in rows], dtype=torch.float64) * KT['exp6']
    fin = torch.isfinite(e)
    steps = torch.stack([r.stage_steps.reshape(-1).sum() for r in rows]).double()
    e_low = float(C['e'].min())
    f = fingerprints(rows, device)
    M = same(f, e, C['fp'], C['e'])
    from mxtaltools.crystal_search.coordinator import rdf_distance_matrix
    D = rdf_distance_matrix(f, C['fp'])
    D[~M] = float('inf')
    hit = torch.where(M.any(1), D.argmin(1), torch.full((len(rows),), -1))
    hit[~fin] = -1
    new = torch.nonzero((hit < 0) & fin).flatten()
    gl = group(f[new], e[new]) if len(new) else torch.zeros(0, dtype=torch.long)
    n = len(rows)
    print(f'\n{run_name}: {n} random starts; polish status counts {torch.bincount(status.clamp(min=0), minlength=5).tolist()}'
          f' (0 captured, 1 converged, 2 stalled, 3 cap, 4 cell changed by cleaning); descent steps per start: mean '
          f'{float(steps.mean()):.0f}; polish evaluations in all: {effort.get("polish_evals")}')
    print(f'  rows matched to the check set: {int((hit >= 0).sum())}; unmatched with an energy: {len(new)} '
          f'({int(gl.max()) + 1 if len(gl) else 0} distinct)')
    ce = C['e'] - e_low
    print(f'\nTable 1. {run_name}: share of check-set minima reached within the first n random starts, by energy band '
          f'(kJ/mol per molecule above the check set\'s lowest, {e_low:.3f}); check-set minima per band in brackets.')
    head = ' '.join(f'{s:>6d}' for s in STARTS if s <= n) + f' {n:>6d}'
    print(f"  {'band':>12s} {head}")
    for lo, hi in BANDS:
        inb = torch.nonzero((ce >= lo) & (ce < hi)).flatten().tolist()
        if not inb:
            continue
        cells = []
        for s in [s for s in STARTS if s <= n] + [n]:
            got = set(hit[:s].tolist())
            cells.append(f'{sum(1 for i in inb if i in got) / len(inb):6.0%}')
        print(f"  {f'{lo:g}-{hi:g} [{len(inb)}]':>12s} {' '.join(cells)}")
    print(f'\nTable 2. {run_name}: first random start (index, and descent steps spent by then) reaching the check '
          f'set\'s lowest crystal and each labelled one.')
    cum = torch.cumsum(steps, 0)
    targets = [int(torch.argmin(C['e']))] + [i for i, la in enumerate(C['label']) if 'exp' in la]
    for i in dict.fromkeys(targets):
        where = torch.nonzero(hit == i).flatten()
        first = f"start {int(where[0])}, {int(cum[where[0]])} steps" if len(where) else 'not reached'
        print(f"  {C['label'][i]:28s} {float(ce[i]):6.3f} kJ/mol: {first} ({len(where)} starts in all)")
    if len(new):
        print(f'\nTable 3. {run_name}: new minima (no check-set match), lowest first: energy above the check set\'s '
              f'lowest (kJ/mol per molecule), starts reaching it, and the space group and Z\' spglib finds at 0.1 A.')
        leaders = [int(new[torch.nonzero(gl == j).flatten()[torch.argmin(e[new][gl == j])]]) for j in
                   range(int(gl.max()) + 1)]
        leaders.sort(key=lambda i: float(e[i]))
        for i in leaders[:20]:
            try:
                bs = box_symmetry(rows[i], symprec=0.1)
                za = primitive_content(torch.as_tensor(SYM_OPS[bs['sg']], dtype=torch.float64))[0]
                sym = f"sg {bs['sg']}, Z' {bs['z_a'] / za:g}"
            except RuntimeError:
                sym = 'spglib failed'
            cnt = int((gl == gl[int(torch.nonzero(new == i)[0])]).sum())
            print(f'  {float(e[i]) - e_low:7.3f}  {cnt:5d}  {sym}')
    return dict(hit=hit, e=e, steps=steps, new=new, new_group=gl)


def main(argv):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    m = sub.add_parser('make')
    m.add_argument('name')
    m.add_argument('N', type=int)
    m.add_argument('n_starts', type=int)
    m.add_argument('out_dir')
    m.add_argument('mol_row_file', help='a torch file whose first row (or the row itself) carries the molecule')
    m.add_argument('--seeds', default=None)
    m.add_argument('--slots', type=int, default=250)
    m.add_argument('--tag', default='')
    m.add_argument('--trajectories', action='store_true')
    r = sub.add_parser('run')
    r.add_argument('config')
    o = sub.add_parser('readout')
    o.add_argument('out_dir')
    o.add_argument('run')
    o.add_argument('check_set')
    a = p.parse_args(argv)
    if a.cmd == 'make':
        src = torch.load(a.mol_row_file, weights_only=False)
        row = src['minima'][0] if isinstance(src, dict) else (src[0] if isinstance(src, list) else src)
        mol = write_molecule(row, a.out_dir, a.name)
        name, c = config(a.name, a.N, a.n_starts, a.out_dir, mol, seeds=a.seeds, slots=a.slots,
                         trajectories=a.trajectories, tag=a.tag)
        path = os.path.join(a.out_dir, f'{name}.yaml')
        with open(path, 'w') as fh:
            fh.write(f'# P1 search, {a.name}, N = {a.N}. Generated by eval/p1_search/search.py.\n')
            yaml.safe_dump(c, fh, sort_keys=False)
        print(path)
    elif a.cmd == 'run':
        run(a.config)
    else:
        readout(a.out_dir, a.run, a.check_set)


if __name__ == '__main__':
    main(sys.argv[1:])
