"""carry_dec14: do a molecule's low exp-6 minima carry over to similar molecules? CPU only.

Question: for a new molecule in a space group, do descents started at the distinct minima of its most similar store
molecules reach its low minima in fewer exp-6 calls than random starts, and is any gain due to similarity or to any
crystal's minima being good starts? (Design: side-session note minimal_store_study_dec14.md, "Crystal check design".)

Targets: N_TARGETS held-out molecules (pool8x6 store, split heldout_random) per space group in SGS. Per target, three
searches with pool8x6_dec03's settings (MXtalTools configs/crystal_searches/pool8x6_dec03/make_battery.py::task_cfg:
exp-6 tuned_v2, stream endpoint mode, Rprop then BFGS), every descent state recorded:
  R   N_RANDOM random starts (pool8x6's start law)
  Dn  one start per distinct minimum of the K_NN nearest train molecules (Morgan r2 2048-bit Tanimoto) in the group
  Dr  the same from K_NN random train molecules of the group, drawn outside the RANDOM_EXCLUDE nearest
A store minimum is the lowest store row of its (condition, search minimum) group. Transfer: the row's chart point is
mapped to cell parameters at its own molecule's radius (store_file.chart_params), the cell lengths are scaled by
(V_target / V_source)^(1/3), and angles, fractional centre, orientation (in the standard principal-axis frame the
search orients every molecule into) and handedness are kept. The target's seeds are then one ball net at MERGE_A
(MXtalTools minima.ball_net, FD identity metric) taken in ascending source energy above the source's floor, so that
order is also the ranked order. Seeds enter the search's last stage (stream.seeds: BFGS, no Rprop stage).
Excluded neighbours: the target itself and any train molecule with the target's SMILES without stereo.

Steps (each resumes from what exists):
  build        local: reads the store files, writes SEEDS (targets, their molecules, every arm's seeds, own minima)
  tasks        writes tasks/<i>.yaml for the cluster (or --site local into --data) and tasks/INDEX.tsv
  run I        materialises task I's molecule and seed files under DATA, then runs run_search on it
  own I        round-trip test of target I: its own store minima as seeds (no transfer), local
  readout      per target, the three runs' minima pooled and grouped into basins (eval/exp6_recall/basins.py),
               found Boltzmann share at equal calls per arm -> DATA/readout/*.json and summary.txt
"""
import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = os.path.join(HERE, 'seeds.pt')
STORE = 'D:/crystal_datasets/conditional/pool8x6_dec03_pull/store_dec04'
STORE_TRAIN = f'{STORE}/store_train_framefix_v2.pt'   # 153 of 269,796 conditions frame-repaired (store_frame_repair)
STORE_HELD = f'{STORE}/store_heldout.pt'
SITES = {'cluster': dict(data='/scratch/mk8347/data/crystal_datasets/conditional/carry_dec14',
                         mxt='/scratch/mk8347/projects/gfn_cond/MXtalTools'),
         'local': dict(data='D:/crystal_datasets/carry_dec14', mxt='C:/Users/mikem/Projects/mxt_gfn/mxtaltools')}
SGS = (2, 14)
N_TARGETS = 30
K_NN = 10
RANDOM_EXCLUDE = 100
N_RANDOM = 2000
MERGE_A = 0.2               # A, pool8x6's merge_A
ARMS = ('R', 'Dn', 'Dr')
SEED_BASE = 2_000_000_000_000   # above pool8x6_dec03 (1e12 + sg x 1e10 + k x 1e6)
KT = 8.314462618e-3 * 300.0     # kJ/mol, RT at 300 K (pool8x6's minima.kT)
WINDOW_KJ = 10.0                # reference basins: within this of the target's lowest known minimum
BUDGETS = (10_000, 25_000, 50_000, 100_000, 165_000)   # exp-6 calls per arm


def _pool8x6(mxt):
    """MXtalTools' pool8x6_dec03 make_battery module (task_cfg)."""
    path = os.path.join(mxt, 'configs', 'crystal_searches', 'pool8x6_dec03', 'make_battery.py')
    sys.path.insert(0, os.path.dirname(path))
    spec = importlib.util.spec_from_file_location('pool8x6_make_battery', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------------------------------- build (local)
def _flat_smiles(smi):
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi)
    return None if m is None else Chem.MolToSmiles(m, isomericSmiles=False)


def _fingerprints(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        out.append(None if m is None else gen.GetFingerprint(m))
    return out


def _minima_rows(d, conds):
    """{condition: (row indices of its distinct minima, lowest store row of each search-minimum group)} for the
    given conditions of store dict d."""
    cond = torch.as_tensor(d['condition'])
    want = torch.tensor(sorted(set(conds)), dtype=cond.dtype)
    idx = torch.nonzero(torch.isin(cond, want)).flatten()
    c, g, E = cond[idx].long(), torch.as_tensor(d['group'])[idx].long(), torch.as_tensor(d['E'])[idx].double()
    keep = g >= 0
    idx, c, g, E = idx[keep], c[keep], g[keep], E[keep]
    order = torch.argsort(E, stable=True)
    idx, c, g = idx[order], c[order], g[order]
    seen, out = set(), {}
    for i, ci, gi in zip(idx.tolist(), c.tolist(), g.tolist()):
        if (ci, gi) not in seen:
            seen.add((ci, gi))
            out.setdefault(ci, []).append(i)
    return out


def _transfer(d, rows, sg, src_mol, tgt_mol):
    """[n, 12] float64 cell parameters and [n] handedness of store rows of src_mol carried onto tgt_mol."""
    import store_file as SF
    s = torch.as_tensor(d['s'])[torch.tensor(rows)]
    n = len(rows)
    params, hand, _ = SF.chart_params(s, torch.full((n,), sg), src_mol.radius.reshape(-1).expand(n))
    params = params.double()
    params[:, :3] *= (float(tgt_mol.mol_volume) / float(src_mol.mol_volume)) ** (1.0 / 3.0)
    return params, hand


def build(a):
    from mxtaltools.crystal_search.minima import ball_net, molecule_rg
    t0 = time.time()
    held = torch.load(STORE_HELD, weights_only=False, mmap=True)
    train = torch.load(STORE_TRAIN, weights_only=False, mmap=True)
    print(f'stores loaded {time.time() - t0:.0f} s', flush=True)
    h_sg = np.array([int(k[1]) for k in held['keys']])
    t_sg = np.array([int(k[1]) for k in train['keys']])
    h_mol, t_mol = held['mol_of_key'].numpy(), train['mol_of_key'].numpy()
    t_smiles = [str(m.smiles) for m in train['molecules']]
    t_flat = [_flat_smiles(s) for s in t_smiles]
    t_fp = _fingerprints(t_smiles)
    good_fp = np.array([f is not None for f in t_fp])
    from rdkit import DataStructs
    targets, picks = [], []
    for sg in SGS:
        rng = np.random.default_rng(1000 + sg)
        cand = [k for k in np.flatnonzero(h_sg == sg) if held['split'][h_mol[k]] == 'heldout_random']
        chosen = rng.choice(cand, size=N_TARGETS, replace=False)
        keys_sg = np.flatnonzero((t_sg == sg) & good_fp[t_mol])
        fps_sg = [t_fp[t_mol[k]] for k in keys_sg]
        for hk in sorted(int(k) for k in chosen):
            mol = held['molecules'][h_mol[hk]]
            flat = _flat_smiles(str(mol.smiles))
            sim = np.array(DataStructs.BulkTanimotoSimilarity(_fingerprints([str(mol.smiles)])[0], fps_sg))
            ok = np.array([t_flat[t_mol[k]] != flat for k in keys_sg])
            order = [i for i in np.argsort(-sim, kind='stable') if ok[i]]
            nn = order[:K_NN]
            far = rng.choice(order[RANDOM_EXCLUDE:], size=K_NN, replace=False)
            targets.append(dict(sg=sg, held_key=hk, identifier=str(mol.identifier), smiles=str(mol.smiles),
                                E_min=float(held['E_min'][hk]), mol=mol))
            picks.append({'Dn': [(int(keys_sg[i]), float(sim[i])) for i in nn],
                          'Dr': [(int(keys_sg[i]), float(sim[i])) for i in far]})
    print(f'{len(targets)} targets picked {time.time() - t0:.0f} s', flush=True)
    t_min = _minima_rows(train, [k for p in picks for arm in p.values() for k, _ in arm])
    h_min = _minima_rows(held, [t['held_key'] for t in targets])
    print(f'minima rows found {time.time() - t0:.0f} s', flush=True)
    seeds = {}
    for t, p in zip(targets, picks):
        sg, mol = t['sg'], t['mol']
        rg = molecule_rg(mol)
        key = (t['identifier'], sg, 1, (1,))
        own = h_min.get(t['held_key'], [])
        o_par, o_hand = _transfer(held, own, sg, mol, mol)
        o_E = torch.as_tensor(held['E'])[torch.tensor(own)].double()
        t['own'] = dict(params=o_par.float(), hand=o_hand.to(torch.int8), E=o_E.float())
        for arm, nbrs in p.items():
            par, hand, dE, src, sim = [], [], [], [], []
            for k, s_ in nbrs:
                rows = t_min.get(k, [])
                if not rows:
                    continue
                src_mol = train['molecules'][t_mol[k]]
                pp, hh = _transfer(train, rows, sg, src_mol, mol)
                par.append(pp), hand.append(hh)
                dE.append(torch.as_tensor(train['E'])[torch.tensor(rows)].double() - float(train['E_min'][k]))
                src += [k] * len(rows)
                sim += [s_] * len(rows)
            par, hand, dE = torch.cat(par), torch.cat(hand), torch.cat(dE)
            src, sim = torch.tensor(src), torch.tensor(sim)
            if bool((hand != 1).any()):
                raise RuntimeError(f"{t['identifier']} {arm}: a chart point maps back to handedness -1")
            order = torch.argsort(dE, stable=True)
            kept = order[ball_net(par[order], [key] * len(order), torch.full((len(order),), rg), MERGE_A)]
            kept = kept[torch.argsort(dE[kept], stable=True)]   # ranked: ascending source energy above its floor
            seeds[(sg, t['identifier'], arm)] = dict(params=par[kept].float(), hand=hand[kept].to(torch.int8),
                                                     dE=dE[kept].float(), source_key=src[kept], sim=sim[kept],
                                                     n_before_merge=int(len(order)))
            print(f"sg {sg} {t['identifier']} {arm}: {len(kept)} seeds of {len(order)} "
                  f"(sim {float(sim.max()) if len(sim) else 0:.2f} max)", flush=True)
    rec = dict(created=time.strftime('%Y-%m-%dT%H:%M:%S'), store_train=STORE_TRAIN, store_heldout=STORE_HELD,
               sgs=SGS, n_targets=N_TARGETS, k_nn=K_NN, random_exclude=RANDOM_EXCLUDE, merge_A=MERGE_A)
    torch.save(dict(targets=targets, picks=picks, seeds=seeds, record=rec), SEEDS)
    print(f'wrote {SEEDS} ({os.path.getsize(SEEDS) / 1e6:.1f} MB), {time.time() - t0:.0f} s', flush=True)


# ------------------------------------------------------------------------------------------------------------ tasks
def task_list():
    S = torch.load(SEEDS, weights_only=False)
    return S, [(i, arm) for i in range(len(S['targets'])) for arm in ARMS]


def run_name(t, arm):
    return f"carry_sg{t['sg']}_{t['identifier']}_{arm}"


def task_config(site, i, arm, S=None, n_random=N_RANDOM, data=None):
    S = S or torch.load(SEEDS, weights_only=False)
    t = S['targets'][i]
    data = data or SITES[site]['data']
    pb = _pool8x6(SITES[site]['mxt'])
    params = os.path.join(SITES[site]['mxt'], 'configs', 'crystal_searches', 'pool8x6_dec03', 'tuned_v2.json')
    cfg = pb.task_cfg(t['sg'], 0, mol_path=f"{data}/mols/{t['identifier']}.pt", out=f'{data}/search',
                      num_samples=n_random if arm == 'R' else 0, params=params)
    cfg['run_name'] = run_name(t, arm)
    cfg['opt_seed'] = SEED_BASE + t['sg'] * 10_000_000_000 + i * 1_000_000 + ARMS.index(arm) * 1000
    cfg['stream']['trajectories'] = {'every': 1}   # every evaluated state: calls per start; no band set
    cfg['stream']['seeds'] = None if arm == 'R' else f"{data}/seeds/{cfg['run_name']}_seeds.pt"
    return cfg


def tasks(a):
    import yaml
    S, tl = task_list()
    out = os.path.join(HERE, 'tasks') if a.site == 'cluster' else os.path.join(a.data, 'tasks')
    os.makedirs(out, exist_ok=True)
    lines = ['task\tsg\tidentifier\tarm\tstarts\trun_name']
    for j, (i, arm) in enumerate(tl):
        cfg = task_config(a.site, i, arm, S, data=a.data)
        with open(os.path.join(out, f'{j}.yaml'), 'w') as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        t = S['targets'][i]
        n = N_RANDOM if arm == 'R' else len(S['seeds'][(t['sg'], t['identifier'], arm)]['params'])
        lines.append(f"{j}\t{t['sg']}\t{t['identifier']}\t{arm}\t{n}\t{cfg['run_name']}")
    with open(os.path.join(out, 'INDEX.tsv'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'{len(tl)} tasks -> {out}')


# -------------------------------------------------------------------------------------------------------------- run
def _seed_rows(mol, sg, params, hand, identifier):
    import store_file as SF
    b = SF.crystal_rows([mol] * len(params), [sg] * len(params), params, [identifier] * len(params))
    rows = b.batch_to_list()
    for r, h in zip(rows, hand.tolist()):
        r.aunit_handedness = torch.full_like(r.aunit_handedness, int(h))
    return rows


def materialise(cfg, t, seeds=None):
    os.makedirs(os.path.dirname(cfg['mol_path']), exist_ok=True)
    if not os.path.exists(cfg['mol_path']):
        torch.save([t['mol']], cfg['mol_path'])
    path = cfg['stream']['seeds']
    if path and not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(_seed_rows(t['mol'], t['sg'], seeds['params'], seeds['hand'], t['identifier']), path)


def run_search(cfg, task_yaml):
    import yaml
    with open(task_yaml, 'w') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    script = os.path.join(SITES['cluster' if cfg['out_dir'].startswith('/scratch') else 'local']['mxt'],
                          'mxtaltools', 'crystal_search', 'run_search.py')
    return subprocess.run([sys.executable, '-u', script, '--config', task_yaml]).returncode


def run(a):
    S, tl = task_list()
    i, arm = tl[a.task]
    t = S['targets'][i]
    cfg = task_config(a.site, i, arm, S, n_random=a.n or N_RANDOM, data=a.data)
    if os.path.exists(os.path.join(cfg['out_dir'], cfg['run_name'] + '_minima.pt')):
        print(f"{cfg['run_name']}: done")
        return 0
    seeds = None if arm == 'R' else S['seeds'][(t['sg'], t['identifier'], arm)]
    if seeds is not None and a.n:
        seeds = {k: v[:a.n] if torch.is_tensor(v) else v for k, v in seeds.items()}
    materialise(cfg, t, seeds)
    os.makedirs(cfg['out_dir'], exist_ok=True)
    return run_search(cfg, os.path.join(cfg['out_dir'], cfg['run_name'] + '.yaml'))


def own(a):
    """Round trip: target a.task's own store minima (no transfer) as seeds; each should end at its stored energy."""
    S = torch.load(SEEDS, weights_only=False)
    t = S['targets'][a.task]
    cfg = task_config(a.site, a.task, 'Dn', S, data=a.data)
    cfg['run_name'] = run_name(t, 'own')
    cfg['stream']['seeds'] = f"{a.data}/seeds/{cfg['run_name']}_seeds.pt"
    o = t['own']
    n = a.n or len(o['params'])
    materialise(cfg, t, dict(params=o['params'][:n], hand=o['hand'][:n]))
    os.makedirs(cfg['out_dir'], exist_ok=True)
    if not os.path.exists(os.path.join(cfg['out_dir'], cfg['run_name'] + '_minima.pt')):
        run_search(cfg, os.path.join(cfg['out_dir'], cfg['run_name'] + '.yaml'))
    rows = list(torch.load(os.path.join(cfg['out_dir'], cfg['run_name'] + '.pt'), weights_only=False))
    mins = {int(m.minimum_id): m for m in torch.load(os.path.join(cfg['out_dir'], cfg['run_name'] + '_minima.pt'),
                                                     weights_only=False)}
    dev = []
    for r in rows:
        j = -int(r.start_index) - 1
        m = mins.get(int(r.minimum_id)) if 'minimum_id' in r.keys() else None
        e_end = float('nan') if m is None else float(m.minimum_f) * KT
        dev.append(e_end - float(o['E'][j]))
    dev = np.array(dev)
    print(f"own round trip {t['identifier']} sg {t['sg']}: {len(dev)} seeds; end E - stored E (kJ/mol): "
          f"median {np.nanmedian(dev):+.4f}, |dev| < 0.01: {np.mean(np.abs(dev) < 0.01):.2f}, "
          f"< 0.1: {np.mean(np.abs(dev) < 0.1):.2f}, no minimum {np.mean(np.isnan(dev)):.2f}")
    return dev


# ---------------------------------------------------------------------------------------------------------- readout
def _arm_outcome(out, name):
    """(rows: [(start index, minimum row or None)], calls per start {start index: calls}, minima) of one run."""
    base = os.path.join(out, name)
    mins = list(torch.load(base + '_minima.pt', weights_only=False))
    by_id = {int(m.minimum_id): m for m in mins}
    rows = list(torch.load(base + '.pt', weights_only=False))
    traj = torch.load(base + '_traj.pt', weights_only=False)
    si = torch.as_tensor(traj['start_index']).long()
    u, n = torch.unique(si, return_counts=True)
    calls = dict(zip(u.tolist(), n.tolist()))
    res = [(int(r.start_index), by_id.get(int(r.minimum_id)) if 'minimum_id' in r.keys() else None) for r in rows]
    return res, calls, mins


def readout_target(data, S, i):
    from eval.exp6_recall.basins import basins
    t = S['targets'][i]
    out = f'{data}/search'
    arms = {}
    for arm in ARMS:
        name = run_name(t, arm)
        if not os.path.exists(os.path.join(out, name + '_minima.pt')):
            return None
        arms[arm] = _arm_outcome(out, name)
    pool, owner = [], []
    for arm, (_, _, mins) in arms.items():
        pool += mins
        owner += [(arm, int(m.minimum_id)) for m in mins]
    params = torch.stack([m.full_cell_parameters().reshape(-1) for m in pool]).double()
    hand = torch.stack([m.aunit_handedness.reshape(-1)[0] for m in pool])
    f = torch.tensor([float(m.minimum_f) for m in pool], dtype=torch.float64)
    lab, _ = basins(t['sg'], f"{data}/mols/{t['identifier']}.pt", params, hand, f)
    lab = np.asarray(lab)
    e = (f.numpy() - float(f.min())) * KT
    label_of = {o: int(b) for o, b in zip(owner, lab)}
    e_b = {int(b): float(e[lab == b].min()) for b in set(lab.tolist())}
    ref = {b for b, eb in e_b.items() if eb <= WINDOW_KJ}
    w = {b: math.exp(-e_b[b] / KT) for b in ref}
    lowest = min(e_b, key=e_b.get)
    res = dict(sg=t['sg'], identifier=t['identifier'], smiles=t['smiles'], basins_in_window=len(ref),
               basins_all=len(e_b), arms={})
    for arm, (rows, calls, _) in arms.items():
        order = sorted(rows, key=lambda x: (x[0] < 0, abs(x[0])))   # random starts 0.., seeds -1, -2, .. (ranked)
        cum, found, curve, first_low = 0, set(), [], None
        for s_idx, m in order:
            cum += calls.get(s_idx, 0)
            if m is not None:
                b = label_of[(arm, int(m.minimum_id))]
                if b in ref and b not in found:
                    found.add(b)
                    curve.append((cum, b))
                if b == lowest and first_low is None:
                    first_low = cum
        res['arms'][arm] = dict(starts=len(order), calls=cum, first_lowest_calls=first_low,
                                share_at={B: sum(w[b] for c, b in curve if c <= B) / sum(w.values()) for B in BUDGETS},
                                share_all=sum(w[b] for _, b in curve) / sum(w.values()),
                                basins_found=len(found))
    return res


def readout(a):
    S = torch.load(SEEDS, weights_only=False)
    os.makedirs(f'{a.data}/readout', exist_ok=True)
    allres = []
    for i in range(len(S['targets'])):
        path = f"{a.data}/readout/{run_name(S['targets'][i], 'x')[:-2]}.json"
        if os.path.exists(path):
            allres.append(json.load(open(path)))
            continue
        r = readout_target(a.data, S, i)
        if r is None:
            continue
        json.dump(r, open(path, 'w'), indent=1)
        allres.append(r)
    lines = [f'carry_dec14 readout: {len(allres)} of {len(S["targets"])} targets complete. Cell: mean found share '
             f'of the Boltzmann weight (300 K) of basins within {WINDOW_KJ} kJ/mol of the lowest known (union of '
             f'arms), at a budget of exp-6 calls per arm; paired difference mean +- SE over targets.']
    for sg in SGS:
        rs = [r for r in allres if r['sg'] == sg]
        if not rs:
            continue
        lines.append(f'\nspace group {sg}: {len(rs)} targets')
        lines.append('budget (calls) | ' + ' | '.join(ARMS) + ' | Dn-R | Dn-Dr | Dr-R')
        for B in BUDGETS:
            v = {arm: np.array([r['arms'][arm]['share_at'][str(B)] if str(B) in r['arms'][arm]['share_at']
                                else r['arms'][arm]['share_at'][B] for r in rs]) for arm in ARMS}

            def pd(x, y):
                d = v[x] - v[y]
                return f'{d.mean():+.3f} +- {d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else float("nan"):.3f}'
            lines.append(f'{B:,} | ' + ' | '.join(f'{v[arm].mean():.3f}' for arm in ARMS) +
                         f" | {pd('Dn', 'R')} | {pd('Dn', 'Dr')} | {pd('Dr', 'R')}")
        for arm in ARMS:
            fl = [r['arms'][arm]['first_lowest_calls'] for r in rs]
            hit = [x for x in fl if x is not None]
            lines.append(f'{arm}: reached lowest known in {len(hit)}/{len(rs)} targets, median calls to it '
                         f'{np.median(hit) if hit else float("nan"):,.0f}; median starts {np.median([r["arms"][arm]["starts"] for r in rs]):.0f}, '
                         f'median total calls {np.median([r["arms"][arm]["calls"] for r in rs]):,.0f}')
    txt = '\n'.join(lines)
    open(f'{a.data}/readout/summary.txt', 'w').write(txt + '\n')
    print(txt)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('step', choices=['build', 'tasks', 'run', 'own', 'readout'])
    p.add_argument('task', nargs='?', type=int, default=0)
    p.add_argument('--site', default='cluster', choices=list(SITES))
    p.add_argument('--data', default=None, help='data folder (default: the site\'s)')
    p.add_argument('--n', type=int, default=0, help='smoke: random starts / seeds per run (0: all)')
    a = p.parse_args()
    a.data = a.data or SITES[a.site]['data']
    rc = {'build': build, 'tasks': tasks, 'run': run, 'own': own, 'readout': readout}[a.step](a)
    sys.exit(rc if isinstance(rc, int) else 0)


if __name__ == '__main__':
    main()
