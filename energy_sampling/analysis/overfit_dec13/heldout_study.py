"""Is the exp-6 crystal MLE model overfitting? Matched training-molecule vs held-out-molecule readouts of one checkpoint.

    (from energy_sampling/, PYTHONPATH holding the GFN and MXtalTools repositories)
    python -u analysis/overfit_dec13/heldout_study.py --config RUN.yaml --checkpoint CKPT.pt --out DIR
        [--n-train-molecules 363] [--n-heldout-molecules all] [--draws-per-condition 16] [--kick-redraws 4]
        [--device cuda] [--max-rows R] [--store-dir D] [--smiles TSV] [--verify-rule]

--config is the run's OWN config (its model sizes must match the checkpoint: the loader refuses a mismatch); its data
paths are re-pointed at --store-dir (same file names) and its SMILES table at --smiles. The model is built by train.py's
Modeller (energy, charts, conditions, FD references, molecule frames and the weight average exactly the trainer's):
the config is loaded weights-only from --checkpoint with noised_prior.train_molecules N (the N training molecules of
lowest molecule_u, a fixed pseudo-random subset nested inside every larger run's), and Modeller.train() is stopped
before the row store is built and before any training step. Every readout reads the WEIGHT AVERAGE (as evaluations
do), copied into the policy; nothing trains afterwards. Nothing is written outside --out (and its ck/ subfolder).

A. Density panels, -log q (nats) per stored crystal, mean with standard errors clustered by molecule:
   train_lowest8     training-store rows of the N molecules, cut by the test file's rule (net_to_store.test_file): per
                     (molecule, space group) condition the seed energy e = E + 10 x density_penalty(packing), floor = min
                     e over the condition's rows, eligible rows (e - floor)/2.5 <= 5 and packing in [0.55, 0.95],
                     molecules with eligible rows in all four groups, the lowest 8 per condition
   heldout_lowest8   the test file (test_molecules_path; already this rule), and its split by the split table's label:
   heldout_random / heldout_scaffold
   train_uniform     the trainer's own load-time training panel over the same N molecules (prior_dataset: in-window
                     anchors, equal space-group shares, uniform; what eval_bwd/mle reads)
   '_ref' adds the chart's log reference density (fd_log_reference; train.py _density_readouts' `<key>_ref`).
   KICKED: the same rows after a fresh MLE-law kick (physical_kick.kick, the run's live kernel: isotropic A steps of
   length 10^U(lo, hi), the trainer's group kits, 1 + live_redraws tries), averaged over --kick-redraws redraws: the MLE
   training loss on each set. Kicked '_ref' adds the ANCHOR's log reference (the kicked point's own is not computed).
B. Matched draws: the same number of (molecule, space group) conditions per side (all held-out conditions; as many
   from the training panel's molecules, all four groups each), --draws-per-condition forward draws each, through the
   trainer's eval draw (eval/utils.py sample_eval_fwd_trajs, eval discretizer, run temperature, standard frame), scored
   by the run's energy. Excess u = (E_draw - E_floor)/T nats, T the run's temperature, E the physical energy column the
   store holds (mol_energy, exp-6 kJ/mol per molecule), E_floor the min stored E over the condition's panel rows (the
   same rule on both sides); clamped at 0 as the trainer's 'Excess Energy Nats' (share below the floor reported).
   Also the seed-energy excess (E + 10 x density_penalty, the panel rule's currency), the trainer's per-DoF excess
   (u / policy.live_dim), the share of draws whose seed energy is above the armed energy clip, the reasonable share
   (_reasonable_sample_mask) and the mean physical energy.
Writes DIR/heldout_study.json and prints captioned tables."""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ES = os.path.dirname(os.path.dirname(HERE))
if ES not in sys.path:
    sys.path.insert(0, ES)

ALLOWED_D_ROOT = 'D:/crystal_datasets/local_runs/exp6_dec11/overfit_dec13'
GROUPS = (2, 14, 19, 61)
#: the stored-energy column of a crystal built from store rows (net_to_store.stored_scores: the energy target)
E_COL = 'exp6'
RULE = dict(window_kT=5.0, T=2.5, density_coeff=10.0, packing=(0.55, 0.95), per_condition=8)


def parse():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--config', required=True, help="the run's own config yaml (model sizes must match the checkpoint)")
    p.add_argument('--checkpoint', required=True, help='absolute path of the checkpoint (.pt)')
    p.add_argument('--out', required=True, help=f'output directory (on D: only under {ALLOWED_D_ROOT})')
    p.add_argument('--label', default=None, help='checkpoint name in the tables (default: the file stem)')
    p.add_argument('--store-dir', default=None, help='directory of the store files (default: make.py LOCAL_STORE)')
    p.add_argument('--smiles', default=None, help='split/SMILES table (default: make.py LOCAL_SMILES)')
    p.add_argument('--n-train-molecules', type=int, default=363, help='training molecules (noised_prior.train_molecules)')
    p.add_argument('--n-heldout-molecules', type=int, default=0, help='held-out molecules (0: every test molecule)')
    p.add_argument('--draws-per-condition', type=int, default=16)
    p.add_argument('--kick-redraws', type=int, default=4)
    p.add_argument('--device', default='cuda')
    p.add_argument('--cuda-memory-fraction', type=float, default=0.4,
                   help='cuda_memory_fraction (the cluster configs ask 0.97; the local card is shared)')
    p.add_argument('--max-rows', type=int, default=0, help='cap on rows per density panel (0: none), for quick tests')
    p.add_argument('--chunk', type=int, default=256, help='rows per policy call')
    p.add_argument('--threads', type=int, default=3, help='torch CPU threads')
    p.add_argument('--ram-gb', type=float, default=4.0, help='buffers.store.ram_gb of the (never built) store')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--skip-draws', action='store_true')
    p.add_argument('--energy-clip', type=float, default=None,
                   help="the run's armed energy clip (its log's 'energy clip armed' line), for the draws' above-clip share; "
                        "default: the clip armed here, over the N loaded molecules only, which is higher")
    p.add_argument('--logged-rows-check', action='store_true',
                   help="clean -log q on the exact test rows the trainer's density readout read (4,096 drawn with seed + 3 "
                        "from the whole test file), to compare with the run's logged eval_test/mle")
    p.add_argument('--verify-rule', action='store_true',
                   help="re-cut store_heldout.pt by this script's lowest-8 rule and check it reproduces the test file")
    return p.parse_args()


A = parse()
os.environ.setdefault('WANDB_MODE', 'disabled')
_out = os.path.abspath(A.out).replace('\\', '/')
if _out.upper().startswith('D:') and not (_out.upper() + '/').startswith(ALLOWED_D_ROOT.upper() + '/'):
    raise SystemExit(f'--out on D: must lie under {ALLOWED_D_ROOT} ({_out})')
if not os.path.isfile(A.checkpoint):
    raise SystemExit(f'--checkpoint {A.checkpoint}: no such file')
os.makedirs(_out, exist_ok=True)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

torch.set_num_threads(A.threads)
import train as T  # noqa: E402
from energies.molecular_crystal import density_penalty  # noqa: E402

_MK = os.path.join(ES, 'configs', 'exp6_dec11', 'make.py')


def make_defaults():
    import importlib.util
    spec = importlib.util.spec_from_file_location('exp6_make', _MK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.LOCAL_STORE, mod.LOCAL_SMILES


# ----------------------------------------------------------------------------------------------------------- config
def build_config():
    store, smiles = make_defaults()
    store, smiles = (A.store_dir or store).replace('\\', '/'), (A.smiles or smiles).replace('\\', '/')
    cfg = yaml.safe_load(open(A.config, encoding='utf-8'))
    moved = False
    for key in ('prior_path', 'molecules_path', 'test_molecules_path'):
        new = f'{store}/{os.path.basename(cfg[key])}'
        moved |= key == 'prior_path' and new != cfg[key]
        cfg[key] = new
        if not os.path.isfile(cfg[key]):
            raise SystemExit(f'{key}: {cfg[key]} not found')
    if moved:   # the problem identity hashes prior_path's full path: the same file under another directory
        keys = list(cfg.get('warm_start_ignore_problem_keys') or [])
        cfg['warm_start_ignore_problem_keys'] = keys + ([] if 'prior_path' in keys else ['prior_path'])
        print(f"prior_path re-pointed to {cfg['prior_path']} (same file name): warm_start_ignore_problem_keys "
              f"{cfg['warm_start_ignore_problem_keys']}", flush=True)
    if cfg.get('test_crystals_path') is not None:
        cfg['test_crystals_path'] = None     # never read here: the held-out sets come from test_molecules_path
    cfg['energy_config']['exp6_smiles'] = smiles
    run_n = cfg['noised_prior'].get('train_molecules')
    if run_n is not None and A.n_train_molecules > int(run_n):
        raise SystemExit(f'--n-train-molecules {A.n_train_molecules} exceeds the run\'s train_molecules {run_n}: '
                         f'molecules past it were never trained on')
    cfg['noised_prior']['train_molecules'] = A.n_train_molecules
    ck = f'{_out}/ck'
    os.makedirs(ck, exist_ok=True)
    cfg.update(checkpoint_name=os.path.basename(A.checkpoint), checkpoints_dir=ck, load_weights_only=True,
               continue_from_checkpoint=False, device=A.device, smoke=True, run_name='heldout_study',
               tag='overfit_dec13', prior_scan_cache=False)
    cfg['buffers']['store']['ram_gb'] = A.ram_gb
    cfg['cuda_memory_fraction'] = A.cuda_memory_fraction
    cfg['buffer_device'] = 'cpu'   # resident condition sets on the host; every readout moves its chunk to --device
    if 'harvest' in cfg:
        cfg['harvest']['enabled'] = False
    path = f'{_out}/config_used.yaml'
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return path, cfg, smiles


_STORE_CACHE = {}


def _patch_store_file_memory():
    """Two memory-only changes to the trainer's store-file reads, results identical: store_file.load is memoised by
    path (this script re-reads the training store the trainer loaded; one memory map, not two), and
    store_file.finite_rows runs in row chunks (the trainer's one-shot version materialises the whole [n, 12] chart
    column and its finiteness mask, ~5 GB transient on the 91M-row store)."""
    SF = T.store_file
    if getattr(SF, '_overfit_dec13_patched', False):
        return
    orig_load = SF.load

    def load(path):
        key = os.path.abspath(path)
        if key not in _STORE_CACHE:
            _STORE_CACHE[key] = orig_load(path)
        return _STORE_CACHE[key]

    def finite_rows(data, chunk=1 << 22):
        n = int(data['E'].numel())
        out = torch.empty(n, dtype=torch.bool)
        for i in range(0, n, chunk):
            j = min(i + chunk, n)
            pk = data['packing'][i:j]
            out[i:j] = (torch.isfinite(data['s'][i:j]).all(1) & torch.isfinite(data['E'][i:j])
                        & torch.isfinite(data['log_ref'][i:j]) & torch.isfinite(pk) & (pk > 0))
        return out

    SF.load, SF.finite_rows, SF._overfit_dec13_patched = load, finite_rows, True


class _Ready(Exception):
    """Raised in place of init_row_store: the Modeller is initialised, nothing has trained."""


def build_modeller(cfg_path):
    ck_abs = os.path.abspath(A.checkpoint)
    orig_load = T.Checkpointer.load_weights_only

    def load_weights_only(self, path):   # the checkpoint by its absolute path; checkpoints_dir is the scratch dir
        return orig_load(self, ck_abs)

    def stop_before_store(self):
        raise _Ready()

    orig_cfg = T.Checkpointer._gfn_config_from

    def gfn_config_from(self, checkpoint, *a, **k):   # the stored config names the training device; build on ours
        config = orig_cfg(self, checkpoint, *a, **k)
        if 'device' in config:
            config['device'] = A.device
        return config

    T.Checkpointer._gfn_config_from = gfn_config_from
    T.Checkpointer.load_weights_only = load_weights_only
    _patch_store_file_memory()
    T.Modeller.init_row_store = stop_before_store
    m = T.Modeller(args=T.get_train_args(['--config', cfg_path]))
    try:
        m.train()
    except _Ready:
        print('(any _Ready traceback above is this script stopping Modeller.train() before the row store and before '
              'any training step: expected)', flush=True)
    else:
        raise RuntimeError('Modeller.train() returned without reaching init_row_store')
    T.Checkpointer.load_weights_only = orig_load
    return m


# ------------------------------------------------------------------------------------------------------------ rules
def lowest_rule(cond, E, packing, sg_of_cond, mol_of_cond, molecules=None):
    """net_to_store.test_file's selection on rows (cond [n] condition index, E, packing [n]) without its molecule draw:
    (row indices into the inputs, [n] seed energy). molecules: restrict to these molecule indices (None: all)."""
    e = E.double() + RULE['density_coeff'] * density_penalty(packing.float()).double()
    c = cond.long()
    n_c = int(sg_of_cond.numel())
    floor = torch.full((n_c,), float('inf'), dtype=torch.float64).scatter_reduce(0, c, e, reduce='amin')
    du = (e - floor[c]) / RULE['T']
    lo, hi = RULE['packing']
    ok = (du <= RULE['window_kT']) & (packing >= lo) & (packing <= hi)
    mi, sk = mol_of_cond[c].long(), sg_of_cond[c].long()
    have = [set(mi[ok & (sk == g)].tolist()) for g in GROUPS]
    common = set.intersection(*have)
    if molecules is not None:
        common &= set(int(x) for x in molecules)
    chosen = torch.zeros(int(mol_of_cond.max()) + 1, dtype=torch.bool)
    chosen[torch.as_tensor(sorted(common), dtype=torch.long)] = True
    rows = []
    for g in GROUPS:
        r = torch.nonzero(ok & chosen[mi] & (sk == g)).flatten()
        r = r[np.lexsort((du[r].numpy(), mi[r].numpy()))]
        rank = torch.zeros(r.numel(), dtype=torch.long)
        for i in range(1, r.numel()):
            rank[i] = rank[i - 1] + 1 if mi[r[i]] == mi[r[i - 1]] else 0
        rows.append(r[rank < RULE['per_condition']].sort().values)
    return torch.cat(rows), e


def read_split(path):
    out = {}
    with open(path, encoding='utf-8') as f:
        head = f.readline().rstrip('\n').split('\t')
        ik, isp = head.index('key'), head.index('split')
        for line in f:
            p = line.rstrip('\n').split('\t')
            if len(p) > max(ik, isp):
                out[p[ik]] = p[isp]
    return out


def train_lowest_panel(m, train_ids):
    """(crystal batch, info) of the lowest-8 rule over the training store rows of the molecules train_ids."""
    SF = T.store_file
    import data_processing.net_to_store as NTS
    data = SF.load(m.args.prior_path)
    if data is None:
        raise ValueError(f'{m.args.prior_path} is not a store file')
    want = set(train_ids)
    keys = [i for i, k in enumerate(data['keys']) if str(k[0]) in want and int(k[1]) in GROUPS and int(k[2]) == 1]
    keys_t = torch.tensor(keys, dtype=torch.int32)
    cond_all = data['condition']
    at = torch.nonzero(torch.isin(cond_all, keys_t)).flatten()
    local = torch.full((len(data['keys']),), -1, dtype=torch.long)
    local[keys_t.long()] = torch.arange(len(keys))
    cond = local[cond_all[at].long()]
    sg_of = torch.tensor([int(data['keys'][k][1]) for k in keys])
    mol_of = torch.as_tensor(data['mol_of_key'])[keys_t.long()].long()
    E, packing = data['E'][at].float(), data['packing'][at].float()
    rows, e = lowest_rule(cond, E, packing, sg_of, mol_of)
    file_rows = at[rows]
    params, sg, mi = NTS._row_params(data, file_rows)
    mols = [data['molecules'][int(i)] for i in mi.tolist()]
    batch = SF.crystal_rows(mols, sg.tolist(), params, [str(m_.identifier) for m_ in mols])
    batch.smiles = [str(m_.smiles) for m_ in mols]
    NTS.stored_scores(batch, data['E'][file_rows], NTS.energy_target(data))
    # the condition's floor of stored E over ALL its training-store rows (the panel's own floor is computed later)
    e_all = torch.full((len(keys),), float('inf'), dtype=torch.float64).scatter_reduce(0, cond, E.double(),
                                                                                       reduce='amin')
    floor_all = {(str(data['keys'][keys[k]][0]), int(sg_of[k])): float(e_all[k]) for k in range(len(keys))}
    info = dict(store_rows_of_molecules=int(at.numel()), conditions=len(keys), panel_rows=int(rows.numel()),
                panel_molecules=int(torch.unique(mi).numel()))
    return batch, info, floor_all


def verify_rule(test_batch, store_dir, test_ids):
    """Re-cut store_heldout.pt by lowest_rule on the test file's molecules; compare (identifier, sg, E) multisets."""
    SF = T.store_file
    data = SF.load(f'{store_dir}/store_heldout.pt')
    if data is None:
        return {'verified': False, 'why': 'store_heldout.pt is not a store file'}
    want = set(test_ids)
    keys = [i for i, k in enumerate(data['keys']) if str(k[0]) in want and int(k[1]) in GROUPS and int(k[2]) == 1]
    keys_t = torch.tensor(keys, dtype=torch.int32)
    at = torch.nonzero(torch.isin(data['condition'], keys_t)).flatten()
    local = torch.full((len(data['keys']),), -1, dtype=torch.long)
    local[keys_t.long()] = torch.arange(len(keys))
    cond = local[data['condition'][at].long()]
    sg_of = torch.tensor([int(data['keys'][k][1]) for k in keys])
    mol_of = torch.as_tensor(data['mol_of_key'])[keys_t.long()].long()
    E, packing = data['E'][at].float(), data['packing'][at].float()
    rows, _ = lowest_rule(cond, E, packing, sg_of, mol_of)
    mine = sorted((str(data['keys'][keys[int(cond[r])]][0]), int(sg_of[int(cond[r])]), round(float(E[r]), 3))
                  for r in rows.tolist())
    col = getattr(test_batch, E_COL, None)
    theirs = sorted((str(i), int(g), round(float(x), 3)) for i, g, x in zip(
        test_batch.identifier, torch.as_tensor(test_batch.sg_ind).reshape(-1).tolist(),
        torch.as_tensor(col).reshape(-1).tolist())) if col is not None else []
    theirs = [t for t in theirs if t[0] in want]
    return {'verified': mine == theirs, 'rows_rule': len(mine), 'rows_test_file': len(theirs),
            'rows_in_common': len(set(mine) & set(theirs))}


# ---------------------------------------------------------------------------------------------------------- readouts
def cluster_stats(y, sg, mol):
    """Per space group and pooled over equal group shares: mean of y with a standard error clustered by molecule
    (sandwich: rows of one molecule are one cluster). y, sg, mol [n]; non-finite y dropped."""
    y, sg, mol = y.double(), sg.long(), mol.long()
    ok = torch.isfinite(y)
    y, sg, mol = y[ok], sg[ok], mol[ok]
    out = {'nonfinite_rows': int((~ok).sum())}
    if not y.numel():
        return out
    _, cl = torch.unique(mol, return_inverse=True)
    M = int(cl.max()) + 1
    groups = [g for g in GROUPS if bool((sg == g).any())]
    w = torch.zeros_like(y)
    resid = torch.zeros_like(y)
    for g in groups:
        at = sg == g
        mu = y[at].mean()
        w[at] = 1.0 / (len(groups) * int(at.sum()))
        resid[at] = y[at] - mu
        sc = torch.zeros(M, dtype=torch.float64).index_add_(0, cl[at], resid[at] / int(at.sum()))
        m_g = int(torch.unique(cl[at]).numel())
        se = float(math.sqrt(m_g / max(m_g - 1, 1) * float((sc ** 2).sum())))
        out[f'sg{g}'] = dict(mean=float(mu), se=se, rows=int(at.sum()), molecules=m_g)
    sc = torch.zeros(M, dtype=torch.float64).index_add_(0, cl, w * resid)
    out['pooled'] = dict(mean=float(sum(out[f'sg{g}']['mean'] for g in groups) / len(groups)),
                         se=float(math.sqrt(M / max(M - 1, 1) * float((sc ** 2).sum()))),
                         rows=int(y.numel()), molecules=M)
    return out


def mol_index(ids):
    table = {}
    return torch.tensor([table.setdefault(str(i), len(table)) for i in ids], dtype=torch.long)


@torch.no_grad()
def density(m, batch, rows, kicks, gen):
    """Per row of batch[rows]: clean -log q, log reference, and (kicks > 0) the mean -log q over `kicks` fresh MLE
    kicks. Rows with no FD chart point are dropped (returned mask)."""
    ef, pol = m.energy_function, m.gfn_model
    K = m._physical
    tries = 1 + int(m._noised_prior_settings['live_redraws'])
    out = {k: [] for k in ('nll', 'log_ref', 'kick_nll', 'kick_kept', 'ok', 'sg', 'rho')}
    for i in range(0, rows.numel(), A.chunk):
        sub = batch.subsample_new_batch(rows[i:i + A.chunk].to(batch.ptr.device)).to(m.device)
        ok = m._attach_fd_reference(sub).reshape(-1).cpu() if not hasattr(sub, 'fd_state') else \
            torch.ones(int(sub.num_graphs), dtype=torch.bool)
        x = m._batch_latents(sub).to(m.device)
        log_ref = sub.fd_log_reference.reshape(-1).float().cpu()
        sgs = sub.sg_ind.reshape(-1).long().cpu()
        sub, _, cond, _ = ef.condition_samples(sub, sg_inds=sub.sg_ind.reshape(-1).long(),
                                               z_primes=sub.z_prime.reshape(-1).long())
        out['nll'].append(-pol.log_density(x, cond, sub).float().flatten().cpu())
        out['log_ref'].append(log_ref)
        out['ok'].append(ok)
        out['sg'].append(sgs)
        if kicks:
            radius = torch.as_tensor(sub.radius).reshape(-1).double().cpu()
            rg = T.physical_kick.radius_of_gyration_rows(sub, torch.arange(int(sub.num_graphs)))
            acc = torch.zeros(int(sub.num_graphs), dtype=torch.float64)
            kept_any = torch.zeros(int(sub.num_graphs), dtype=torch.long)
            rho_acc = torch.zeros(int(sub.num_graphs), dtype=torch.float64)
            for _ in range(kicks):
                rho = torch.zeros(int(sub.num_graphs), dtype=torch.float64)
                xk, _counts = T.physical_kick.kick(K['kits'], x.cpu(), sgs, radius, rg, K['lo'], K['hi'], tries,
                                                   generator=gen, rho_out=rho)
                kept = (xk == x.cpu().float()).all(1)
                for _r in range(m.MLE_KICK_ROUNDS):   # a kick that kept its anchor is redrawn (same row)
                    if not bool(kept.any()):
                        break
                    at = torch.nonzero(kept).flatten()
                    rho_at = torch.zeros(at.numel(), dtype=torch.float64)
                    xk[at], _ = T.physical_kick.kick(K['kits'], x.cpu()[at], sgs[at], radius[at], rg[at], K['lo'],
                                                     K['hi'], tries, generator=gen, rho_out=rho_at)
                    rho[at] = rho_at
                    kept = (xk == x.cpu().float()).all(1)
                kept_any += kept.long()
                acc += -pol.log_density(xk.to(m.device), cond, sub).double().flatten().cpu()
                rho_acc += rho
            out['kick_nll'].append((acc / kicks).float())
            out['kick_kept'].append(kept_any)
            out['rho'].append((rho_acc / kicks).float())
    return {k: torch.cat(v) if v else None for k, v in out.items()}


def density_panel(m, name, batch, rows, mol, split=None, kicks=0, gen=None):
    t0 = time.time()
    d = density(m, batch, rows, kicks, gen)
    ok = d['ok']
    sg, mo = d['sg'], mol[rows]
    res = {'rows': int(rows.numel()), 'no_chart_rows': int((~ok).sum())}
    sel = ok
    res['clean'] = cluster_stats(d['nll'][sel], sg[sel], mo[sel])
    res['clean_ref'] = cluster_stats((d['nll'] + d['log_ref'])[sel], sg[sel], mo[sel])
    if kicks:
        res['kicked'] = cluster_stats(d['kick_nll'][sel], sg[sel], mo[sel])
        res['kicked_ref_anchor'] = cluster_stats((d['kick_nll'] + d['log_ref'])[sel], sg[sel], mo[sel])
        res['kick_rows_kept_anchor'] = int((d['kick_kept'] > 0).sum())
        res['kick_mean_step_A'] = float(d['rho'][sel].mean())
    res['seconds'] = round(time.time() - t0, 1)
    print(f'  density {name}: {res["rows"]} rows, clean -log q {res["clean"]["pooled"]["mean"]:.3f} '
          f'+- {res["clean"]["pooled"]["se"]:.3f}' + (f', kicked {res["kicked"]["pooled"]["mean"]:.3f}' if kicks
                                                      else '') + f' ({res["seconds"]} s)', flush=True)
    per_row = {'nll': d['nll'], 'log_ref': d['log_ref'], 'ok': ok, 'sg': sg, 'mol': mo}
    if split is not None:
        per_row['split'] = split
    if kicks:
        per_row['kick_nll'] = d['kick_nll']
    return res, per_row


@torch.no_grad()
def draws(m, batch, cond_rows, k):
    """Forward eval draws, k per condition, conditioned on the crystal rows cond_rows (one per condition): the
    trainer's fwd_eval_sampling body for a fixed panel, side effects off. Returns per-draw tensors."""
    ef, pol = m.energy_function, m.gfn_model
    disc = T.get_discretizer(T.trajectory_T(m.args))
    reps = cond_rows.repeat_interleave(k)
    acc = {k_: [] for k_ in ('mol_energy', 'packing', 'reasonable', 'log_r', 'idx')}
    pol.train()   # fwd_eval_sampling leaves the policy in training mode
    frame = getattr(pol, 'standard_frames', None)
    step = max(1, min(A.chunk, int(m.eval_draw_size())))
    for i in range(0, reps.numel(), step):
        at = reps[i:i + step]
        mol_batch = batch.subsample_new_batch(at.to(batch.ptr.device)).to(m.device)
        n = int(mol_batch.num_graphs)
        init = T.get_gfn_init_state(n, ef.data_ndim, m.device)
        temps = ef.temperature * torch.ones(n, dtype=torch.float32, device=m.device)
        with (frame() if frame is not None else __import__('contextlib').nullcontext()):
            out = T.sample_eval_fwd_trajs(init, pol, disc, ef, mol_batch, no_conditioning=False,
                                          sg_inds=mol_batch.sg_ind.reshape(-1).long(),
                                          z_primes=mol_batch.z_prime.reshape(-1).long(), temperatures=temps)
        sb = out['sample_batch']
        acc['mol_energy'].append(torch.as_tensor(sb.mol_energy).reshape(-1).double())
        acc['packing'].append(torch.as_tensor(sb.packing_coeff).reshape(-1).double())
        acc['reasonable'].append(torch.as_tensor(m._reasonable_sample_mask(sb)).reshape(-1).bool().cpu())
        acc['log_r'].append(out['log_r'].reshape(-1).double())
        acc['idx'].append(at)
    pol.eval()
    return {k_: torch.cat(v) for k_, v in acc.items()}


def summarise_draws(rows, clip, n_dof, conditions):
    """Table B's numbers over per-draw rows (draw_side's second value, or a subset of it)."""
    u_raw, us_raw = rows['u'].double(), rows['u_seed'].double()
    fin = torch.isfinite(u_raw)
    u, us = u_raw.clamp_min(0.0), us_raw.clamp_min(0.0)
    q = torch.quantile(u[fin], torch.tensor([0.5, 0.9, 0.99], dtype=torch.float64))
    pk = rows['packing'].double()
    lo, hi = RULE['packing']
    return dict(conditions=int(conditions), draws=int(u.numel()), nonfinite=int((~fin).sum()),
                excess_nats_p50=float(q[0]), excess_nats_p90=float(q[1]), excess_nats_p99=float(q[2]),
                excess_nats_mean=cluster_stats(u, rows['sg'], rows['mol']),
                excess_nats_per_dof_mean=float((u[fin] / n_dof).mean()), n_dof=int(n_dof),
                excess_seed_nats_mean=cluster_stats(us, rows['sg'], rows['mol']),
                below_floor_share=float((u_raw[fin] < 0).double().mean()),
                above_clip_share=None if clip is None else float((rows['seed'][fin].double() > float(clip)).double().mean()),
                energy_clip=None if clip is None else float(clip),
                packing_outside_share=float(((pk < lo) | (pk > hi)).double().mean()),
                reasonable_share=float(rows['reasonable'].double().mean()),
                mol_energy_mean=float(rows['E'][fin].double().mean()),
                floor_mean=float(rows['floor'].double().mean()))


def draw_side(m, name, batch, conds, panel_floor, panel_floor_seed, mol, k, n_dof):
    """conds: [c] row indices of batch, one per condition (its key in panel_floor). (summary, per-draw rows)."""
    t0 = time.time()
    d = draws(m, batch, conds, k)
    ident = [str(batch.identifier[int(r)]) for r in d['idx'].tolist()]
    sgs = torch.as_tensor(batch.sg_ind).reshape(-1).long()[d['idx']]
    fl = torch.tensor([panel_floor[(i, int(g))] for i, g in zip(ident, sgs.tolist())], dtype=torch.float64)
    fls = torch.tensor([panel_floor_seed[(i, int(g))] for i, g in zip(ident, sgs.tolist())], dtype=torch.float64)
    Tt = float(m.energy_function.temperature)
    E = d['mol_energy']
    seed = E + RULE['density_coeff'] * density_penalty(d['packing'].float()).double()
    rows = {'u': ((E - fl) / Tt).float(), 'u_seed': ((seed - fls) / Tt).float(), 'sg': sgs, 'mol': mol[d['idx']],
            'reasonable': d['reasonable'], 'E': E.float(), 'seed': seed.float(), 'packing': d['packing'].float(),
            'floor': fl.float(), 'cond_row': d['idx']}
    clip = A.energy_clip if A.energy_clip is not None else getattr(m.energy_function, 'energy_clip', None)
    res = summarise_draws(rows, clip, n_dof, conds.numel())
    res['seconds'] = round(time.time() - t0, 1)
    print(f'  draws {name}: {res["draws"]} draws over {res["conditions"]} conditions, excess P50 '
          f'{res["excess_nats_p50"]:.2f} nats, reasonable {res["reasonable_share"]:.3f} ({res["seconds"]} s)',
          flush=True)
    return res, rows


def panel_floors(batch):
    """{(identifier, sg): min stored E} and the same on the seed energy, over the batch's rows (the panel)."""
    E = torch.as_tensor(getattr(batch, E_COL)).reshape(-1).double()
    pk = torch.as_tensor(batch.packing_coeff).reshape(-1).float()
    seed = E + RULE['density_coeff'] * density_penalty(pk).double()
    sg = torch.as_tensor(batch.sg_ind).reshape(-1).long().tolist()
    f, fs = {}, {}
    for i, g, e, s in zip(batch.identifier, sg, E.tolist(), seed.tolist()):
        key = (str(i), int(g))
        f[key] = min(f.get(key, float('inf')), e)
        fs[key] = min(fs.get(key, float('inf')), s)
    return f, fs


def one_per_condition(batch, molecules):
    """[c] row indices: the first row of each (molecule, sg) of the given molecules, in molecule then group order."""
    sg = torch.as_tensor(batch.sg_ind).reshape(-1).long().tolist()
    first = {}
    for r, (i, g) in enumerate(zip(batch.identifier, sg)):
        first.setdefault((str(i), int(g)), r)
    return torch.tensor([first[(mid, g)] for mid in molecules for g in GROUPS if (mid, g) in first], dtype=torch.long)


# ---------------------------------------------------------------------------------------------------------- tables
def fmt(s, key='pooled'):
    v = s.get(key) if isinstance(s, dict) else None
    return f"{v['mean']:7.3f} +- {v['se']:.3f}" if v else '      n/a      '


def print_tables(R):
    lab = R['label']
    dens = R['density']
    print()
    print(f"TABLE A. -log q of stored crystals under the weight average of {lab} (global step {R['global_step']}), "
          f"nats per crystal, mean +- standard error clustered by molecule, pooled over equal space-group shares "
          f"(P-1, P2_1/c, P2_12_12_1, Pbca). Lower is a better fit. train_lowest8 and heldout_lowest8 are cut by ONE "
          f"rule (lowest 8 crystals per condition within 5 kT of its floor, packing 0.55-0.95, molecules present in "
          f"all four groups): heldout - train on those rows is the between-molecule generalisation gap. "
          f"train_uniform is the trainer's own training panel (eval_bwd/mle's rows) over the same training "
          f"molecules. _ref adds the chart's log reference density (the trainer's `_ref`). Kicked = the same rows "
          f"after {R['settings']['kick_redraws']} fresh MLE-law kicks each (the MLE training loss on that set; its "
          f"_ref uses the anchor's reference).")
    hdr = (f"{'panel':<18}{'molecules':>10}{'crystals':>9}  {'clean -log q (nats)':>19}  {'clean _ref (nats)':>19}  "
           f"{'kicked -log q (nats)':>20}  {'kicked _ref~ (nats)':>19}")
    print(hdr)
    print('-' * len(hdr))
    for name, s in dens.items():
        c = s['clean'].get('pooled', {})
        print(f"{name:<18}{c.get('molecules', 0):>10}{c.get('rows', 0):>9}  {fmt(s['clean']):>19}  "
              f"{fmt(s['clean_ref']):>19}  {fmt(s.get('kicked', {})):>20}  {fmt(s.get('kicked_ref_anchor', {})):>19}")
    for gname, g in R['gaps'].items():
        print(f"{gname:<37}  " + '  '.join(f"{g[k]['mean']:7.3f} +- {g[k]['se']:.3f}" if k in g else ' ' * 19
                                          for k in ('clean', 'clean_ref', 'kicked', 'kicked_ref_anchor')))
    print()
    print(f"TABLE A2. Clean -log q by space group (nats per crystal, mean +- SE clustered by molecule), same rows as "
          f"Table A; the run's logged eval_bwd/mle and eval_test/mle split by group the same way.")
    hdr = f"{'panel':<18}" + ''.join(f"{'sg ' + str(g):>20}" for g in GROUPS)
    print(hdr)
    print('-' * len(hdr))
    for name, s in dens.items():
        print(f"{name:<18}" + ''.join(f"{fmt(s['clean'], f'sg{g}'):>20}" for g in GROUPS))
    if R.get('draws'):
        dr = R['draws']
        any_side = next(iter(dr.values()))
        print()
        print(f"TABLE B. Forward draws of {lab}'s weight average, {R['settings']['draws_per_condition']} per "
              f"condition, the trainer's eval draw, scored by the run's energy. Excess = (E_draw - E_floor)/T, nats, "
              f"T {R['temperature']}, E the stored physical energy column (exp-6 kJ/mol per molecule), E_floor the "
              f"lowest stored E over the condition's panel crystals (same rule both sides), clamped at 0 as the "
              f"trainer's; per DoF divides by the trainer's count ({any_side['n_dof']}); seed = E + 10 x density "
              f"wall; clip = the energy clip ({any_side['energy_clip']}). Means +- SE clustered by molecule. Compare "
              f"heldout with train at equal condition counts and space-group shares.")
        hdr = (f"{'side':<17}{'conds':>6}{'draws':>7}{'P50':>7}{'P90':>7}{'P99':>8}  {'mean excess (nats)':>18}"
               f"{'per DoF':>8}  {'mean seed excess':>17}{'<floor':>7}{'>clip':>7}{'pk out':>7}{'reason.':>8}"
               f"{'E mean':>9}")
        print(hdr)
        print('-' * len(hdr))
        for name, s in dr.items():
            clip = s['above_clip_share']
            print(f"{name:<17}{s['conditions']:>6}{s['draws']:>7}{s['excess_nats_p50']:>7.2f}"
                  f"{s['excess_nats_p90']:>7.2f}{s['excess_nats_p99']:>8.1f}  {fmt(s['excess_nats_mean']):>18}"
                  f"{s['excess_nats_per_dof_mean']:>8.3f}  {fmt(s['excess_seed_nats_mean']):>17}"
                  f"{s['below_floor_share']:>7.3f}{(clip if clip is not None else float('nan')):>7.3f}"
                  f"{s['packing_outside_share']:>7.3f}"
                  f"{s['reasonable_share']:>8.3f}{s['mol_energy_mean']:>9.1f}")
        print("  units: P50/P90/P99 and means in nats (kT); per DoF in nats per degree of freedom; <floor (below the "
              "panel floor), >clip (seed energy above the clip), pk out (packing outside 0.55-0.95) and reason. "
              "(trainer's reasonable mask) are shares of draws; E mean = mean physical energy, kJ/mol per molecule.")


def peak_ram_gb():
    """{'private': peak committed private memory, 'working_set': peak resident set (on Windows it counts the touched
    pages of memory-mapped store files, which are reclaimable file cache)} in GiB; Linux reports ru_maxrss."""
    try:
        import psutil
        mi = psutil.Process().memory_info()
        if hasattr(mi, 'peak_pagefile'):
            return {'private': round(mi.peak_pagefile / 2 ** 30, 2), 'working_set': round(mi.peak_wset / 2 ** 30, 2)}
        import resource
        return {'max_rss': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2)}
    except Exception:  # noqa: BLE001
        return None


def gap(a, b):
    out = {}
    for k in ('clean', 'clean_ref', 'kicked', 'kicked_ref_anchor'):
        if k in a and k in b and 'pooled' in a[k] and 'pooled' in b[k]:
            out[k] = dict(mean=a[k]['pooled']['mean'] - b[k]['pooled']['mean'],
                          se=math.sqrt(a[k]['pooled']['se'] ** 2 + b[k]['pooled']['se'] ** 2))
    return out


# ------------------------------------------------------------------------------------------------------------- main
def main():
    t_start = time.time()
    cfg_path, cfg, smiles_path = build_config()
    m = build_modeller(cfg_path)
    t_init = time.time() - t_start
    pol = m.gfn_model
    wa = getattr(m, 'weight_avg', None)
    if wa is not None:
        wa.load_into(pol)
        weights = f'weight average of {wa.steps} updates (decay {wa.decay:g})'
    else:
        weights = 'raw weights (the checkpoint holds no weight average)'
    pol.eval()
    print(f'model ready in {t_init:.0f} s: {weights}; global step {getattr(m, "step_offset", None)}; peak RAM so far '
          f'{peak_ram_gb()} GiB', flush=True)

    gen = torch.Generator().manual_seed(A.seed)
    split_of = read_split(smiles_path)
    store_dir = os.path.dirname(m.args.prior_path)

    # held-out lowest-8 panel: the test file as the trainer loaded it
    test = m.test_mol_dataset.batch
    test_ids_all = sorted({str(i) for i in test.identifier})
    rng = np.random.default_rng(A.seed)
    test_ids = (sorted(rng.choice(test_ids_all, size=A.n_heldout_molecules, replace=False).tolist())
                if 0 < A.n_heldout_molecules < len(test_ids_all) else test_ids_all)
    keep_t = torch.tensor([i for i, x in enumerate(test.identifier) if str(x) in set(test_ids)], dtype=torch.long)
    held = test.subsample_new_batch(keep_t.to(test.ptr.device))
    held_mol = mol_index(held.identifier)
    held_split = [split_of.get(str(i), 'unknown') for i in held.identifier]

    # training lowest-8 panel over the N training molecules
    train_ids = sorted(m._train_molecule_set)
    tr, tr_info, tr_floor_all = train_lowest_panel(m, train_ids)
    tr_mol = mol_index(tr.identifier)
    print(f'panels: heldout_lowest8 {int(held.num_graphs)} crystals of {len(test_ids)} molecules; train_lowest8 '
          f'{tr_info["panel_rows"]} crystals of {tr_info["panel_molecules"]} of {len(train_ids)} molecules '
          f'({tr_info["store_rows_of_molecules"]} store rows); peak RAM so far {peak_ram_gb()} GiB', flush=True)
    unif = m.prior_dataset.batch
    unif_mol = mol_index(unif.identifier)

    rule_check = verify_rule(test, store_dir, test_ids) if A.verify_rule else None
    logged = None
    if A.logged_rows_check:   # train.py _density_readouts' row draw for eval_test/mle (n_rows 4096, seed + 3)
        n_t = int(test.num_graphs)
        lr_rows = torch.randperm(n_t, generator=torch.Generator().manual_seed(int(m.args.seed) + 3))[:min(4096, n_t)]
        d = density(m, test, lr_rows.sort().values, 0, None)
        ok = d['ok'] & torch.isfinite(d['nll'])
        logged = dict(rows=int(lr_rows.numel()), nll_mean=float(d['nll'][ok].mean()),
                      nll_ref_mean=float((d['nll'] + d['log_ref'])[ok].mean()), no_chart_rows=int((~d['ok']).sum()))
        print(f'logged-rows check: eval_test/mle rows of the trainer ({logged["rows"]}): -log q {logged["nll_mean"]:.4f}, '
              f'_ref {logged["nll_ref_mean"]:.4f}', flush=True)
    if rule_check is not None:
        print(f'rule check (store_heldout.pt re-cut vs test file): {rule_check}', flush=True)

    def cap(n, seed):
        idx = torch.arange(n)
        if A.max_rows and n > A.max_rows:
            idx = torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:A.max_rows].sort().values
        return idx

    dens, per_row = {}, {}
    k = A.kick_redraws
    r = cap(int(tr.num_graphs), 1)
    dens['train_lowest8'], per_row['train_lowest8'] = density_panel(m, 'train_lowest8', tr, r, tr_mol, kicks=k, gen=gen)
    r = cap(int(held.num_graphs), 2)
    dens['heldout_lowest8'], per_row['heldout_lowest8'] = density_panel(
        m, 'heldout_lowest8', held, r, held_mol, split=[held_split[i] for i in r.tolist()], kicks=k, gen=gen)
    pr = per_row['heldout_lowest8']
    for lab_ in ('heldout_random', 'heldout_scaffold'):
        sel = torch.tensor([s == lab_ for s in pr['split']], dtype=torch.bool) & pr['ok']
        if bool(sel.any()):
            dens[lab_] = {'rows': int(sel.sum()),
                          'clean': cluster_stats(pr['nll'][sel], pr['sg'][sel], pr['mol'][sel]),
                          'clean_ref': cluster_stats((pr['nll'] + pr['log_ref'])[sel], pr['sg'][sel], pr['mol'][sel])}
            if 'kick_nll' in pr:
                dens[lab_]['kicked'] = cluster_stats(pr['kick_nll'][sel], pr['sg'][sel], pr['mol'][sel])
                dens[lab_]['kicked_ref_anchor'] = cluster_stats((pr['kick_nll'] + pr['log_ref'])[sel], pr['sg'][sel],
                                                                pr['mol'][sel])
    # the rows the trainer's density readout reads of it: 4,096 drawn with seed + 3 (train.py _density_readouts)
    n_u = int(unif.num_graphs)
    r = torch.randperm(n_u, generator=torch.Generator().manual_seed(int(m.args.seed) + 3))[:min(4096, n_u)].sort().values
    if A.max_rows and r.numel() > A.max_rows:
        r = r[cap(r.numel(), 3)]
    dens['train_uniform'], per_row['train_uniform'] = density_panel(m, 'train_uniform', unif, r, unif_mol, kicks=k,
                                                                    gen=gen)
    gaps = {'heldout - train, lowest8': gap(dens['heldout_lowest8'], dens['train_lowest8'])}
    for lab_ in ('heldout_random', 'heldout_scaffold'):
        if lab_ in dens:
            gaps[f'{lab_[8:]} - train, lowest8'] = gap(dens[lab_], dens['train_lowest8'])

    # matched draws
    draw_res, draw_rows = {}, {}
    n_dof = getattr(pol, 'live_dim', None) or m.energy_function.data_ndim
    if not A.skip_draws:
        hf, hfs = panel_floors(held)
        tf, tfs = panel_floors(tr)
        tr_panel_ids = sorted({str(i) for i in tr.identifier})
        n_mol = min(len(test_ids), len(tr_panel_ids))   # equal molecule (so condition) counts on the two sides
        draw_rng = np.random.default_rng(A.seed + 1)
        held_pick = test_ids if n_mol == len(test_ids) else sorted(
            draw_rng.choice(test_ids, size=n_mol, replace=False).tolist())
        held_conds = one_per_condition(held, held_pick)
        pick = sorted(draw_rng.choice(tr_panel_ids, size=n_mol, replace=False).tolist())
        tr_conds = one_per_condition(tr, pick)
        draw_res['train'], draw_rows['train'] = draw_side(m, 'train', tr, tr_conds, tf, tfs, tr_mol,
                                                          A.draws_per_condition, n_dof)
        draw_res['heldout'], draw_rows['heldout'] = draw_side(m, 'heldout', held, held_conds, hf, hfs, held_mol,
                                                              A.draws_per_condition, n_dof)
        # the held-out draws split by label (the same draws, rows of each label)
        hrows = draw_rows['heldout']
        clip = draw_res['heldout']['energy_clip']
        for lab_ in ('heldout_random', 'heldout_scaffold'):
            sel = torch.tensor([held_split[int(c)] == lab_ for c in hrows['cond_row'].tolist()], dtype=torch.bool)
            if bool(sel.any()):
                draw_res[lab_] = summarise_draws({k_: v[sel] for k_, v in hrows.items()}, clip, n_dof,
                                                 int(sel.sum()) // A.draws_per_condition)
        # floor rule cross-check on the training side: the panel floor against the floor over every store row
        diffs = [tf[key] - tr_floor_all[key] for key in tf if key in tr_floor_all]
        floor_note = dict(mean_kJmol=float(np.mean(diffs)), max_kJmol=float(np.max(diffs)), conditions=len(diffs))
    else:
        floor_note = None

    R = dict(label=A.label or os.path.splitext(os.path.basename(A.checkpoint))[0], checkpoint=os.path.abspath(A.checkpoint),
             config=os.path.abspath(A.config), config_used=cfg_path, weights=weights,
             global_step=getattr(m, 'step_offset', None), temperature=float(m.energy_function.temperature),
             energy_clip_armed_here=getattr(m.energy_function, 'energy_clip', None),
             energy_clip_for_draws=A.energy_clip if A.energy_clip is not None else getattr(m.energy_function,
                                                                                         'energy_clip', None),
             energy_clip_note='the clip armed here is over the scored training rows of the N loaded molecules only (the '
                              'store-file route reads only those); --energy-clip passes the run\'s own for the draws\' '
                              'above-clip share',
             settings=dict(n_train_molecules=A.n_train_molecules, n_heldout_molecules=len(test_ids),
                           draws_per_condition=A.draws_per_condition, kick_redraws=A.kick_redraws,
                           max_rows=A.max_rows, seed=A.seed, device=A.device, kick_log10_A=[m._physical['lo'],
                                                                                              m._physical['hi']]),
             rule=RULE, train_panel=tr_info, rule_check=rule_check, density=dens, gaps=gaps, draws=draw_res,
             panel_floor_vs_store_floor=floor_note, logged_rows_check=logged, seconds=round(time.time() - t_start, 1),
             peak_ram_gb=peak_ram_gb())
    path = os.path.join(_out, 'heldout_study.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(R, f, indent=1, default=float)
    torch.save({'density': per_row, 'draws': draw_rows}, os.path.join(_out, 'per_row.pt'))
    print_tables(R)
    print(f'\nwrote {path} ({R["seconds"]:.0f} s, peak RAM {R["peak_ram_gb"]} GB)', flush=True)


if __name__ == '__main__':
    main()
    os._exit(0)   # the trainer's monitor threads must not hold the process open
