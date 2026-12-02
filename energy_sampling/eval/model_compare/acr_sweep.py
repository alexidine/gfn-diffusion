"""Cross-model comparison of the acr_nov25 acridine samplers (one per MLIP), with no crystal built or scored.

Every sampler is an NF policy on the FD chart (energy_config.crystal_coordinates 'fd'), so each has an exact density
q_j (models/nf_policy.py::NFPolicy.log_density). The pool is every model's draws plus a subsample of every model's
prior anchors (its band set: states within 10 kT of its search's lowest minimum, and their C2 images). Each pool point
is scored under every model.

THE CHART IS PER MODEL. Each model's prior and conditions carry its own gas-phase-minimum acridine
(identifier acridine_<model>_gas_min): atom-pair distances differ by up to 0.08 A and the molecule radius, which sizes
the chart's length box, from 3.679 to 3.707 A. A chart row therefore names a slightly different crystal under each
model. A pool point is carried between charts through its cell parameters and handedness (FDCoordinates.to_params,
then .from_params on the target model's chart: canonicalised again), and its density under model j is read against
the common reference measure, the chart-independent quantity

    L_j(x) = log q_j(s_j(x)) - log rho_j(s_j(x))      (nats; rho_j the chart's reference density, fd_log_reference)

which density_readouts reports as -(eval_bwd/mle_ref). The same cell parameters with a slightly different molecule is
the approximation in "the same crystal" across models.

usage: python eval/model_compare/acr_sweep.py draw [--n 50000] [--anchors 50000] [--device cuda]
writes OUT/pool_<checkpoint>.npz: per pool point its source (model index, kind draw/anchor), cell parameters,
handedness, the source chart row, its row on the reference chart (MODELS[0]'s: s_ref, ok_ref), the source prior's
stored energy and split (anchors; NaN and -1 for draws), and L [n_pool, n_models] (-inf where the point has no row on
that model's chart).

       python eval/model_compare/acr_sweep.py stats [--which phase1_exit]     (CPU: tables, OUT/stats_<which>.json)
       python eval/model_compare/acr_sweep.py figs [--which phase1_exit]      (CPU: OUT/figs_<which>/*.png)"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path[:0] = ['C:/Users/mikem/Projects/mxt_gfn/gfn_diffusion', str(Path(__file__).resolve().parents[2]),
                str(Path(__file__).resolve().parent)]
import numpy as np
import torch

from energies.molecular_crystal import MolecularCrystal
from models.nf_policy import build_policy
from utils import get_gfn_init_state, uniform_discretizer
import fd_knn as _fdk

MODELS = ['macecspl', 'maceoff24m', 'umas1p1', 'umas1p2', 'esens']
LABELS = {'macecspl': 'MACE-CSP + D3', 'maceoff24m': 'MACE-OFF24', 'umas1p1': 'UMA-s 1.1', 'umas1p2': 'UMA-s 1.2',
          'esens': 'eSEN-S'}
SLUG = {'macecspl': 'mace-acr_macecspl_k0-T2.5-732e7f', 'maceoff24m': 'mace-acr_maceoff24m_k0-T2.5-2a4295',
        'umas1p1': 'uma-acr_umas1p1_k0-T2.5-6a5e71', 'umas1p2': 'uma-acr_umas1p2_k0-T2.5-4a497a',
        'esens': 'uma-acr_esens_k0-T2.5-4442a7'}
CKDIR = 'D:/crystal_datasets/acridine/checkpoints_acr_nov25'
PRIOR = 'D:/crystal_datasets/acridine/priors/acr_nov25/acr_{m}_k0.pt'
PRIOR_VIZ = 'C:/Users/mikem/AppData/Local/Temp/acr/prior_viz/{m}.npz'   # chart rows of every anchor (prior_extract.py)
OUT = 'D:/crystal_datasets/acridine/analysis/acr_nov25_compare'
BAND_OUT = OUT     # per-model band-set files (basins_<m>.npz): the band sets are the same in both batteries
#: the battery read (environment ACR_BATTERY): acr_nov25 (the MLE-only arms, priors with a held-out split) or acr_nov29
#: (MLE then TB in one run; priors rebuilt from the same band sets with nothing held out, so the acr_nov25 chart rows in
#: PRIOR_VIZ name the same states and every one of them is a training state)
BATTERY = os.environ.get('ACR_BATTERY', 'acr_nov25')
if BATTERY == 'acr_nov29':
    SLUG = {'macecspl': 'mace-acr_macecspl_k0-T2.5-39d3ec', 'maceoff24m': 'mace-acr_maceoff24m_k0-T2.5-d4c709',
            'umas1p1': 'uma-acr_umas1p1_k0-T2.5-7d4989', 'umas1p2': 'uma-acr_umas1p2_k0-T2.5-2d3bf8',
            'esens': 'uma-acr_esens_k0-T2.5-adcd6b'}
    CKDIR = 'D:/crystal_datasets/acridine/checkpoints_acr_nov29'
    OUT = 'D:/crystal_datasets/acridine/analysis/acr_nov29_compare'
elif BATTERY != 'acr_nov25':
    raise SystemExit(f'ACR_BATTERY must be acr_nov25 or acr_nov29, got {BATTERY!r}')
SG, T = 14, 2.5
KIND_DRAW, KIND_ANCHOR = 0, 1
#: map distances by fold name (fd_knn): c2 folds acridine's C2 alone, which leaves each crystal at two chart points
#: (its mirror twin: acridine is planar, so the description with the handedness flipped is the same crystal); full
#: folds both
FOLDS = {'c2': _fdk.C2_ACRIDINE, 'full': _fdk.FOLD_ACRIDINE}
FOLD_TEXT = {'none': '', 'c2': ' folded by C2 only', 'full': ' folded by C2 and the mirror'}


def checkpoint(m, which='phase1_exit'):
    """model m's checkpoint `which`; on acr_nov29 'latest' is the run's final checkpoint where it has one, else its
    highest step<N> snapshot (static on the cluster, unlike running.pt, which a live run rewrites mid-copy)"""
    if BATTERY == 'acr_nov25':
        return f'{CKDIR}/acr_nov25_mle_{m}_{SLUG[m]}_{which}.pt'
    if which == 'latest':
        import re
        final = f'{CKDIR}/acr_nov29_{m}_{SLUG[m]}_final.pt'
        if os.path.exists(final):
            return final
        steps = [int(x.group(1)) for f in Path(CKDIR).glob(f'acr_nov29_{m}_{SLUG[m]}_step*.pt')
                 if (x := re.search(r'_step(\d+)\.pt$', f.name))]
        if not steps:
            raise SystemExit(f'{m}: no final or step<N> checkpoint in {CKDIR}')
        return f'{CKDIR}/acr_nov29_{m}_{SLUG[m]}_step{max(steps)}.pt'
    return f'{CKDIR}/acr_nov29_{m}_{SLUG[m]}_{which}.pt'


def prior_split(v):
    """the battery's split of PRIOR_VIZ's states: acr_nov25's as built (1 held out), acr_nov29's all 0 (training)"""
    return v['split'] if BATTERY == 'acr_nov25' else np.zeros_like(v['split'])


def molecule_row(m):
    """One anchor of model m's prior: its molecule (the conditions file is the prior's lowest training anchor, the
    same molecule) with sg_ind and radius. Cached beside OUT: a prior takes about a minute to load."""
    cache = Path(OUT) / f'mol_{m}.pt'
    if cache.exists():
        return torch.load(cache, weights_only=False)
    d = torch.load(PRIOR.format(m=m), weights_only=False)
    row = d['prior'].subsample_new_batch(torch.tensor([0])).detach().cpu()
    del d
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(row, cache)
    return row


def energy_function(device):
    """the runs' energy function as eval/cond_panel/sampler.py::load_run builds it from the arm config (the chart, the
    condition construction), on eLJ with no MLIP: nothing is scored. The five arms differ only in the MLIP keys."""
    import yaml
    cfg = yaml.safe_load(open(Path(__file__).resolve().parents[2] / 'configs/acr_nov25/mle_maceoff24m.yaml'))
    ec = {k: v for k, v in cfg['energy_config'].items() if k not in ('mlip_dispersion', 'mlip_max_packing_coeff',
                                                                     'implausible_energy_below')}
    kw = dict(device=device, energy_function='elj', mlip_path=None, space_groups=cfg['space_groups'],
              z_primes=cfg['z_primes'], sg_conditioning=cfg.get('sg_conditioning', False),
              temperature_conditioning=cfg.get('temperature_conditioning', False),
              zp_conditioning=cfg.get('zp_conditioning', False),
              vector_conditioning=cfg.get('vector_conditioning', False),
              vector_conditioning_dim=cfg.get('vector_conditioning_dim'),
              embedding_conditioning=cfg.get('embedding_conditioning', False),
              embedding_conditioning_dim=cfg.get('embedding_conditioning_dim'))
    kw.update(ec)
    kw.update(energy_function='elj', mlip_path=None, internal_oom_recovery=False)
    assert kw['crystal_coordinates'] == 'fd' and kw['space_groups'] == [SG] and float(kw['temperature']) == T
    ef = MolecularCrystal(**kw)
    ef.set_n_molecules(1)
    return ef


def load_policy(m, device, which='phase1_exit'):
    ck = torch.load(checkpoint(m, which), map_location='cpu', weights_only=False)
    gcfg = dict(ck['gfn_config'], device=device)
    gfn = build_policy(gcfg).to(device)
    gfn.load_state_dict(ck['model_eval'] if 'model_eval' in ck else ck['model_train'], strict=True)
    gfn.eval()
    step = int(ck['modeller_state']['step_ind']) + int(ck['modeller_state'].get('step_offset', 0) or 0)
    return gfn, int(ck.get('train_T') or 10), step


def tiled(row, n, device):
    return row.subsample_new_batch(torch.zeros(n, dtype=torch.long)).to(device)


def condition(ef, row, n, device):
    mb = tiled(row, n, device)
    mb.orient_molecule(mode='standard')
    mb, _, cond, _ = ef.condition_samples(mb, temperature=T * torch.ones(n, device=device),
                                          sg_inds=torch.full((n,), SG, device=device, dtype=torch.long),
                                          z_primes=torch.ones(n, device=device, dtype=torch.long))
    return mb, cond


@torch.no_grad()
def draw(gfn, eval_T, ef, row, n, device, chunk=1024):
    out = []
    for lo in range(0, n, chunk):
        b = min(chunk, n - lo)
        mb, cond = condition(ef, row, b, device)
        frame = getattr(gfn, 'standard_frames', None)
        with (frame() if frame is not None else torch.no_grad()):
            states, *_ = gfn.get_traj_fwd(get_gfn_init_state(b, ef.data_ndim, device),
                                          lambda k: uniform_discretizer(k, eval_T), None, cond, mb)
        out.append(states[:, -1].float().cpu())
    return torch.cat(out)


def to_params(ef, s, radius):
    """chart rows s [n, d] (FD slot layout) on the chart at `radius` -> ([n, 12] cell parameters, [n] handedness)"""
    fc = ef.fd_coordinates_for(SG, float(radius))
    p, h, _ = fc.to_params(ef.fd_layout.unpack(SG, s).double().clamp(-1 + 1e-6, 1 - 1e-6))
    return p, h


def to_chart(ef, params, hand, radius, chunk=20000):
    """cell parameters of CANONICAL crystals (every pool point comes off a chart, which holds canonical crystals only)
    on the chart at `radius` -> ([n] ok, [n, d] rows, [n] log reference density). FDCoordinates.from_params without
    its canonicalisation, which a radius does not enter: the chart map alone, on the CPU. ok is False where the
    crystal falls outside this chart's length box (the box scales with the radius)."""
    from energies.fd_coordinates import S_TOL
    from mxtaltools.crystal_fd.description import CrystalDescription
    fc = ef.fd_coordinates_for(SG, float(radius))
    n = params.shape[0]
    ok = torch.zeros(n, dtype=torch.bool)
    s = torch.zeros(n, ef.data_ndim)
    lr = torch.zeros(n, dtype=torch.float64)
    for lo in range(0, n, chunk):
        p = params[lo:lo + chunk].double()
        desc = CrystalDescription.from_crystal_params(SG, p[:, :3], p[:, 3:6], p[:, 6:9], p[:, 9:12],
                                                      hand[lo:lo + chunk].double().reshape(-1, 1))
        y, _ = fc.chart.inverse(desc)
        u = fc._unit_of(y, fc.chart)
        inside = ((u >= -S_TOL) & (u <= 1 + S_TOL)).all(1) & torch.isfinite(u).all(1)
        idx = torch.arange(lo, lo + p.shape[0])[inside]
        if idx.numel():
            sr = 2 * u[inside].clamp(0.0, 1.0) - 1
            ok[idx] = True
            s[idx] = ef.fd_layout.pack(SG, sr.float())
            lr[idx] = fc.to_params(sr)[2].double()
    return ok, s, lr


@torch.no_grad()
def log_q(gfn, ef, row, s, device, chunk=1024):
    out = []
    for lo in range(0, s.shape[0], chunk):
        b = min(chunk, s.shape[0] - lo)
        mb, cond = condition(ef, row, b, device)
        out.append(gfn.log_density(s[lo:lo + b].to(device), cond, mb).double().flatten().cpu())
    return torch.cat(out)


def cmd_draw(a):
    dev = a.device
    torch.set_num_threads(4)                      # the dev box is shared: light local compute
    if dev == 'cuda':
        torch.cuda.set_per_process_memory_fraction(0.4)
    torch.manual_seed(0)
    ef = energy_function(dev)
    rows = {m: molecule_row(m) for m in MODELS}
    radius = {m: float(rows[m].radius.reshape(-1)[0]) for m in MODELS}
    src, kind, params, hand, s_src, energy, split = [], [], [], [], [], [], []
    steps = {}
    g = np.random.default_rng(0)
    for i, m in enumerate(MODELS):
        t0 = time.time()
        gfn, eval_T, steps[m] = load_policy(m, dev, a.which)
        x = draw(gfn, eval_T, ef, rows[m], a.n, dev)
        del gfn
        torch.cuda.empty_cache()
        p, h = to_params(ef, x, radius[m])
        src.append(np.full(a.n, i)), kind.append(np.full(a.n, KIND_DRAW)), params.append(p), hand.append(h)
        s_src.append(x), energy.append(np.full(a.n, np.nan)), split.append(np.full(a.n, -1))
        # anchors (--anchors > 0): a uniform subsample of the prior's anchors with a chart point (states and C2 images)
        n_anchor = 0
        if a.anchors > 0:
            z = np.load(PRIOR_VIZ.format(m=m))
            good = np.flatnonzero(z['ok'])
            pick = np.sort(g.choice(good, size=min(a.anchors, good.size), replace=False))
            sa = torch.as_tensor(z['s'][pick]).float()
            p, h = to_params(ef, sa, radius[m])
            src.append(np.full(pick.size, i)), kind.append(np.full(pick.size, KIND_ANCHOR)), params.append(p)
            hand.append(h), s_src.append(sa), energy.append(z['e'][pick]), split.append(prior_split(z)[pick])
            n_anchor = pick.size
        print(f'{m}: {a.n} draws (step {steps[m]}), {n_anchor} anchors, {time.time() - t0:.0f} s', flush=True)
    src, kind = np.concatenate(src), np.concatenate(kind)
    params, hand, s_src = torch.cat(params), torch.cat(hand), torch.cat(s_src)
    energy, split = np.concatenate(energy), np.concatenate(split)
    L = np.full((len(src), len(MODELS)), -np.inf)
    roundtrip = {}
    for j, m in enumerate(MODELS):
        t0 = time.time()
        ok, s_j, lr = to_chart(ef, params, hand, radius[m])
        own = torch.as_tensor(src == j) & ok
        roundtrip[m] = float((s_j[own] - s_src[own]).abs().max()) if bool(own.any()) else float('nan')
        gfn, _, _ = load_policy(m, dev, a.which)
        lq = log_q(gfn, ef, rows[m], s_j[ok], dev)
        del gfn
        torch.cuda.empty_cache()
        L[ok.numpy(), j] = (lq - lr[ok]).numpy()
        if j == 0:   # every point's row on one reference chart, for the geometric statistics
            s_ref, ok_ref = s_j.numpy(), ok.numpy()
        print(f'scored under {m}: {int(ok.sum())} of {len(src)} have a chart row; own-chart round trip max |ds| '
              f'{roundtrip[m]:.2e}; {time.time() - t0:.0f} s', flush=True)
    out = Path(OUT) / f'pool_{a.which}.npz'
    np.savez(out, src=src, kind=kind, params=params.numpy(), hand=hand.numpy(), s_src=s_src.numpy(), energy=energy,
             split=split, s_ref=s_ref, ok_ref=ok_ref,
             L=L, models=np.array(MODELS), radius=np.array([radius[m] for m in MODELS]),
             steps=np.array([steps[m] for m in MODELS]))
    print(out)


def score_descriptions(ef, params, hand, models, rows, radius, which, dev, ops):
    """L_j at each description in ops (fd_knn fold ops) of every crystal: [n, len(ops), n_models], -inf where the
    description has no row on model j's chart. A description is canonicalised onto each chart (from_params), as
    modes.py scores a minimum's images."""
    import fd_knn
    n = len(params)
    out = np.full((n, len(ops), len(models)), -np.inf)
    for j, m in enumerate(models):
        fc = ef.fd_coordinates_for(SG, radius[m])
        gfn, _, _ = load_policy(m, dev, which)
        for o, (R0, fl) in enumerate(ops):
            pi, hi = fd_knn.images(params, hand, R0, fl)
            for lo in range(0, n, 50000):
                r = fc.from_params(torch.as_tensor(pi[lo:lo + 50000]), torch.as_tensor(hi[lo:lo + 50000]))
                ok = r.ok
                s_j = ef.fd_layout.pack(SG, r.s[ok].float())
                lr = fc.to_params(r.s[ok].double())[2].double()
                lq = log_q(gfn, ef, rows[m], s_j, dev)
                idx = lo + torch.nonzero(ok).flatten().numpy()
                out[idx, o, j] = (lq - lr).numpy()
            print(f'  {m}: description {o} scored', flush=True)
        del gfn
        torch.cuda.empty_cache()
    return out


def cmd_fold(a):
    """Crystal-level densities for the pool: each point's density under every model summed over its four descriptions
    (fd_knn.FOLD_ACRIDINE: itself, C2 image, mirror twin, both), which the chart holds at four separate points. The
    pool file keeps the single-description L as L_single, the per-description values as L_desc, and L becomes the
    crystal-level log density (logsumexp over descriptions). --n_sub > 0 keeps that many points per (model, kind)
    group, at random, and drops the rest (the density costs ~2.4 ms per point and description on the shared GPU). The
    pool as it was is copied to pool_<which>_single.npz."""
    import shutil
    import fd_knn
    dev = a.device
    torch.set_num_threads(4)
    if dev == 'cuda':
        torch.cuda.set_per_process_memory_fraction(0.4)
    path = Path(OUT) / f'pool_{a.which}.npz'
    z = dict(np.load(path))
    if 'L_desc' in z:
        raise SystemExit(f'{path} already holds crystal-level densities (L_desc present)')
    shutil.copyfile(path, Path(OUT) / f'pool_{a.which}_single.npz')
    if a.n_sub > 0:
        g = np.random.default_rng(0)
        keep = []
        for key in np.unique(z['src'] * 2 + z['kind']):
            ix = np.flatnonzero(z['src'] * 2 + z['kind'] == key)
            keep.append(np.sort(g.choice(ix, min(a.n_sub, len(ix)), replace=False)))
        keep = np.concatenate(keep)
        n0 = len(z['src'])
        z = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim and len(v) == n0 else v) for k, v in z.items()}
        print(f'subsampled to {len(keep):,} points ({a.n_sub:,} per model and kind)', flush=True)
    models = list(z['models'])
    ef = energy_function(dev)
    rows = {m: molecule_row(m) for m in models}
    radius = {m: float(rows[m].radius.reshape(-1)[0]) for m in models}
    t0 = time.time()
    Ld = score_descriptions(ef, z['params'].astype(np.float64), z['hand'].astype(np.float64), models, rows, radius,
                            a.which, dev, fd_knn.FOLD_ACRIDINE)
    both = np.isfinite(Ld[:, 0]) & np.isfinite(z['L'])
    diff = np.abs(Ld[:, 0][both] - z['L'][both])
    print(f'scored {len(Ld):,} points x {Ld.shape[1]} descriptions x {len(models)} models: {time.time() - t0:.0f} s; '
          f'identity description vs the stored L: |diff| median {np.median(diff):.4f}, 99th pct '
          f'{np.percentile(diff, 99):.4f}, max {diff.max():.4f} nats (log_q repeats differ by up to ~0.16 nats on the '
          f'GPU: median 0.007 on 2,000 eSEN-S points, 2026-12-02)', flush=True)
    if np.median(diff) > 0.05:
        raise SystemExit('the identity description does not reproduce the stored L: not writing')
    with np.errstate(divide='ignore'):
        Lc = np.logaddexp.reduce(Ld, axis=1)
    gain = Lc - z['L']
    fin = np.isfinite(gain)
    print(f'crystal-level minus single-description log q: median {np.median(gain[fin]):.3f}, 5th/95th pct '
          f'{np.percentile(gain[fin], 5):.3f} / {np.percentile(gain[fin], 95):.3f} nats (log 4 = 1.386 if the four '
          f'descriptions carry equal density)')
    z.update(L_single=z['L'], L_desc=Ld, L=Lc)
    np.savez(path, **z)
    print(path)


# ---------------------------------------------------------------- statistics (CPU, from the pool file alone)

ROWS = ['log c', 'log a', 'log b', 's (monoclinic angle)', 't_x', 't_y', 't_z', 'theta (axis polar)',
        'phi (axis azimuth)', 'r (rotation angle)']
KT = 2.494339                      # kJ/mol at 300 K
BANDS = [(0, 1), (1, 3), (3, 10)]  # anchor energy above its prior's lowest anchor, kT
ABANDON_PCT = 1.0                  # an anchor is abandoned by model j when L_j there is below this percentile of L_j
#                                    over j's own draws
K_NN = 5


def wrap_mask():
    from energies.fd_coordinates import FDCoordinates
    m = list(FDCoordinates(SG, 3.7).wrap_mask)
    assert len(m) == len(ROWS), m
    return np.array(m, dtype=bool)


def embed(s, wrap):
    """chart rows -> Euclidean coordinates for distances: a circle row (period 2) becomes (cos, sin) of radius 1/pi,
    so a short step along it keeps its length and the seam is closed"""
    cols = [s[:, ~wrap]]
    a = np.pi * s[:, wrap]
    cols += [np.cos(a) / np.pi, np.sin(a) / np.pi]
    return np.concatenate(cols, 1)


def w1(a, b, circular=False, grid=2001):
    """1-D Wasserstein-1 between samples on [-1, 1] (period 2 when circular: the CDF difference less its median)"""
    t = np.linspace(-1, 1, grid)
    d = np.searchsorted(np.sort(a), t, side='right') / len(a) - np.searchsorted(np.sort(b), t, side='right') / len(b)
    if circular:
        d = d - np.median(d)
    return float(np.abs(d).sum() * (t[1] - t[0]))


def sliced_w(a, b, n_proj=200, seed=0):
    """sliced Wasserstein-1: the mean 1-D W1 over random unit directions"""
    g = np.random.default_rng(seed)
    out = []
    n = min(len(a), len(b))
    for _ in range(n_proj):
        v = g.standard_normal(a.shape[1])
        v /= np.linalg.norm(v)
        pa, pb = np.sort(a @ v)[np.linspace(0, len(a) - 1, n).astype(int)], np.sort(b @ v)[
            np.linspace(0, len(b) - 1, n).astype(int)]
        out.append(np.abs(pa - pb).mean())
    return float(np.mean(out))


def prdc(real, fake, k=K_NN):
    """precision, recall, density, coverage (Naeem et al. 2020) of `fake` against `real`, k-NN balls in the embedding"""
    from sklearn.neighbors import NearestNeighbors
    r_rad = NearestNeighbors(n_neighbors=k + 1).fit(real).kneighbors(real)[0][:, -1]
    f_rad = NearestNeighbors(n_neighbors=k + 1).fit(fake).kneighbors(fake)[0][:, -1]
    nn_r = NearestNeighbors(n_neighbors=k).fit(real)
    d_fr, i_fr = nn_r.kneighbors(fake)                          # each fake point's k nearest real points
    inside = d_fr < r_rad[i_fr]
    precision = float(inside.any(1).mean())
    density = float(inside.sum(1).mean() / k)
    d_rf = NearestNeighbors(n_neighbors=1).fit(fake).kneighbors(real)[0][:, 0]
    coverage = float((d_rf < r_rad).mean())
    nn_f = NearestNeighbors(n_neighbors=k).fit(fake)
    d_rf2, i_rf2 = nn_f.kneighbors(real)
    recall = float((d_rf2 < f_rad[i_rf2]).any(1).mean())
    return dict(precision=precision, recall=recall, density=density, coverage=coverage)


def table(title, caption, rows, cols, cells, fmt='{:8.3f}'):
    w = max(len(r) for r in rows) + 2
    print(f'\n{title}\n{caption}')
    print(' ' * w + ''.join(f'{c:>16s}' for c in cols))
    for r, line in zip(rows, cells):
        print(f'{r:<{w}s}' + ''.join(f'{fmt.format(v):>16s}' for v in line))


def stats_priors(out, labels, nm, A, H, L, e, thr):
    """stats section 2: each model's density on each prior's training states (pools drawn with anchors)"""
    nll = np.full((nm, nm), np.nan)
    band_rows, band_abandon = [], []
    for i in range(nm):
        e0 = e[A[i]].min()
        nll[i] = [-L[A[i], j].mean() for j in range(nm)]
        for lo, hi in BANDS:
            sel = A[i][(e[A[i]] - e0 >= lo * KT) & (e[A[i]] - e0 < hi * KT)]
            band_rows.append(f'{labels[i]} states {lo}-{hi} kT (n {len(sel):,})')
            band_abandon.append([float((L[sel, j] < thr[j]).mean()) if len(sel) else np.nan for j in range(nm)])
    out.update(prior_nll=nll.tolist(), prior_band_rows=band_rows, prior_band_abandoned=band_abandon)
    table('Mean -L of each prior\'s training states under each sampler (nats; lower = denser)',
          f'Rows: the prior (each model\'s band set: states within 10 kT of its search minimum and their C2 images), '
          f'{min(out["n_anchors"]):,}+ training anchors each. The diagonal is the trainer\'s eval_bwd/mle_anchors_ref '
          f'up to its energy window.', labels, labels, nll)
    table(f'Fraction of each prior\'s states abandoned by each sampler, by energy band',
          f'Abandoned: L_col below the {ABANDON_PCT:g}th percentile of L_col over the column model\'s own draws (a '
          f'state the sampler draws less densely than 99% of what it draws). Energy above the row prior\'s lowest '
          f'training anchor, 300 K.', band_rows, labels, band_abandon)
    gap = [(-L[H[i], i].mean()) - (-L[A[i], i].mean()) for i in range(nm)]
    out['heldout_gap_own'] = gap
    table('Held-out gap on each model\'s own prior (nats)',
          'Mean -L on held-out anchors (descent groups held out whole) minus mean -L on training anchors; the same '
          'model and chart.', labels, ['gap'], [[g] for g in gap])



def cmd_stats(a):
    import json
    z = np.load(Path(OUT) / f'pool_{a.which}.npz')
    models = list(z['models'])
    labels = [LABELS[m] for m in models]
    nm = len(models)
    src, kind, L, e, split = z['src'], z['kind'], z['L'], z['energy'], z['split']
    D = [np.flatnonzero((src == i) & (kind == KIND_DRAW)) for i in range(nm)]
    A = [np.flatnonzero((src == i) & (kind == KIND_ANCHOR) & (split == 0)) for i in range(nm)]   # training anchors
    H = [np.flatnonzero((src == i) & (kind == KIND_ANCHOR) & (split == 1)) for i in range(nm)]   # held-out anchors
    out = {'which': a.which, 'models': models, 'steps': z['steps'].tolist(),
           'n_draws': [len(d) for d in D], 'n_anchors': [len(x) for x in A], 'n_heldout': [len(x) for x in H]}
    finite = np.isfinite(L).all(1)
    out['points_without_a_row_on_some_chart'] = int((~finite).sum())

    # 1. divergences between the samplers, from the draws
    kl = np.zeros((nm, nm)); kl_se = np.zeros((nm, nm)); ovl = np.zeros((nm, nm)); js = np.zeros((nm, nm))
    for i in range(nm):
        d = D[i][finite[D[i]]]
        for j in range(nm):
            r = L[d, i] - L[d, j]
            kl[i, j], kl_se[i, j] = r.mean(), r.std() / np.sqrt(len(r))
            ovl[i, j] = np.minimum(1.0, np.exp(-r)).mean()
    for i in range(nm):
        for j in range(nm):
            di, dj = D[i][finite[D[i]]], D[j][finite[D[j]]]
            mi = np.logaddexp(L[di, i], L[di, j]) - np.log(2)
            mj = np.logaddexp(L[dj, i], L[dj, j]) - np.log(2)
            js[i, j] = 0.5 * (L[di, i] - mi).mean() + 0.5 * (L[dj, j] - mj).mean()
    out.update(kl=kl.tolist(), kl_se=kl_se.tolist(), overlap=ovl.tolist(), js=js.tolist())
    n_d = min(out['n_draws'])
    table('KL(row || column) between samplers (nats)',
          f'Mean of L_row - L_col over {n_d:,} draws of the row model ({a.which}); L = log q against the common '
          f'reference measure. 0 on the diagonal; standard errors in the json (kl_se).', labels, labels, kl)
    table('Overlap of the samplers: E_row[min(1, q_col / q_row)] (1 = identical, 0 = disjoint)',
          'Integral of min(q_row, q_col), estimated from the row model\'s draws; the two triangles estimate the '
          'same number from either side.', labels, labels, ovl)
    table('Jensen-Shannon divergence (nats; ln 2 = 0.693 is disjoint)', 'From both models\' draws.', labels, labels, js)

    # 2. the priors: each model's density on each prior's states
    thr = np.array([np.percentile(L[D[j], j], ABANDON_PCT) for j in range(nm)])
    out['abandon_threshold'] = thr.tolist()
    has_prior = all(len(x) for x in A)
    if has_prior:
        stats_priors(out, labels, nm, A, H, L, e, thr)
    # 3. geometry on one reference chart (MODELS[0]'s), draws only
    wrap = wrap_mask()
    s = z['s_ref']
    Dg = [d[z['ok_ref'][d]] for d in D]
    w = np.zeros((nm, nm, len(ROWS)))
    for i in range(nm):
        for j in range(i + 1, nm):
            for k in range(len(ROWS)):
                w[i, j, k] = w[j, i, k] = w1(s[Dg[i], k], s[Dg[j], k], circular=bool(wrap[k]))
    out['w1_rows'] = w.tolist()
    pairs = [(i, j) for i in range(nm) for j in range(i + 1, nm)]
    table('1-D Wasserstein-1 between samplers\' draws, per chart row (chart units; rows span [-1, 1])',
          f'On {labels[0]}\'s chart; circular W1 on the circle rows. Last row: the largest W1 between two halves of '
          f'one model\'s draws, the noise floor.', [f'{labels[i]} | {labels[j]}' for i, j in pairs] + ['noise floor'],
          [r.split(' ')[0] + (' (circ)' if wrap[k] else '') for k, r in enumerate(ROWS)],
          [w[i, j] for i, j in pairs]
          + [[max(w1(s[Dg[i][::2], k], s[Dg[i][1::2], k], circular=bool(wrap[k])) for i in range(nm))
              for k in range(len(ROWS))]])
    emb = embed(s, wrap)
    sw = np.zeros((nm, nm))
    for i, j in pairs:
        sw[i, j] = sw[j, i] = sliced_w(emb[Dg[i]], emb[Dg[j]])
    half = [sliced_w(emb[Dg[i][::2]], emb[Dg[i][1::2]]) for i in range(nm)]
    out.update(sliced_w=sw.tolist(), sliced_w_halves=half)
    table('Sliced Wasserstein-1 between samplers\' draws (chart units)',
          'Mean 1-D W1 over 200 random directions in the embedded chart (circle rows as cos/sin). Diagonal: two '
          'halves of the same model\'s draws, the noise floor.', labels, labels,
          [[half[i] if i == j else sw[i, j] for j in range(nm)] for i in range(nm)])

    # 4. k-NN precision / recall / density / coverage
    cap = a.knn_cap
    sub = [g[np.random.default_rng(1).permutation(len(g))[:cap]] for g in Dg]
    if not has_prior:
        path = Path(OUT) / f'stats_{a.which}.json'
        path.write_text(json.dumps(out, indent=1))
        print('\n' + str(path) + '  (no prior anchors in the pool: prior sections skipped)')
        return
    Ag = [x[z['ok_ref'][x]] for x in A]
    subA = [g[np.random.default_rng(2).permutation(len(g))[:cap]] for g in Ag]
    pr_prior = [prdc(emb[subA[i]], emb[sub[i]]) for i in range(nm)]
    out['prdc_vs_own_prior'] = pr_prior
    table(f'Each sampler against its own prior (k-NN, k = {K_NN})',
          f'Real = the prior\'s training anchors, fake = the sampler\'s draws, {cap:,} of each, embedded chart. '
          f'Precision: draws inside the prior\'s support; recall: prior states inside the draws\' support; density '
          f'~1 for matched densities; coverage: prior states with a draw inside their k-NN ball.', labels,
          ['precision', 'recall', 'density', 'coverage'], [[p[k] for k in ('precision', 'recall', 'density', 'coverage')]
                                                            for p in pr_prior])
    cov = np.zeros((nm, nm))
    for i in range(nm):
        for j in range(nm):
            cov[i, j] = prdc(emb[subA[i]], emb[sub[j]])['coverage'] if i != j else pr_prior[i]['coverage']
    out['coverage_prior_by_sampler'] = cov.tolist()
    table('Coverage of each prior (row) by each sampler\'s draws (column)',
          f'Fraction of the row prior\'s states with a column-model draw inside their k-NN ball ({cap:,} of each).',
          labels, labels, cov)
    path = Path(OUT) / f'stats_{a.which}.json'
    path.write_text(json.dumps(out, indent=1))
    print('\n' + str(path))


# ---------------------------------------------------------------- figures (CPU)

UMAP_K = 15
RG = 3.2495                        # acridine's radius of gyration (MACE-CSP geometry; the five differ by < 0.03 A)
COL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']   # validated categorical slots 1-5 (light)
INK, MUTED, GRID = '#2b2b29', '#6b6a64', '#e4e3de'


def map_set(z, a, g, k):
    """the points a map is fitted on (a.umap_fit training anchors of all priors, a.umap_draws draws per model) and their
    glued-FD k-NN graph with k neighbours plus each point itself first (UMAP's convention), cached beside the pool:
    (A, D, fit, idx [n, k], dist [n, k], chart embedding)"""
    import fd_knn
    src, kind, split, ok = z['src'], z['kind'], z['split'], z['ok_ref']
    nm = len(z['models'])
    A = np.flatnonzero((kind == KIND_ANCHOR) & (split == 0) & ok)
    A = A[g.permutation(len(A))[:a.umap_fit]]
    D = [np.flatnonzero((src == i) & (kind == KIND_DRAW) & ok) for i in range(nm)]
    D = [d[g.permutation(len(d))[:a.umap_draws]] for d in D]
    fit = np.concatenate([A] + D)
    emb = embed(z['s_ref'], wrap_mask())
    fold = getattr(a, 'fold', 'none')
    cache = Path(OUT) / f'fdgraph_{a.which}_{a.umap_fit}_{a.umap_draws}_{fold}.npz'
    if cache.exists():
        c = np.load(cache)
        if np.array_equal(c['fit'], fit) and c['idx'].shape[1] >= k:
            return A, D, fit, c['idx'][:, :k], c['dist'][:, :k], emb
    if a.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(0.4)
    torch.set_num_threads(4)
    t0 = time.time()
    if fold in FOLDS:   # the distance folded by the molecule's symmetry: min over B's descriptions
        idx, dist, npairs = fd_knn.knn_graph_folded(z['params'][fit], z['hand'][fit], SG, RG, FOLDS[fold],
                                                    k=k - 1, candidates=max(64, 2 * k), device=a.device)
    else:
        idx, dist, npairs = fd_knn.knn_graph(z['params'][fit], z['hand'][fit], SG, RG, k=k - 1,
                                             candidates=max(64, 2 * k), device=a.device)
    missing = idx < 0                                    # a node with fewer edges than k: pad with itself, far away
    idx[missing] = np.nonzero(missing)[0]
    dist[missing] = np.max(dist[np.isfinite(dist)])
    idx = np.concatenate([np.arange(len(fit))[:, None], idx], 1)
    dist = np.concatenate([np.zeros((len(fit), 1)), dist], 1)
    print(f'FD k-NN graph ({fold} fold) of {len(fit):,} points, k {k}: {npairs:,} exact pairs, {time.time() - t0:.0f} s; '
          f'{int(missing.any(1).sum())} nodes padded', flush=True)
    np.savez(cache, fit=fit, idx=idx, dist=dist)
    return A, D, fit, idx, dist, emb


def umap_layout(idx, dist, emb, n_neighbors, min_dist):
    import umap
    return umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, random_state=0,
                     precomputed_knn=(idx[:, :n_neighbors], dist[:, :n_neighbors], None)).fit_transform(emb)


def cmd_umapgrid(a):
    """UMAP layouts of one FD graph over a grid of n_neighbors x min_dist, every model's draws in its colour"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    z = np.load(Path(OUT) / f'pool_{a.which}.npz')
    labels = [LABELS[m] for m in z['models']]
    g = np.random.default_rng(0)
    nns, mds = a.grid_n_neighbors, a.grid_min_dist
    A, D, fit, idx, dist, emb = map_set(z, a, g, max(nns))
    fig, axes = plt.subplots(len(mds), len(nns), figsize=(4.6 * len(nns), 4.4 * len(mds)), squeeze=False)
    who = np.concatenate([np.full(len(d), i) for i, d in enumerate(D)])
    order = g.permutation(len(who))
    for r, md in enumerate(mds):
        for c, nn in enumerate(nns):
            t0 = time.time()
            y = umap_layout(idx, dist, emb[fit], nn, md)
            yA, yD = y[:len(A)], y[len(A):]
            ax = axes[r, c]
            ax.scatter(yA[:, 0], yA[:, 1], s=0.3, c=GRID, rasterized=True)
            ax.scatter(yD[order, 0], yD[order, 1], s=1.5, c=np.array(COL)[who[order]], alpha=0.6, linewidths=0,
                       rasterized=True)
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_title(f'n_neighbors {nn}, min_dist {md}', loc='left', fontsize=9, color=INK)
            print(f'n_neighbors {nn}, min_dist {md}: {time.time() - t0:.0f} s', flush=True)
    for i, lab in enumerate(labels):
        axes[0, -1].scatter([], [], s=20, c=COL[i], label=lab)
    axes[0, -1].legend(loc='upper left', bbox_to_anchor=(1.0, 1.0))
    fig.suptitle(f'UMAP settings on one glued-FD k-NN graph ({len(A):,} prior states in grey, {len(D[0]):,} draws per '
                 f'model; {a.which})', x=0.01, ha='left', color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = Path(OUT) / f'figs_{a.which}' / 'umap_grid.png'
    fig.savefig(out, dpi=110)
    print(out)


KNOWN_FORMS = ('C:/Users/mikem/Projects/mxt_gfn/MXtalTools/configs/crystal_searches/acr_zp1_sep30/known_forms.pt')
KNOWN_MINIMA = 'D:/crystal_datasets/acridine/campaigns/acr_mlip_nov19/{m}_known_minima.pt'
FORM_MARKER = {'ACRDIN04': '*', 'ACRDIN12': 'D'}


def landmark_set(models):
    """the known P2_1/c Z' = 1 forms: the experimental pair (known_forms.pt: CSD structures, old-MACE optimised) and
    each model's minimum from each (the nov19 known runs), as (labels, form names, source index (-1 experimental),
    [n, 12] params, [n] hand). A minimum is named by the experimental form it is nearest to in the glued FD distance."""
    from mxtaltools.crystal_fd.metric import GluedFDMetric, canonical
    kf = torch.load(KNOWN_FORMS, weights_only=False)
    names = list(kf['identifier'])
    P = [kf['params'].double()]
    H = [kf['hand'].reshape(-1).double()]
    src = [-1] * len(names)
    for i, m in enumerate(models):
        for r in torch.load(KNOWN_MINIMA.format(m=m), weights_only=False):
            P.append(r.full_cell_parameters().reshape(1, 12).double().cpu())
            H.append(r.aunit_handedness.reshape(-1)[:1].double().cpu())
            src.append(i)
    P, H = torch.cat(P), torch.cat(H)
    gm = GluedFDMetric(SG, RG)
    can = canonical(SG, P, H)
    A, B = gm.prepare_glued(can)
    n = len(P)
    form = []
    for k in range(n):
        d = torch.stack([torch.minimum(gm.pairs(A, torch.tensor([k]), B, torch.tensor([e])),
                                       gm.pairs(A, torch.tensor([e]), B, torch.tensor([k]))) for e in range(len(names))])
        form.append(names[int(d.flatten().argmin())])
    return form, np.array(src), P.numpy(), H.numpy()


def cmd_landmarks(a):
    """the known forms on a saved map (figs' layout): each placed at the median map position of its LM_K nearest fit
    points in the map's FD distance (folded the same way), with a table of those distances"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import fd_knn
    LM_K = 3
    z = np.load(Path(OUT) / f'pool_{a.which}.npz')
    models = list(z['models'])
    labels = [LABELS[m] for m in models]
    nm = len(models)
    fig_dir = Path(OUT) / (f'figs_{a.which}' + ('' if a.fold == 'none' else f'_{a.fold}'))
    lay = np.load(fig_dir / f'layout_{a.n_neighbors}_{a.min_dist}.npz')
    fit, y, nA = lay['fit'], lay['y'], int(lay['n_anchors'])
    form, lsrc, LP, LH = landmark_set(models)
    if a.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(0.4)
    torch.set_num_threads(4)
    t0 = time.time()
    if a.fold in FOLDS:   # the folded distance: min over the map points' descriptions
        ti, td = fd_knn.brute_folded(LP, LH, z['params'][fit], z['hand'][fit], SG, RG, FOLDS[a.fold], k=LM_K,
                                     device=a.device)
    else:
        ti, td = fd_knn.brute(LP, LH, z['params'][fit], z['hand'][fit], SG, RG, k=LM_K, device=a.device)
    print(f'landmark distances: {time.time() - t0:.0f} s', flush=True)
    pos = np.median(y[ti], axis=1)
    who = np.full(len(fit), -1)
    who[nA:] = np.concatenate([np.full(int(n), i) for i, n in enumerate(lay['n_draws'])])
    src_fit = np.where(who >= 0, who, z['src'][fit])
    rows, cells = [], []
    for r in range(len(LP)):
        lab = 'experimental (old-MACE optimised)' if lsrc[r] < 0 else f'{labels[lsrc[r]]} minimum'
        rows.append(f'{form[r]}  {lab}')
        j = ti[r, 0]
        near = f"{'draw' if who[j] >= 0 else 'prior state'} of {labels[src_fit[j]]}"
        cells.append((td[r, 0], td[r].mean(), near))
    w = max(len(s) for s in rows) + 2
    print(f'\nKnown forms on the map ({a.which}; fold {a.fold}; n_neighbors {a.n_neighbors}, min_dist {a.min_dist})')
    print(f'Glued FD distance (A) from each landmark to its nearest of the {len(fit):,} map points, and the mean over its '
          f'{LM_K} nearest; under 0.05 A is the same crystal, ~1-2 A is a typical neighbour spacing in this set.')
    print(f'{"":<{w}s}{"nearest (A)":>14s}{f"mean of {LM_K} (A)":>16s}   nearest point')
    for s, (d0, dm, near) in zip(rows, cells):
        print(f'{s:<{w}s}{d0:14.3f}{dm:16.3f}   {near}')
    fig, ax = plt.subplots(figsize=(10, 8))
    yA, yD = y[:nA], y[nA:]
    ax.scatter(yA[:, 0], yA[:, 1], s=0.5, c=GRID, rasterized=True)
    order = np.random.default_rng(0).permutation(len(yD))
    ax.scatter(yD[order, 0], yD[order, 1], s=2, c=np.array(COL)[who[nA:][order]], alpha=0.5, linewidths=0,
               rasterized=True)
    from matplotlib.transforms import offset_copy
    for r in range(len(LP)):
        big = form[r] == 'ACRDIN04'
        if lsrc[r] < 0:   # the experimental structure at its place
            ax.scatter(*pos[r], s=320 if big else 150, marker=FORM_MARKER.get(form[r], 'o'), c=INK,
                       edgecolors='white', linewidths=1.2, zorder=6)
            continue
        # each model's minimum of the form on a ring around the experimental marker, at the model's own angle, with a
        # tick to where it actually lands
        ang = np.pi / 2 + 2 * np.pi * lsrc[r] / nm
        dx, dy = 22 * np.cos(ang), 22 * np.sin(ang)
        tr = offset_copy(ax.transData, fig=fig, x=dx, y=dy, units='points')
        ax.scatter(*pos[r], s=130 if big else 60, marker=FORM_MARKER.get(form[r], 'o'), c=COL[lsrc[r]],
                   edgecolors='white', linewidths=1.0, zorder=5, transform=tr)
        ax.annotate('', pos[r], xytext=(dx, dy), textcoords='offset points',
                    arrowprops=dict(arrowstyle='-', color=COL[lsrc[r]], lw=0.8), zorder=4)
    if a.fold == 'none':   # unfolded, each crystal is on the map twice: the experimental forms' C2 images, hollow
        Pi, Hi = fd_knn.images(LP, LH, fd_knn.C2_ACRIDINE)
        ex = np.flatnonzero(lsrc < 0)
        ii, dd = fd_knn.brute(Pi[ex], Hi[ex], z['params'][fit], z['hand'][fit], SG, RG, k=LM_K, device=a.device)
        pim = np.median(y[ii], axis=1)
        for k, r in enumerate(ex):
            ax.scatter(*pim[k], s=320 if form[r] == 'ACRDIN04' else 150, marker=FORM_MARKER.get(form[r], 'o'),
                       facecolors='white', edgecolors=INK, linewidths=1.6, zorder=6)
            ax.annotate(f'{form[r]} C2 image', pim[k], xytext=(30, -30), textcoords='offset points', fontsize=9,
                        color=INK, arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.8))
            print(f'{form[r]} C2 image: nearest map point {dd[k, 0]:.3f} A')
    for f, mk in FORM_MARKER.items():
        ex = [r for r in range(len(LP)) if form[r] == f and lsrc[r] < 0]
        if ex:
            ax.annotate(f, pos[ex[0]], xytext=(30, 30), textcoords='offset points', fontsize=10, color=INK,
                        fontweight='bold', arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.8))
    for i in range(nm):
        ax.scatter([], [], s=20, c=COL[i], label=f'{labels[i]} draws / minimum')
    ax.scatter([], [], s=80, c=INK, marker='*', label='ACRDIN04 (star)')
    ax.scatter([], [], s=50, c=INK, marker='D', label='ACRDIN12 (diamond)')
    ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0))
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(f'Known forms on the sampler map ({a.which}; fold {a.fold}; n_neighbors {a.n_neighbors}, '
                 f'min_dist {a.min_dist})', loc='left', color=INK)
    fig.text(0.01, 0.01, f'Black: the experimental structures (old-MACE optimised); coloured: the same form relaxed '
             f'under each model (on a ring, ticked to its\nplace). Each placed at the median map position of its '
             f'{LM_K} nearest map points in the '
             f'glued FD distance{FOLD_TEXT[a.fold]}.', color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = fig_dir / f'landmarks_{a.n_neighbors}_{a.min_dist}.png'
    fig.savefig(out, dpi=130)
    print(out)


def cmd_figs(a):
    import json
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import umap
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                         'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False,
                         'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb', 'legend.frameon': False})
    z = np.load(Path(OUT) / f'pool_{a.which}.npz')
    st = json.loads((Path(OUT) / f'stats_{a.which}.json').read_text())
    models = list(z['models'])
    labels = [LABELS[m] for m in models]
    nm = len(models)
    fig_dir = Path(OUT) / (f'figs_{a.which}' + ('' if a.fold == 'none' else f'_{a.fold}'))
    fig_dir.mkdir(exist_ok=True)
    src, kind, L, e, split, ok = z['src'], z['kind'], z['L'], z['energy'], z['split'], z['ok_ref']
    thr = np.array(st['abandon_threshold'])
    g = np.random.default_rng(0)

    # 1. overlap and KL heatmaps
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, key, title, cmap, fmt in ((axes[0], 'overlap', 'overlap  E_row[min(1, q_col / q_row)]', 'Blues', '{:.2f}'),
                                      (axes[1], 'kl', 'KL(row || column), nats', 'Oranges', '{:.1f}')):
        M = np.array(st[key])
        im = ax.imshow(M, cmap=cmap)
        for i in range(nm):
            for j in range(nm):
                ax.text(j, i, fmt.format(M[i, j]), ha='center', va='center', fontsize=8,
                        color='white' if M[i, j] > 0.6 * M.max() else INK)
        ax.set_xticks(range(nm), labels, rotation=30, ha='right'), ax.set_yticks(range(nm), labels)
        ax.set_title(title, loc='left', color=INK)
        fig.colorbar(im, ax=ax, fraction=0.04)
    fig.suptitle(f'Sampler agreement from exact densities ({a.which}, {min(st["n_draws"]):,} draws per model)',
                 x=0.01, ha='left', color=INK)
    fig.tight_layout()
    fig.savefig(fig_dir / 'agreement.png', dpi=130)

    # 2. a shared map: UMAP on the glued-FD-distance k-NN graph (fd_knn.knn_graph) of the pooled training anchors and
    # every model's draws together (a precomputed graph cannot project new points, so all are fitted at once)
    A, D, fit, idx, dist, emb = map_set(z, a, g, a.n_neighbors)
    y = umap_layout(idx, dist, emb[fit], a.n_neighbors, a.min_dist)
    yA = y[:len(A)]
    yD, lo = [], len(A)
    for d in D:
        yD.append(y[lo:lo + len(d)])
        lo += len(d)
    if len(A):
        mins = {i: e[(src == i) & (kind == KIND_ANCHOR) & (split == 0)].min() for i in range(nm)}
        e_rel = (e[A] - np.array([mins[i] for i in src[A]])) / KT
    else:
        e_rel = np.zeros(0)
    yE = yA if len(A) else y
    ext = (*np.percentile(yE[:, 0], [0.5, 99.5]), *np.percentile(yE[:, 1], [0.5, 99.5]))
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharex=True, sharey=True)
    ax = axes[0, 0]
    sc = ax.scatter(yA[:, 0], yA[:, 1], c=e_rel, s=1, cmap='viridis_r', vmin=0, vmax=10, rasterized=True)
    fig.colorbar(sc, ax=ax, fraction=0.04).set_label('kT above own prior minimum')
    ax.set_title(f'pooled prior states ({len(A):,}; all five priors)', loc='left', fontsize=9, color=INK)
    for i in range(nm):
        ax = axes.flat[i + 1]
        ax.scatter(yA[:, 0], yA[:, 1], s=0.5, c=GRID, rasterized=True)
        ax.hexbin(yD[i][:, 0], yD[i][:, 1], gridsize=70, bins='log', cmap='Blues', mincnt=1, extent=ext)
        ax.set_title(f'{labels[i]} draws ({len(D[i]):,})', loc='left', fontsize=9, color=COL[i])
    # shared / abandoned: per pooled prior state, how many samplers abandon it
    n_ab = (L[A] < thr[None, :]).sum(1) if len(A) else np.zeros(0)
    ax = axes.flat[6]
    order = np.argsort(n_ab)
    sc = ax.scatter(yA[order, 0], yA[order, 1], c=n_ab[order], s=1.5, cmap='magma_r', vmin=0, vmax=nm,
                    rasterized=True)
    fig.colorbar(sc, ax=ax, fraction=0.04).set_label('samplers abandoning the state')
    ax.set_title('prior states: abandoned by how many samplers', loc='left', fontsize=9, color=INK)
    ax = axes.flat[7]
    spread = L[A].max(1) - L[A].min(1) if len(A) else np.zeros(0)
    sc = ax.scatter(yA[:, 0], yA[:, 1], c=np.clip(spread, 0, 30), s=1, cmap='Oranges', rasterized=True)
    fig.colorbar(sc, ax=ax, fraction=0.04).set_label('max_j L_j - min_j L_j (nats)')
    ax.set_title('prior states: disagreement in density', loc='left', fontsize=9, color=INK)
    for ax in axes.flat:
        ax.set_xlim(ext[:2]), ax.set_ylim(ext[2:]), ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle(f'One map for all five samplers: UMAP of the glued FD distance{FOLD_TEXT[a.fold]} (k-NN graph, n_neighbors {a.n_neighbors}, min_dist {a.min_dist}) over training '
                 f'anchors of all priors and every model\'s draws ({a.which})', x=0.01, ha='left', color=INK)
    fig.text(0.01, 0.005, f'Abandoned: L_j below the {ABANDON_PCT:g}th percentile of sampler j\'s density on its own '
             f'draws. UMAP distances are not quantitative; neighbourhoods are.', color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(fig_dir / 'umap.png', dpi=130)
    np.savez(fig_dir / f'layout_{a.n_neighbors}_{a.min_dist}.npz', fit=fit, y=y, n_anchors=len(A),
             n_draws=np.array([len(d) for d in D]))

    # 2b. every model's draws on the one map, one colour each, in a random drawing order (no model painted last)
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.scatter(yA[:, 0], yA[:, 1], s=0.5, c=GRID, rasterized=True, label='prior states (all five)')
    y = np.concatenate(yD)
    who = np.concatenate([np.full(len(d), i) for i, d in enumerate(yD)])
    order = g.permutation(len(y))
    ax.scatter(y[order, 0], y[order, 1], s=2, c=np.array(COL)[who[order]], alpha=0.6, linewidths=0,
               rasterized=True)
    for i in range(nm):
        ax.scatter([], [], s=20, c=COL[i], label=f'{labels[i]} draws ({len(yD[i]):,})')
    ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), markerscale=1.5)
    ax.set_xlim(ext[:2]), ax.set_ylim(ext[2:]), ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(f'Draws of the five samplers on one UMAP map ({a.which}; fold {a.fold}; n_neighbors {a.n_neighbors}, min_dist {a.min_dist})', loc='left', color=INK)
    fig.text(0.01, 0.01, 'Map: UMAP on the glued FD distance (A) k-NN graph of the prior states (grey) and the draws '
             'together.', color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(fig_dir / 'umap_models.png', dpi=130)

    # 2c. which model owns each region: per map cell, the share of each model's draws (each model drawn equally often);
    # the cell takes the leading model's colour, saturated by its lead over an even 1 / n_models share (grey = shared)
    from matplotlib.colors import to_rgb
    bins = a.own_bins
    xe = np.linspace(ext[0], ext[1], bins + 1)
    ye = np.linspace(ext[2], ext[3], bins + 1)
    C = np.stack([np.histogram2d(yD[i][:, 0], yD[i][:, 1], bins=[xe, ye])[0] for i in range(nm)])
    H = C / np.array([len(d) for d in yD])[:, None, None]
    tot = H.sum(0)
    share = H / np.where(tot > 0, tot, 1)
    lead = share.argmax(0)
    sat = np.clip((share.max(0) - 1 / nm) / (1 - 1 / nm), 0, 1)
    grey = np.array(to_rgb('#b9b8b2'))
    rgb = np.array([to_rgb(c) for c in COL])[lead]
    img = (1 - sat[..., None]) * grey + sat[..., None] * rgb
    alpha = np.clip(tot / np.percentile(tot[tot > 0], 90), 0.25, 1) * (C.sum(0) >= a.own_min)
    rgba = np.concatenate([img, alpha[..., None]], -1).transpose(1, 0, 2)
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.scatter(yA[:, 0], yA[:, 1], s=0.3, c=GRID, rasterized=True)
    ax.imshow(rgba, origin='lower', extent=ext, aspect='auto', interpolation='nearest')
    for i in range(nm):
        ax.scatter([], [], s=40, marker='s', c=COL[i], label=f'{labels[i]} leads')
    ax.scatter([], [], s=40, marker='s', c='#b9b8b2', label='shared evenly')
    ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0))
    ax.set_xlim(ext[:2]), ax.set_ylim(ext[2:]), ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(f'Which sampler owns each region of the map ({a.which}; fold {a.fold})', loc='left', color=INK)
    fig.text(0.01, 0.01, f'{bins} x {bins} cells; colour: the model with the largest share of the draws in the cell,\n'
             f'saturation: its lead over an even {1 / nm:.0%} share; opacity: draw density in the cell; cells with '
             f'fewer than {a.own_min} draws hidden.', color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(fig_dir / 'umap_owner.png', dpi=130)

    # 3. per-row W1 against the noise floor
    wrap = wrap_mask()
    w = np.array(st['w1_rows'])
    pairs = [(i, j) for i in range(nm) for j in range(i + 1, nm)]
    fig, ax = plt.subplots(figsize=(12, 4))
    x = np.arange(len(ROWS))
    for k, (i, j) in enumerate(pairs):
        ax.plot(x, w[i, j], 'o-', ms=3, lw=1, color=COL[i], alpha=0.8, mfc=COL[j], mec=COL[j])
    ax.set_xticks(x, [r + (' (circ)' if wrap[k] else '') for k, r in enumerate(ROWS)], rotation=20, ha='right')
    ax.set_ylabel('W1 between two samplers (chart units)')
    ax.set_title('1-D Wasserstein-1 per chart row, every pair of samplers (line colour: first model, marker: second)',
                 loc='left', color=INK)
    fig.tight_layout()
    fig.savefig(fig_dir / 'w1_rows.png', dpi=130)
    print(fig_dir)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('draw')
    d.add_argument('--n', type=int, default=50000)
    d.add_argument('--anchors', type=int, default=50000)
    d.add_argument('--device', default='cuda')
    d.add_argument('--which', default='phase1_exit')
    st = sub.add_parser('stats')
    st.add_argument('--which', default='phase1_exit')
    st.add_argument('--knn_cap', type=int, default=20000)
    f = sub.add_parser('figs')
    f.add_argument('--which', default='phase1_exit')
    f.add_argument('--umap_fit', type=int, default=25000)
    f.add_argument('--umap_draws', type=int, default=10000)
    f.add_argument('--device', default='cuda')
    f.add_argument('--own_bins', type=int, default=60)
    f.add_argument('--own_min', type=int, default=5)
    f.add_argument('--n_neighbors', type=int, default=50)
    f.add_argument('--min_dist', type=float, default=0.5)
    f.add_argument('--fold', default='full', choices=['none', 'c2', 'full'],
                   help="the map's distance folded by acridine's symmetry: c2 its C2 alone (incomplete: the same "
                        "crystal can sit at its mirror twin), full C2 and the mirror (fd_knn.FOLD_ACRIDINE)")
    lm = sub.add_parser('landmarks')
    lm.add_argument('--which', default='phase1_exit')
    lm.add_argument('--fold', default='full', choices=['none', 'c2', 'full'])
    lm.add_argument('--n_neighbors', type=int, default=50)
    lm.add_argument('--min_dist', type=float, default=0.5)
    lm.add_argument('--device', default='cuda')
    ug = sub.add_parser('umapgrid')
    ug.add_argument('--which', default='phase1_exit')
    ug.add_argument('--umap_fit', type=int, default=25000)
    ug.add_argument('--umap_draws', type=int, default=10000)
    ug.add_argument('--device', default='cuda')
    ug.add_argument('--grid_n_neighbors', type=int, nargs='+', default=[15, 50, 150])
    ug.add_argument('--grid_min_dist', type=float, nargs='+', default=[0.1, 0.5, 0.9])
    ug.add_argument('--fold', default='full', choices=['none', 'c2', 'full'])
    fo = sub.add_parser('fold')
    fo.add_argument('--which', default='phase1_exit')
    fo.add_argument('--device', default='cuda')
    fo.add_argument('--n_sub', type=int, default=0)
    a = ap.parse_args()
    {'fold': cmd_fold, 'draw': cmd_draw, 'stats': cmd_stats, 'figs': cmd_figs, 'umapgrid': cmd_umapgrid, 'landmarks': cmd_landmarks}[a.cmd](a)
