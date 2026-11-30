"""The overfit (expressivity) test: train.py on a config whose one stage fits the policy flow to the stored rows' log R
by condition-grouped backward VarGrad (configs/overfit_nov29/make.py), on NCOND conditions only, with a fit readout.

    python -u analysis/overfit_fit/run_fit.py <arm>.yaml            (from energy_sampling/)

Settings: NCOND, ROWS_PER_COND, FIT_EVERY, read from <arm>.overfit.json beside the yaml when it exists (keys ncond,
rows_per_cond, fit_every), each overridden by the environment variable of the same name when that is set.

Beside the yaml it writes metrics.jsonl (every logged scalar per step), fit.jsonl (every FIT_EVERY steps: the
within-condition fit of log q to log R on up to K x CAP training rows, the held-out children and the test rows) and,
after the run, diag.json + rows.pt: on every training row, the loss 1/2 x mean of the within-condition-centred
residual (log q - log R)^2 in nats^2 (and the flat q's, 1/2 x within-condition var of log R), the share of it in the
worst rows, and the loss by decile of distance to the parent anchor and of log R relative to the parent.

NCOND (> 0): every load-time row mask is cut to NCOND conditions picked at random (seed 0) among those with >= 40
training rows (noised_prior.select_rows wrapped; masks cut by noised_prior.cut_masks). ROWS_PER_COND (> 0, with NCOND):
the training buffer then keeps at most ROWS_PER_COND children per kept condition, picked at random (seed 1); every
anchor stays (a child's parent must be in the store)."""
import json
import math
import os
import sys
import time
import traceback

cfg = sys.argv[1]
D = os.path.dirname(os.path.abspath(cfg))
_side = os.path.splitext(os.path.abspath(cfg))[0] + '.overfit.json'
_SIDE = json.load(open(_side, encoding='utf-8')) if os.path.exists(_side) else {}


def _setting(name, default):
    return int(os.environ.get(name.upper(), _SIDE.get(name, default)))


FIT_EVERY = _setting('fit_every', 1000)
NCOND = _setting('ncond', 0)
ROWS_PER_COND = _setting('rows_per_cond', 0)
print(f'overfit settings: ncond {NCOND}, rows_per_cond {ROWS_PER_COND}, fit_every {FIT_EVERY} '
      f'({_side if _SIDE else "no sidecar"})', flush=True)
K, CAP = 200, 64
sys.argv = ['train.py', '--config', cfg]
import numpy as np  # noqa: E402
import torch  # noqa: E402

import train as T  # noqa: E402


def centred(v, c):
    out = v.double().clone()
    for u in torch.unique(c):
        m = c == u
        out[m] = out[m] - out[m].mean()
    return out


def summarise(lq, lr, c, fin):
    keep = torch.zeros_like(c, dtype=torch.bool)
    for u in torch.unique(c):
        m = c == u
        if int(m.sum()) >= 2:
            keep |= m
    lq, lr, c = lq[keep], lr[keep], c[keep]
    q, r = centred(lq, c), centred(lr, c)
    dof = max(int(keep.sum()) - int(torch.unique(c).numel()), 1)
    vq, vr, cov = float((q * q).sum()) / dof, float((r * r).sum()) / dof, float((q * r).sum()) / dof
    vd = float(((q - r) ** 2).sum()) / dof
    return {'rows': int(lq.numel()), 'conditions': int(torch.unique(c).numel()), 'loss': 0.5 * vd,
            'loss_flat': 0.5 * vr, 'sd_resid_within': vd ** 0.5, 'sd_logR_within': vr ** 0.5,
            'sd_logq_within': vq ** 0.5, 'corr_within': cov / (vq * vr) ** 0.5 if vq > 0 else 0.0,
            'slope_within': cov / vr, 'nonfinite_frac': float(1 - fin.float().mean())}


def _store_rows(st, cap=None, seed=11):
    import crystal_store as CS
    act = st.active[CS.CHILD]
    conds = np.asarray(act.items[:act.n], dtype=np.int64)
    rng = np.random.default_rng(seed)
    rows = []
    for cnd in rng.permutation(conds):
        r = st.index.rows_of(np.array([cnd * CS.N_KINDS + CS.CHILD]))
        if r.size >= 4:
            rows.append(rng.permutation(r)[:cap] if cap else r)
        if cap and len(rows) >= K:
            break
    return torch.from_numpy(np.sort(np.concatenate(rows)).astype(np.int64))


def _log_q(self, idx):
    st, ef, pol = self.row_store, self.energy_function, self.gfn_model
    out = []
    for i in range(0, idx.numel(), 256):
        j = idx[i:i + 256]
        mol = st.mol_batch(st.cid[j]).to(self.device)
        mol, _, cond, _ = ef.condition_samples(mol, sg_inds=mol.sg_ind.reshape(-1).long(),
                                                z_primes=mol.z_prime.reshape(-1).long())
        out.append(pol.log_density(st.x[j].to(self.device), cond, mol).double().flatten().cpu())
    return torch.cat(out)


@torch.no_grad()
def store_set(self):
    st = self.row_store
    idx = _store_rows(st, CAP)
    lq, lr, c = _log_q(self, idx), st.log_r[idx].double(), st.cid[idx].long()
    fin = torch.isfinite(lq) & torch.isfinite(lr)
    return summarise(lq[fin], lr[fin], c[fin], fin)


@torch.no_grad()
def panel_set(self, b, disc):
    fd = getattr(self.energy_function, 'crystal_coordinates', 'latent') == 'fd'
    key = torch.stack([torch.as_tensor(b.mol_id).reshape(-1).long().cpu(), b.sg_ind.reshape(-1).long().cpu(),
                       b.z_prime.reshape(-1).long().cpu()], 1)
    _, inv, counts = torch.unique(key, dim=0, return_inverse=True, return_counts=True)
    elig = (counts >= 4).nonzero().flatten()
    g = torch.Generator().manual_seed(11)
    pick = elig[torch.randperm(elig.numel(), generator=g)[:K]]
    rows = [(inv == gi).nonzero().flatten() for gi in pick.tolist()]
    rows = [r[torch.randperm(r.numel(), generator=g)[:CAP]] for r in rows]
    if not rows:
        return {'rows': 0}
    idx = torch.cat(rows).sort().values
    Dl, LR, C = [], [], []
    for i in range(0, idx.numel(), 256):
        sub = b.subsample_new_batch(idx[i:i + 256].to(b.ptr.device))
        ok = None
        if fd and not hasattr(sub, 'fd_state'):
            ok = self._attach_fd_reference(sub).reshape(-1).cpu()
        _, cid, _, log_pfs, log_pbs, _, _, log_r = self._bwd_eval_draw(sub, disc)
        d = (log_pfs.sum(-1) - log_pbs.sum(-1) - log_r.reshape(-1)).float().flatten().cpu()
        lr = log_r.reshape(-1).float().cpu()
        c = torch.as_tensor(cid).reshape(-1).cpu().long()
        if ok is not None:
            d, lr, c = d[ok], lr[ok], c[ok]
        Dl.append(d); LR.append(lr); C.append(c)
    d, lr, c = torch.cat(Dl), torch.cat(LR), torch.cat(C)
    fin = torch.isfinite(d) & torch.isfinite(lr)
    return summarise((d + lr)[fin], lr[fin], c[fin], fin)


@torch.no_grad()
def diag(self):
    """Every training row: where the residual sits (see the module docstring)."""
    st, pol = self.row_store, self.gfn_model
    pol.eval()
    idx = _store_rows(st)
    a = _log_q(self, idx)
    lr, c, par = st.log_r[idx].double(), st.cid[idx].long(), st.parent[idx].long()
    dist = (st.x[idx].double() - st.x[par].double()).norm(dim=-1)
    dlr_par = lr - st.log_r[par].double()
    res, flat = centred(a, c) - centred(lr, c), centred(lr, c)
    L = lambda r: float(0.5 * (r ** 2).mean())  # noqa: E731
    rep = {'rows': int(idx.numel()), 'conditions': int(torch.unique(c).numel()), 'loss': L(res), 'loss_flat': L(flat),
           'abs_res_quantiles_50_90_99_max': torch.quantile(res.abs(), torch.tensor([.5, .9, .99, 1.],
                                                                                    dtype=torch.double)).tolist()}
    s2 = (res ** 2).sort(descending=True).values
    rep['share_of_loss_top1pct_top10pct'] = [float(s2[:max(1, len(s2) // 100)].sum() / s2.sum()),
                                             float(s2[:max(1, len(s2) // 10)].sum() / s2.sum())]
    for name, v in (('dist_to_parent', dist), ('logR_minus_parent', dlr_par)):
        q = torch.quantile(v, torch.linspace(0, 1, 11, dtype=torch.double))
        rep['by_' + name + '_lo_hi_rows_loss_flat'] = [
            (float(q[k]), float(q[k + 1]), int(m.sum()), L(res[m]), L(flat[m]))
            for k in range(10) for m in [(v >= q[k]) & (v <= q[k + 1])]]
    # within vs between parent families: res = (family part) + (row part); slope of centred log q on centred log R
    _, fi = torch.unique(par, return_inverse=True)
    nf_ = int(fi.max()) + 1
    fmean = lambda v: (torch.zeros(nf_, dtype=v.dtype).index_add_(0, fi, v)  # noqa: E731
                       / torch.bincount(fi, minlength=nf_).to(v.dtype))[fi]
    qc, rc = centred(a, c), flat
    qw, rw = qc - fmean(qc), rc - fmean(rc)
    rep['loss_within_family'] = L(res - fmean(res))
    rep['loss_between_family'] = L(fmean(res))
    rep['slope_within_family'] = float((qw * rw).sum() / (rw * rw).sum())
    qb, rb = fmean(qc), fmean(rc)
    rep['slope_between_family'] = float((qb * rb).sum() / (rb * rb).sum())
    # value-projection row norms by feature kind: raw (0), sin/cos(pi x) (1, 2), Fourier sin/cos(2^j pi x) (> 2)
    norms = {}
    for b_i, blk in enumerate(getattr(pol, 'forward_policy', [])):
        made = getattr(blk, 'made', None)
        if made is None or not hasattr(made, 'feat_w') or not hasattr(blk, 'feat_kind'):
            continue
        w, kind = made.feat_w.detach().float().norm(dim=1).cpu(), blk.feat_kind.cpu()
        norms[f'block{b_i}'] = {'raw_and_pi': float(w[kind <= 2].mean()),
                                'fourier': float(w[kind > 2].mean()) if bool((kind > 2).any()) else None}
    rep['feat_w_row_norms'] = norms
    json.dump(rep, open(os.path.join(D, 'diag.json'), 'w'), indent=1)
    torch.save({'x': st.x[idx].cpu(), 'cid': c, 'log_r': lr, 'x_parent': st.x[par].cpu(), 'parent': par,
                'log_r_parent': st.log_r[par].double().cpu(), 'log_q': a}, os.path.join(D, 'rows.pt'))
    print('DIAG', json.dumps({k: rep[k] for k in ('rows', 'conditions', 'loss', 'loss_flat', 'loss_within_family',
                                                   'slope_within_family', 'slope_between_family',
                                                   'feat_w_row_norms')}), flush=True)


if NCOND:
    _NP = T.noised_prior
    _sel = _NP.select_rows

    def _select_rows(seed_energy, packing, kinds, splits, groups, T_, s, window_e=None):
        masks, floor = _sel(seed_energy, packing, kinds, splits, groups, T_, s, window_e=window_e)
        g = torch.as_tensor(groups).long().cpu()
        # the store route trains on masks['buffer'] and reads masks['heldout_children'] as its held-out panel
        cnt = torch.bincount(g[masks['buffer'].cpu()], minlength=int(g.max()) + 1)
        elig = torch.nonzero(cnt >= 40).flatten().numpy()
        pick = torch.as_tensor(np.random.default_rng(0).permutation(elig)[:NCOND])
        if not len(pick):
            raise ValueError('overfit test: no condition has >= 40 training rows')
        masks = _NP.cut_masks(masks, torch.isin(g, pick))
        if ROWS_PER_COND:
            kd = torch.as_tensor(kinds).long().cpu()
            child = masks['buffer'].cpu() & (kd == _NP.KIND_CHILD)
            keep = masks['buffer'].cpu() & ~child
            rng = np.random.default_rng(1)
            for cnd in pick.tolist():
                rows = torch.nonzero(child & (g == cnd)).flatten().numpy()
                keep[torch.as_tensor(rng.permutation(rows)[:ROWS_PER_COND], dtype=torch.long)] = True
            masks['buffer'] = keep.to(masks['buffer'].device)
        print(f'OVERFIT TEST: {len(pick)} of {len(elig)} eligible conditions kept; training rows '
              f'{int(masks["buffer"].sum())} (children per condition capped at {ROWS_PER_COND or "none"}), '
              f'held-out children {int(masks["heldout_children"].sum())}', flush=True)
        return masks, floor
    _NP.select_rows = _select_rows

out = open(os.path.join(D, 'metrics.jsonl'), 'a', encoding='utf-8')
fit_out = open(os.path.join(D, 'fit.jsonl'), 'a', encoding='utf-8')
_pub = T.Modeller._log_metrics


def publish(self, metrics):
    try:
        row = {k: float(v) for k, v in metrics.items()
               if (isinstance(v, torch.Tensor) and v.numel() == 1) or (isinstance(v, (int, float))
                                                                      and not isinstance(v, bool))}
        row = {k: v for k, v in row.items() if math.isfinite(v)}
        row['_step'] = int(self.step_ind)
        out.write(json.dumps(row) + '\n'); out.flush()
    except Exception as e:  # noqa: BLE001
        print('capture failed', e, flush=True)
    return _pub(self, metrics)


T.Modeller._log_metrics = publish
_step = T.Modeller.step_loss
_last = {'fit': -1}


@torch.no_grad()
def fit_now(self):
    res = {}
    was = self.gfn_model.training
    self.gfn_model.eval()
    try:
        res['train_store'] = store_set(self)
    except Exception as e:  # noqa: BLE001
        res['error_train_store'] = repr(e)[:300]
        print('FIT ERROR train_store', traceback.format_exc()[-1500:], flush=True)
    disc = T.get_discretizer(T.trajectory_T(self.args))
    for name, b in (('heldout', getattr(self, 'prior_heldout_batch', None)),
                    ('test', getattr(getattr(self, 'test_mol_dataset', None), 'batch', None))):
        try:
            if b is not None and int(b.num_graphs):
                res[name] = panel_set(self, b, disc)
        except Exception as e:  # noqa: BLE001
            res[f'error_{name}'] = repr(e)[:300]
            print(f'FIT ERROR {name}', traceback.format_exc()[-1500:], flush=True)
    self.gfn_model.train(was)
    res['_step'], res['_time'] = int(self.step_ind), time.time()
    fit_out.write(json.dumps(res) + '\n'); fit_out.flush()
    print('FIT', res['_step'], json.dumps({k: round(v['loss'], 4) for k, v in res.items()
                                           if isinstance(v, dict) and 'loss' in v}), flush=True)


def step_loss(self, *a, **k):
    si = int(getattr(self, 'step_ind', 0))
    if si // FIT_EVERY != _last['fit']:
        _last['fit'] = si // FIT_EVERY
        fit_now(self)
    return _step(self, *a, **k)


T.Modeller.step_loss = step_loss
m = T.Modeller(args=T.get_train_args())
m.train()
fit_now(m)
diag(m)
print('RUN FINISHED', flush=True)
