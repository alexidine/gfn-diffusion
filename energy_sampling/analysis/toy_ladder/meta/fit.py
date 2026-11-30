"""Meta-model of TB convergence on the toy ladder: predict an arm's outcome from its characteristics, judged by
leave-one-out error against a flat model, and by predictions frozen before held-out arms run.

    python analysis/toy_ladder/meta/fit.py loo [--target kl_h_held] [--out <dir>]
    python analysis/toy_ladder/meta/fit.py floor                                            (MLE floor mechanism)
    python analysis/toy_ladder/meta/fit.py predict <sweep> --batch B [--target kl_h_held]   (BEFORE running the batch)
    python analysis/toy_ladder/meta/fit.py check <sweep> --batch B                         (after it ran)
    (from energy_sampling/)

Data: table.py rows from BATTERIES (the ladder's rungs) plus every meta_* sweep, restricted to one switch mode
(SWITCH; the MLE -> TB switch changes what TB starts from, so modes are never pooled silently) and to arms that reached
the common horizon. Targets are log10 of the KL outcomes (decades), or the outcome as is for gains / drawups.

Models, the standard empirical-performance-model set from hyperparameter optimisation (Hutter et al. 2014):
  flat    the training mean (the baseline every other model must beat)
  ridge   linear in the log features: a power-law / scaling-law fit, log KL = a + sum_i b_i log x_i
  gp      Gaussian process, ARD RBF kernel + white noise (length scale per feature = its relevance)
  rf      random forest (500 trees, leaf >= 2)
each on two feature sets: RAW (the dials as set) and DERIVED (dimensionless characteristics, table.py `derived`).
Importance: drop-one-feature LOO error of the best model (how much worse prediction gets without that feature)."""
import json
import math
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import table  # noqa: E402

BATTERIES = ['rung0', 'rung1', 'rung2', 'rung2b', 'rung2t', 'rung2c']
SWITCH = 'fresh'
LOG10 = lambda v: math.log10(max(float(v), 1e-6))
# feature: (row -> value); log10 / log2 of positive knobs so ridge is a power law
RAW = {
    'log10 sigma': lambda r: math.log10(r['sigma']),
    'N (rows)': lambda r: r['N'],
    'log2 M (modes)': lambda r: math.log2(r['M']),
    'log10 anchor noise': lambda r: math.log10(max(r['noise'], 1e-4)),
    'log10 TB LR': lambda r: math.log10(r['tb_lr']),
    'log2 width': lambda r: math.log2(r['hidden']),
    'log2 draws/cond/step': lambda r: math.log2(r['fwd_per_cond']),
}
DERIVED = {
    'log10 noise/sigma': lambda r: math.log10(max(r['noise_over_sigma'], 1e-3)),
    'log10 KL noise floor': lambda r: math.log10(max(r['kl_noise_floor'], 1e-6)),
    'log10 logw sd/beta': lambda r: math.log10(max(r['logw_sd_over_beta'], 1e-6)),
    'info (nats)': lambda r: r['info_nats'],
    'log10 TB LR x logw sd': lambda r: math.log10(r['lr_x_logw_sd']),
    'log2 width': lambda r: math.log2(r['hidden']),
    'log2 draws/cond/step': lambda r: math.log2(r['fwd_per_cond']),
}
FEATURES = {'raw': RAW, 'derived': DERIVED}
TARGETS = {  # name: (row -> y, axis label)
    'kl_h_held': (lambda r: LOG10(r['kl_h_held']), 'log10 KL(p||q) held-out at 1500 TB steps (decades)'),
    'kl_mle_held': (lambda r: LOG10(r['kl_mle_held']), 'log10 KL(p||q) held-out at the MLE -> TB switch (decades)'),
    'gain_h': (lambda r: r['gain_h'], 'TB gain by 1500 TB steps, log10(KL_MLE / KL_TB) (decades)'),
    'drawup_h': (lambda r: r['drawup_h'], 'largest climb of held KL above its best, TB (decades)'),
}


def load(switch=SWITCH):
    root = table.ROOT
    bats = [b for b in BATTERIES if os.path.isdir(os.path.join(root, b))]
    bats += sorted(b for b in os.listdir(root) if b.startswith('meta_') and os.path.isdir(os.path.join(root, b)))
    rows = [r for r in table.build(bats) if r['switch'] == switch and r['kl_h_held'] is not None]
    return rows


def matrix(rows, feats, target):
    X = np.array([[f(r) for f in feats.values()] for r in rows], float)
    y = np.array([TARGETS[target][0](r) for r in rows], float)
    return X, y


def make(model):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if model == 'ridge':
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25)))
    if model == 'rf':
        return RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=0)
    raise ValueError(model)


class Flat:
    def fit(self, X, y):
        self.m = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.m)


class GP:
    """Standardised inputs, ARD RBF + white noise, normalised y, 3 optimiser restarts."""
    def fit(self, X, y):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        k = ConstantKernel(1.0, (1e-2, 1e2)) * RBF(np.ones(X.shape[1]) * 2.0, (1e-1, 1e3)) \
            + WhiteKernel(0.05, (1e-4, 1.0))
        self.m = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=3, random_state=0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            self.m.fit((X - self.mu) / self.sd, y)
        return self

    def predict(self, X, return_std=False):
        return self.m.predict((X - self.mu) / self.sd, return_std=return_std)

    def lengthscales(self):
        return self.m.kernel_.k1.k2.length_scale


def model(name):
    if name == 'flat':
        return Flat()
    if name == 'gp':
        return GP()
    return make(name)


MODELS = ['flat', 'ridge', 'gp', 'rf']


def loo(X, y, name, groups=None):
    """Leave-one-out predictions; with groups, an arm's seed twins leave with it (no leak through replicates)."""
    groups = np.arange(len(y)) if groups is None else np.asarray(groups)
    pred = np.empty_like(y)
    for i in range(len(y)):
        m = groups != groups[i]
        pred[i] = model(name).fit(X[m], y[m]).predict(X[i:i + 1])[0]
    return pred


def group_ids(rows):
    keys = [json.dumps({k: r.get(k) for k in SAME_BUT_SEED}, sort_keys=True) for r in rows]
    uniq = {k: i for i, k in enumerate(dict.fromkeys(keys))}
    return [uniq[k] for k in keys]


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


SAME_BUT_SEED = ('battery', 'N', 'kinds', 'M', 'sigma', 'noise', 'tb_lr', 'hidden', 'blocks', 'fwd_per_cond', 'beta',
                 'loss', 'tb_steps', 'switch', 'target_seed')


def seed_sd(rows, target):
    """Seed noise: the sd of the target within groups of arms that differ only by seed (pooled), or None."""
    groups = {}
    for r in rows:
        key = json.dumps({k: r.get(k) for k in SAME_BUT_SEED}, sort_keys=True)
        groups.setdefault(key, []).append(TARGETS[target][0](r))
    ss, dof = 0.0, 0
    for v in groups.values():
        if len(v) > 1:
            ss += float(np.sum((np.array(v) - np.mean(v)) ** 2))
            dof += len(v) - 1
    return (math.sqrt(ss / dof), dof) if dof else (None, 0)


def run_loo(target, out):
    rows = load()
    print(f'arms: {len(rows)} ({len(set(group_ids(rows)))} distinct configurations)')
    res, preds = {}, {}
    for fs, feats in FEATURES.items():
        X, y = matrix(rows, feats, target)
        for name in MODELS:
            if name == 'flat' and fs != 'raw':
                continue
            p = loo(X, y, name, group_ids(rows))
            res[(fs, name)] = rmse(p, y)
            preds[(fs, name)] = p
    sd, dof = seed_sd(rows, target)
    best = min((k for k in res if k[1] != 'flat'), key=res.get)
    # drop-one importance for the best (feature set, model)
    feats = FEATURES[best[0]]
    X, y = matrix(rows, feats, target)
    drop = {}
    for j, fname in enumerate(feats):
        keep = [i for i in range(X.shape[1]) if i != j]
        drop[fname] = rmse(loo(X[:, keep], y, best[1], group_ids(rows)), y) - res[best]
    gp = GP().fit(X, y) if best[1] == 'gp' else None
    print(f'LOO error of log10 outcome ({TARGETS[target][1]}); n = {len(y)} arms, switch {SWITCH}, one seed each '
          f'except replicates; seed-noise sd = {sd if sd is None else round(sd, 3)} ({dof} dof). Lower is better; '
          f'flat = predict the mean.')
    print(f'{"features":>9} {"model":>6} {"LOO RMSE (decades)":>19} {"vs flat":>8}')
    for (fs, name), e in sorted(res.items(), key=lambda kv: kv[1]):
        print(f'{fs:>9} {name:>6} {e:19.3f} {e / res[("raw", "flat")]:8.2f}')
    print(f'\nDrop-one importance, best = {best[1]} on {best[0]} features: LOO RMSE increase (decades) when the feature '
          f'is removed (> 0: it carries information the others do not).')
    for fname, d in sorted(drop.items(), key=lambda kv: -kv[1]):
        ls = '' if gp is None else f'   GP length scale (std units) {gp.lengthscales()[list(feats).index(fname)]:.2f}'
        print(f'{fname:>24} {d:+.3f}{ls}')
    os.makedirs(out, exist_ok=True)
    plot(rows, y, preds, res, best, drop, sd, target, os.path.join(out, f'fit_{target}.png'))
    return res, best, drop


def plot(rows, y, preds, res, best, drop, sd, target, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
    # (a) LOO prediction vs measurement, best model, with the flat model as a horizontal line
    bats = sorted({r['battery'] for r in rows})
    cols = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
    p = preds[best]
    for b, c in zip(bats, cols):
        m = np.array([r['battery'] == b for r in rows])
        ax[0].scatter(y[m], p[m], s=36, color=c, label=b, edgecolor='k', lw=0.4)
    lo, hi = min(y.min(), p.min()) - 0.2, max(y.max(), p.max()) + 0.2
    ax[0].plot([lo, hi], [lo, hi], 'k-', lw=0.8, label='perfect')
    if sd:
        ax[0].fill_between([lo, hi], [lo - sd, hi - sd], [lo + sd, hi + sd], color='0.85', label=f'+-1 seed sd ({sd:.2f})')
    ax[0].axhline(float(np.mean(y)), color='0.4', ls='--', lw=1, label='flat model (mean)')
    ax[0].set_xlabel('measured ' + TARGETS[target][1], fontsize=8)
    ax[0].set_ylabel('LOO predicted (decades)', fontsize=8)
    ax[0].set_title(f'{best[1]} on {best[0]} features, each arm predicted with it left out', fontsize=9)
    ax[0].legend(fontsize=7)
    # (b) LOO error per model, flat line and seed-noise line
    keys = sorted(res, key=res.get)
    ax[1].barh([f'{k[1]} / {k[0]}' for k in keys], [res[k] for k in keys], color='#2a78d6')
    ax[1].axvline(res[('raw', 'flat')], color='0.3', ls='--', label='flat model')
    if sd:
        ax[1].axvline(sd, color='#e34948', ls=':', label='seed-noise sd (floor)')
    ax[1].set_xlabel('LOO RMSE (decades of KL)', fontsize=8)
    ax[1].set_title(f'leave-one-out error, n = {len(y)} arms', fontsize=9)
    ax[1].legend(fontsize=7)
    # (c) drop-one importance
    ks = sorted(drop, key=drop.get)
    ax[2].barh(ks, [drop[k] for k in ks], color=['#e34948' if drop[k] > 0 else '0.7' for k in ks])
    ax[2].axvline(0, color='k', lw=0.6)
    ax[2].set_xlabel('LOO RMSE increase when the feature is dropped (decades)', fontsize=8)
    ax[2].set_title(f'importance ({best[1]} / {best[0]})', fontsize=9)
    for a in ax:
        a.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print(f'plot: {path}')


def predict(sweep, batch, target):
    """Fit on every arm available now (none of the batch's), predict the batch's arms, write
    <sweep>/predictions_<batch>_<target>.json with a timestamp. Refuses if any of the batch has started."""
    d = os.path.join(table.ROOT, sweep)
    des = json.load(open(os.path.join(d, 'design.json')))
    arms = {k: a for k, a in des['arms'].items() if a['batch'] == batch}
    started = [k for k in arms if os.path.exists(os.path.join(d, k, 'metrics.jsonl'))]
    if started:
        raise SystemExit(f'{started} already started: predictions must be frozen before the batch runs')
    rows = load()
    out = {'made': time.strftime('%Y-%m-%d %H:%M:%S'), 'target': target, 'n_train': len(rows), 'arms': {}}
    for fs, feats in FEATURES.items():
        X, y = matrix(rows, feats, target)
        fitted = {name: model(name).fit(X, y) for name in MODELS}
        for k, a in arms.items():
            cfg = {**_defaults(), **des['base'], **a['ov']}
            r = {**cfg, **table.derived(cfg)}
            x = np.array([[f(r) for f in feats.values()]])
            e = out['arms'].setdefault(k, {})
            for name, m in fitted.items():
                if name == 'flat' and fs != 'raw':
                    continue
                e[f'{name}/{fs}'] = float(m.predict(x)[0])
            _, gp_sd = fitted['gp'].predict(x, return_std=True)
            e[f'gp/{fs}_sd'] = float(gp_sd[0])
    f = os.path.join(d, f'predictions_{batch}_{target}.json')
    json.dump(out, open(f, 'w'), indent=1)
    print(f'wrote {f} ({len(arms)} arms, fitted on {len(rows)})')
    for k, e in out['arms'].items():
        print(k, {m: round(v, 2) for m, v in e.items()})


def floor(out):
    """Mechanism check of the MLE floor: measured KL(p||q) at the switch against the analytic KL(p || p * noise) of
    noised anchors (table.py `kl_noise_floor`), plus the floor-additive fit KL_MLE = floor + a N (a = fit error per row)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = load()
    nf = np.array([r['kl_noise_floor'] for r in rows])
    km = np.array([r['kl_mle_held'] for r in rows])
    N = np.array([r['N'] for r in rows], float)
    a = float(np.median((km - nf) / N))
    pred = nf + a * N
    e_add = rmse(np.log10(pred), np.log10(km))
    e_flat = rmse(np.full_like(km, np.mean(np.log10(km))), np.log10(km))
    print(f'MLE floor, n = {len(rows)} arms: measured held KL at the switch vs analytic noise floor + {a:.3f} nats x N. '
          f'RMSE of log10 KL: additive model {e_add:.3f} decades, flat {e_flat:.3f}.')
    fig, ax = plt.subplots(figsize=(5.6, 5))
    sc = ax.scatter(nf + a * N, km, c=N, cmap='viridis', s=36, edgecolor='k', lw=0.4)
    lo, hi = 1e-3, max(km.max(), pred.max()) * 1.5
    ax.plot([lo, hi], [lo, hi], 'k-', lw=0.8, label='measured = predicted')
    ax.axhline(10 ** np.mean(np.log10(km)), color='0.4', ls='--', label='flat model (geometric mean)')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(f'predicted: KL(p || p * noise) + {a:.3f} x N (nats)', fontsize=8)
    ax.set_ylabel('measured KL(p||q) held-out at the MLE -> TB switch (nats)', fontsize=8)
    ax.set_title(f'MLE floor: anchor-noise term + per-row fit term; RMSE {e_add:.2f} vs flat {e_flat:.2f} decades',
                 fontsize=8)
    fig.colorbar(sc, label='N (rows)')
    ax.legend(fontsize=7)
    fig.tight_layout()
    f = os.path.join(out, 'mle_floor.png')
    os.makedirs(out, exist_ok=True)
    fig.savefig(f, dpi=110)
    print(f'plot: {f}')


def _defaults():
    import ast
    src = open(os.path.join(os.path.dirname(HERE), 'run.py'), encoding='utf-8').read()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'DEFAULTS')
    return ast.literal_eval(node.value.args[0]) if node.value.args else {
        kw.arg: ast.literal_eval(kw.value) for kw in node.value.keywords}


def check(sweep, batch, target):
    d = os.path.join(table.ROOT, sweep)
    pr = json.load(open(os.path.join(d, f'predictions_{batch}_{target}.json')))
    rows = {r['arm']: r for r in table.build([sweep])}
    got = {k: TARGETS[target][0](rows[k]) for k in pr['arms'] if k in rows and rows[k].get('kl_h_held') is not None}
    models = [m for m in next(iter(pr['arms'].values())) if not m.endswith('_sd')]
    print(f'Held-out batch {batch} of {sweep}: predictions frozen {pr["made"]} (fitted on {pr["n_train"]} arms), '
          f'measured {len(got)} arms. Error of log10 outcome ({TARGETS[target][1]}).')
    print(f'{"model/features":>16} {"RMSE (decades)":>15}')
    errs = {}
    for m in models:
        e = np.array([pr['arms'][k][m] - v for k, v in got.items()])
        errs[m] = rmse(e, 0 * e)
    for m, e in sorted(errs.items(), key=lambda kv: kv[1]):
        print(f'{m:>16} {e:15.3f}')
    print(f'\n{"arm":>6} {"measured":>9} ' + ' '.join(f'{m:>14}' for m in models))
    for k, v in got.items():
        print(f'{k:>6} {v:9.2f} ' + ' '.join(f'{pr["arms"][k][m]:14.2f}' for m in models))
    return errs, got, pr


if __name__ == '__main__':
    cmd = sys.argv[1]
    opt = lambda k, dflt: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else dflt
    target = opt('--target', 'kl_h_held')
    if cmd == 'loo':
        run_loo(target, opt('--out', os.path.join(table.ROOT, 'meta_fits')))
    elif cmd == 'floor':
        floor(opt('--out', os.path.join(table.ROOT, 'meta_fits')))
    elif cmd == 'predict':
        predict(sys.argv[2], opt('--batch', 'B'), target)
    elif cmd == 'check':
        check(sys.argv[2], opt('--batch', 'B'), target)
