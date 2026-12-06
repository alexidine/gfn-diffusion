"""Meta-model of TB convergence over the TB zoos (levels 9-12): how far a run gets (log10 KL at a fixed energy budget)
from a low-dimensional description of the problem and of the knobs, validated on configs, problems and whole zoos the
fit never saw.

    python analysis/toy_ladder/meta/zoo_fit.py [--target lw] [--out DIR]     (from energy_sampling/; CPU, ~1-3 min)

Data: zoo_table.py rows (finished runs). Target `lw` = log10 kl_win (KL over 0.64M-1.15M TB energy calls, geometric
mean of ~8 evals); `le` = log10 kl_end; `ls` = log10 calls_solved (runs never solved are dropped for it).

Two parameterisations, as the owner asked (2026-12-06: "some kind of latent or descriptive parameterization of problem
difficulty and the various knobs"):
  LATENT (item-response / matrix-factorisation form, as in collaborative filtering): y[c, p] = mu + a_p + b_c
      + u_p v_c (rank-1 interaction) on a zoo's config x problem table of seed means. a_p = the problem's difficulty,
      b_c = the config's skill, u_p v_c = whether a config's gain grows with a problem's sensitivity. Read: share of
      variance each term explains, and which problem descriptors the latent a_p / u_p track.
  DESCRIPTIVE: y = f(problem descriptors, knob descriptors grouped by mechanism, zoo_table.KNOB_GROUPS), f = ridge
      (additive), ridge with difficulty x knob products (the explanatory-IRT form), gradient-boosted trees (free
      interactions). Validated by grouped cross-validation: leave one CONFIG out (all its problems and seeds), leave one
      PROBLEM out, leave one ZOO out (a whole baseline recipe). Each against its null: the mean of the same zoo and
      problem (LOCO: "knobs do nothing"), the config's mean on its other problems (LOPO: "problems do not differ"), the
      flat mean. Seed noise (pooled within-cell sd) is the floor no model can beat.
  Importance: grouped permutation (a mechanism group's columns permuted together inside each held-out fold; the RMSE
  rise in decades), which credits correlated knobs as a group instead of splitting them."""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import zoo_table  # noqa: E402

SIMPLE = ['U-Base', 'U-Many', 'U-Str', 'U-Dim8', 'U-Mixed']
PROB = ['info_nats', 'N', 'log2_basins', 'mass_spread', 'log10_aniso', 'rot', 'log10_width_range', 'log10_narrow',
        'hier_depth']
CATS = {'center': ['mest', 'fwd_lme', 'head', 'mean_detached', 'exact', 'mean'], 'loss': ['pooled', 'tb', 'vargrad'],
        'kick_law': ['gauss', 'hess', 'loguni'], 'tb_kick_law': ['loguni', 'gauss', 'hess']}
GROUPS = dict(zoo_table.KNOB_GROUPS)
GROUPS['level'] = GROUPS['level'] + [f'{k}={v}' for k in ('center', 'loss') for v in CATS[k]]
GROUPS['store'] = GROUPS['store'] + [f'tb_kick_law={v}' for v in CATS['tb_kick_law']]
GROUPS['schedule'] = GROUPS['schedule'] + [f'kick_law={v}' for v in CATS['kick_law']]
KNOBS = [k for g in GROUPS.values() for k in g]
TARGETS = {'lw': ('kl_win', 'log10 KL(p||q) over 0.64-1.15M TB energy calls (decades)'),
           'le': ('kl_end', 'log10 KL(p||q), last 4 TB evals (decades)'),
           'ls': ('calls_solved', "log10 TB energy calls to the 'solved' rule (solved runs only)")}


def frame(target):
    import pandas as pd
    d = pd.DataFrame(zoo_table.build())
    col = TARGETS[target][0]
    d = d[d[col].notna() & (d[col] > 0)].copy()
    d['y'] = np.log10(d[col].astype(float))
    for k, vals in CATS.items():
        for v in vals:
            d[f'{k}={v}'] = (d[k] == v).astype(float)
    d = d[d['info_nats'].notna()].copy()
    d['cell'] = d['cid'] + '|' + d['problem']
    return d


def seed_sd(d):
    g = d.groupby('cell')['y']
    v = g.var().dropna()
    n = g.size()[v.index] - 1
    return float(np.sqrt((v * n).sum() / n.sum())), int(n.sum())


# ------------------------------------------------------------------ latent (one zoo's config x problem table)
def latent(d, zoo, probs):
    t = d[(d.zoo == zoo) & d.problem.isin(probs)].groupby(['cid', 'problem'])['y'].mean().unstack()
    t = t.dropna()   # configs run on every one of these problems
    Y = t.values
    mu = Y.mean()
    a = Y.mean(0) - mu           # problem difficulty (columns)
    b = Y.mean(1) - mu           # config skill (rows)
    R = Y - mu - a[None, :] - b[:, None]
    U, S, Vt = np.linalg.svd(R, full_matrices=False)
    tot = ((Y - mu) ** 2).sum()
    share = {'problem a_p': (len(b) * (a ** 2).sum()) / tot, 'config b_c': (len(a) * (b ** 2).sum()) / tot,
             'rank-1 u_p v_c': S[0] ** 2 / tot, 'rank-2': S[1] ** 2 / tot if len(S) > 1 else 0.0,
             'rest': (S[2:] ** 2).sum() / tot if len(S) > 2 else 0.0}
    u = Vt[0] * S[0] / math.sqrt(len(b))      # problem loadings of the first interaction axis
    v = U[:, 0] * math.sqrt(len(b))           # config scores on it (unit rms)
    return t, share, dict(zip(t.columns, a)), dict(zip(t.columns, u)), dict(zip(t.index, b)), dict(zip(t.index, v))


# ------------------------------------------------------------------ descriptive models
def X_of(d, inter=False):
    cols = PROB + KNOBS
    X = d[cols].astype(float).values
    if inter:   # difficulty x knob products: each knob's effect may scale with each problem descriptor
        P = d[PROB].astype(float).values
        K = d[[k for k in KNOBS if not k.startswith(('center=', 'loss=', 'kick_law=', 'tb_kick_law='))]].astype(float).values
        X = np.hstack([X, (P[:, :, None] * K[:, None, :]).reshape(len(d), -1)])
    return X


def model(name):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if name in ('ridge', 'ridge_x'):
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))
    if name == 'gbm':
        return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=8,
                                             l2_regularization=1.0, random_state=0)
    raise ValueError(name)


def null_pred(d, tr, te, kind):
    """The 'knobs do nothing' (LOCO: same zoo and problem mean), 'problems do not differ' (LOPO: the config's own mean
    on its other problems) and flat nulls, from training rows only."""
    D = d.iloc[tr]
    out = np.full(len(te), D['y'].mean())
    T = d.iloc[te]
    if kind == 'cid':
        m = D.groupby(['zoo', 'problem'])['y'].mean()
        out = np.array([m.get((z, p), D['y'].mean()) for z, p in zip(T.zoo, T.problem)])
    elif kind == 'problem':
        m = D.groupby('cid')['y'].mean()
        out = np.array([m.get(c, D['y'].mean()) for c in T.cid])
    return out


def cv(d, kind, names, perm_groups=False, seed=0):
    """Grouped CV: each group (a config, a problem or a zoo) held out in turn. Returns predictions per model and the
    null, and (perm_groups) the grouped permutation importance of the first model."""
    groups = d[kind].values
    preds = {n: np.full(len(d), np.nan) for n in names + ['null', 'flat']}
    imp = {g: [] for g in list(GROUPS) + ['problem']} if perm_groups else None
    rng = np.random.default_rng(seed)
    for g in np.unique(groups):
        te = np.where(groups == g)[0]
        tr = np.where(groups != g)[0]
        y = d['y'].values
        for n in names:
            inter = n == 'ridge_x'
            X = X_of(d, inter)
            m = model(n).fit(X[tr], y[tr])
            preds[n][te] = m.predict(X[te])
            if perm_groups and n == names[0]:
                base = (m.predict(X[te]) - y[te]) ** 2
                cols = PROB + KNOBS
                for gname, gcols in list(GROUPS.items()) + [('problem', PROB)]:
                    idx = [cols.index(c) for c in gcols]
                    Xp = X[te].copy()
                    # permute the group's columns jointly, drawing rows from the training set (the held-out group
                    # alone often has one value per column, so permuting within it does nothing)
                    Xp[:, idx] = X[tr][rng.integers(0, len(tr), len(te))][:, idx]
                    imp[gname].append(((m.predict(Xp) - y[te]) ** 2 - base).tolist())
        preds['null'][te] = null_pred(d, tr, te, kind)
        preds['flat'][te] = y[tr].mean()
    if perm_groups:
        mse0 = np.mean((preds[names[0]] - d['y'].values) ** 2)
        imp = {k: math.sqrt(max(mse0 + np.mean(sum(v, [])), 0)) - math.sqrt(mse0) for k, v in imp.items()}
    return preds, imp


def rmse(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2)))


def main(target, out):
    os.environ.setdefault('OMP_NUM_THREADS', '3')
    d = frame(target)
    sd, dof = seed_sd(d)
    print(f'target: {TARGETS[target][1]}; {len(d)} runs, {d.cid.nunique()} configs, {d.problem.nunique()} problems, '
          f'zoos {sorted(d.zoo.unique())}. Seed noise (pooled within config x problem sd): {sd:.3f} decades ({dof} dof).')
    res = {}
    # latent: zoo11 on the five simple problems, zoo9 on its four
    for zoo, probs in (('zoo11', SIMPLE), ('zoo9', ['U-Base', 'U-Many', 'U-Str', 'U-Dim8'])):
        t, share, a, u, b, v = latent(d, zoo, probs)
        res[f'latent_{zoo}'] = dict(share=share, a=a, u=u, n_configs=len(t))
        print(f'\nLATENT {zoo}: {len(t)} configs x {len(probs)} problems (seed means). Share of variance of the table:')
        print('  ' + ', '.join(f'{k} {100 * s:.0f}%' for k, s in share.items()))
        print(f'  {"problem":>9} {"difficulty a_p (dec)":>21} {"interaction loading u_p":>24}')
        for p in probs:
            print(f'  {p:>9} {a[p]:21.2f} {u[p]:24.2f}')
        top = sorted(v.items(), key=lambda kv: -abs(kv[1]))[:5]
        print('  configs most on the interaction axis: ' + '; '.join(
            f'{c.split(":")[1]} {json.loads(d[d.cid == c]["diff"].iloc[0]) if (d.cid == c).any() else ""} {s:+.1f}' for c, s in top))
    # descriptive CV
    names = ['gbm', 'ridge', 'ridge_x']
    print(f'\nDESCRIPTIVE, grouped cross-validation: RMSE of {TARGETS[target][1]} on the held-out group. Lower is '
          f'better; seed noise {sd:.2f} is the floor.')
    print(f'{"held out":>10} {"n groups":>8} ' + ' '.join(f'{n:>8}' for n in names) + f' {"null":>8} {"flat":>8}  null =')
    cvres = {}
    for kind, nul in (('cid', 'same zoo+problem mean (knobs do nothing)'),
                      ('problem', "config's mean on other problems"), ('zoo', 'flat')):
        preds, imp = cv(d, kind, names, perm_groups=(kind == 'cid'))
        e = {n: rmse(p, d['y'].values) for n, p in preds.items()}
        cvres[kind] = dict(rmse=e, imp=imp, preds={n: p.tolist() for n, p in preds.items()})
        print(f'{kind:>10} {d[kind].nunique():8d} ' + ' '.join(f'{e[n]:8.3f}' for n in names)
              + f' {e["null"]:8.3f} {e["flat"]:8.3f}  {nul}')
        if imp:
            print('   grouped permutation importance (leave-config-out, gbm): RMSE rise when the group is scrambled (dec): '
                  + ', '.join(f'{k} {v:+.3f}' for k, v in sorted(imp.items(), key=lambda kv: -kv[1])))
    res['cv'] = {k: dict(rmse=v['rmse'], imp=v['imp']) for k, v in cvres.items()}
    res['seed_sd'] = sd
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, f'zoo_fit_{target}.json'), 'w'), indent=1)
    plot(d, cvres, sd, target, os.path.join(out, f'zoo_fit_{target}.png'))
    return d, cvres


def plot(d, cvres, sd, target, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    y = d['y'].values
    kinds = [('cid', 'held-out config'), ('problem', 'held-out problem'), ('zoo', 'held-out zoo')]
    fig, ax = plt.subplots(1, 4, figsize=(21, 5))
    probs = sorted(d.problem.unique())
    cmap = plt.get_cmap('tab20')
    for a, (kind, title) in zip(ax[:3], kinds):
        p = np.array(cvres[kind]['preds']['gbm'])
        for i, pr in enumerate(probs):
            m = (d.problem == pr).values
            a.scatter(y[m], p[m], s=10, color=cmap(i % 20), label=pr, alpha=0.75)
        lo, hi = np.nanmin([y.min(), np.nanmin(p)]) - 0.2, np.nanmax([y.max(), np.nanmax(p)]) + 0.2
        a.plot([lo, hi], [lo, hi], 'k-', lw=0.8)
        a.fill_between([lo, hi], [lo - sd, hi - sd], [lo + sd, hi + sd], color='0.85', zorder=0)
        a.axhline(float(np.mean(y)), color='0.4', ls='--', lw=1)
        e = cvres[kind]['rmse']
        a.set_title(f'gbm, {title}: RMSE {e["gbm"]:.2f} (null {e["null"]:.2f}, flat {e["flat"]:.2f}) dec', fontsize=9)
        a.set_xlabel('measured ' + TARGETS[target][1], fontsize=8)
        a.set_ylabel('predicted (decades)', fontsize=8)
        a.tick_params(labelsize=7)
    ax[0].legend(fontsize=6, ncol=2, loc='upper left')
    # RMSE bars per held-out kind and model, with null, flat and seed-noise lines
    names = ['gbm', 'ridge', 'ridge_x', 'null', 'flat']
    w = 0.16
    for j, n in enumerate(names):
        ax[3].bar(np.arange(3) + (j - 2) * w, [cvres[k]['rmse'][n] for k, _ in kinds], w, label=n,
                  color=['#2a78d6', '#1baf7a', '#eda100', '0.55', '0.8'][j])
    ax[3].axhline(sd, color='#e34948', ls=':', label=f'seed noise {sd:.2f}')
    ax[3].set_xticks(range(3))
    ax[3].set_xticklabels([t for _, t in kinds], fontsize=8)
    ax[3].set_ylabel('RMSE (decades)', fontsize=8)
    ax[3].set_title('prediction error on held-out groups (lower is better)', fontsize=9)
    ax[3].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=105)
    print(f'plot: {path}')


if __name__ == '__main__':
    opt = lambda k, dflt: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else dflt
    main(opt('--target', 'lw'), opt('--out', os.path.join(zoo_table.ROOT, 'meta_fits')))
