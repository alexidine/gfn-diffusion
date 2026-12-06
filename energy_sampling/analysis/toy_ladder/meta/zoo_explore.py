"""Untried knob settings scored by the zoo meta-model: one- and two-knob moves from the level-11 recipe, predicted per
problem by gradient-boosted trees refitted on bootstrap resamples of the configs (spread = the model's uncertainty).

    python analysis/toy_ladder/meta/zoo_explore.py [--boot 20]      (from energy_sampling/; CPU, ~2 min)

Baseline: zoo11's recipe (z000) rows, one per problem, with evaluations on averaged weights (eval_ema 0.999, as level
12 reads every run). A move sets knob descriptors (zoo_table.knob_desc) to values seen somewhere in the zoos; a pair of
moves was never run jointly unless the table says so, so a pair's prediction rests on the trees' additivity. Output:
predicted change of log10 KL at 0.64-1.15M TB calls vs the baseline (decades; negative = better), mean over the simple
five problems and over the hard ones, with the bootstrap sd. The model's leave-one-config-out error (zoo_fit.py) is the
resolution: a predicted change smaller than it is not a prediction."""
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import zoo_fit  # noqa: E402

# moves: name -> descriptor overrides (values the zoos ran somewhere)
MOVES = {
    'blocks 3': {'blocks': 3},
    'blocks 1': {'blocks': 1},
    'bins 64': {'log2_bins': 6.0},
    'width 512': {'log2_tf_width': 9.0},
    'TB LR 5e-5': {'log10_tb_lr': np.log10(5e-5)},
    'TB LR 2e-4': {'log10_tb_lr': np.log10(2e-4)},
    'draws 128/step': {'log2_fwd': 7.0},
    'draws 512/step': {'log2_fwd': 9.0},
    'stored 256/step': {'log2_bwd': 8.0},
    'stored 16/step': {'log2_bwd': 4.0},
    'stored kicks hess': {'tb_kick_law=hess': 1.0, 'tb_kick_law=loguni': 0.0},
    'ramp 100': {'tb_ramp': 100},
    'no decay': {'decay_frac': 0.0},
    'clip off': {'clip_rel': 0.0},
    'clip 4x': {'clip_rel': 4.0},
    'start heat 1.5': {'start_heat': 1.5},
    'start heat 0.4': {'start_heat': 0.4},
    'knee MAD 4': {'knee_mad': 4.0},
    'level fwd_lme': {'center=fwd_lme': 1.0, 'center=mest': 0.0},
    'Adam (no SOAP)': {'soap': 0},
}


def apply(row, mv):
    r = row.copy()
    for k, v in mv.items():
        r[k] = v
    r['log10_lr_per_draw'] = r['log10_tb_lr'] - 0.5 * np.log10(2 ** r['log2_fwd'])
    fw, bw = 2 ** r['log2_fwd'], 2 ** r['log2_bwd']
    r['stored_share'] = bw / (fw + bw)
    return r


def main(boot):
    import pandas as pd
    os.environ.setdefault('OMP_NUM_THREADS', '3')
    d = zoo_fit.frame('lw')
    cols = zoo_fit.PROB + zoo_fit.KNOBS
    base = d[d.cid == 'zoo11:z000'].groupby('problem')[cols].first().copy()
    base['eval_ema'] = 0.999
    cands = {'baseline': {}}
    cands.update({k: v for k, v in MOVES.items()})
    for a, b in itertools.combinations(MOVES, 2):
        if set(MOVES[a]) & set(MOVES[b]):
            continue
        cands[f'{a} + {b}'] = {**MOVES[a], **MOVES[b]}
    rows, keys = [], []
    for name, mv in cands.items():
        for p, r in base.iterrows():
            rows.append(apply(r, mv))
            keys.append((name, p))
    Xc = pd.DataFrame(rows)[cols].astype(float).values
    cids = d.cid.unique()
    rng = np.random.default_rng(0)
    P = []
    for i in range(boot):
        pick = rng.choice(cids, len(cids), replace=True)
        D = pd.concat([d[d.cid == c] for c in pick])
        m = zoo_fit.model('gbm').fit(D[cols].astype(float).values, D['y'].values)
        P.append(m.predict(Xc))
    P = np.array(P)                                    # [boot, candidates x problems]
    idx = pd.MultiIndex.from_tuples(keys, names=['cand', 'problem'])
    df = pd.DataFrame(P.T, index=idx)
    delta = df.sub(df.xs('baseline', level='cand'), level='problem')
    simple = [p for p in zoo_fit.SIMPLE if p in base.index]
    hard = [p for p in base.index if p not in simple]
    out = pd.DataFrame({
        'simple5 mean': delta.loc[(slice(None), simple), :].groupby(level='cand').mean().mean(1),
        'simple5 sd': delta.loc[(slice(None), simple), :].groupby(level='cand').mean().std(1),
        'hard mean': delta.loc[(slice(None), hard), :].groupby(level='cand').mean().mean(1),
        'hard sd': delta.loc[(slice(None), hard), :].groupby(level='cand').mean().std(1)})
    out = out.drop('baseline').sort_values('simple5 mean')
    pd.set_option('display.width', 200)
    print(f'Predicted change of log10 KL at 0.64-1.15M TB calls vs the level-11 recipe read on averaged weights '
          f'(decades, negative = better), gbm refitted on {boot} bootstrap resamples of the {len(cids)} configs; '
          f'mean over the simple five problems and over the {len(hard)} hard ones ({", ".join(hard)}), sd = bootstrap '
          f'spread. Single moves first, then the 10 best and 5 worst pairs by the simple-five mean.')
    singles = out.loc[[k for k in MOVES]].sort_values('simple5 mean')
    print(singles.round(3).to_string())
    pairs = out.loc[[k for k in out.index if ' + ' in k]]
    print(pairs.head(10).round(3).to_string())
    print(pairs.tail(5).round(3).to_string())
    print('\nbest by the hard-problem mean:')
    print(out.sort_values('hard mean').head(10).round(3).to_string())
    f = os.path.join(zoo_fit.zoo_table.ROOT, 'meta_fits', 'zoo_explore.csv')
    out.to_csv(f)
    print(f'wrote {f}')


if __name__ == '__main__':
    main(int(sys.argv[sys.argv.index('--boot') + 1]) if '--boot' in sys.argv else 20)
