"""Second pass over day_census.csv (CPU, one process): Delta-ML columns with the pilot's rules, Day's 26 searched groups,
enantiomorph-aware space-group flags, reference-cost estimate, strata. Rewrites day_census.csv; prints the tables.

Delta-ML rules copied from eval/day_bench/day_landscape.py (read-only): a correction counts when its energy and committee
uncertainty are finite and the uncertainty <= 10 kJ/mol; its zero is the lowest corrected energy over the FIT+DMA ids.
Reference (ref_all) = every structure within 10 kJ/mol under FIT+DMA or under the correction. Window (consensus) =
within 8 kJ/mol under both (FIT+DMA only where no correction exists), as protocol_report's headline window.
"""
import glob
import os

import numpy as np
import pandas as pd

D = 'D:/crystal_datasets'
LAND = f'{D}/day1000_fitdma/FIT-DMA_Landscapes'
DML = f'{D}/day1000_deltaml/Delta-ML_Corr_Landscapes'
OUT = os.path.dirname(os.path.abspath(__file__))
OURS4 = {2, 14, 19, 61}
# Day's 26 searched groups: the space group encoded in the structure ids (<mol>-QR-<sg>-<trial>-<step>) over all
# 1,017 landscapes; 25 groups appear in >= 1,007 landscapes and P1 in 932; six others (41, 45, 92, 110, 114, 122)
# occur in <= 2 landscapes and are not search groups.
DAY26 = {1, 2, 4, 5, 7, 9, 13, 14, 15, 18, 19, 20, 29, 33, 43, 56, 60, 61, 76, 86, 88, 96, 145, 148, 154, 169}
ENANTIO = {76: 78, 78: 76, 91: 95, 95: 91, 92: 96, 96: 92, 144: 145, 145: 144, 151: 153, 153: 151, 152: 154, 154: 152,
           169: 170, 170: 169, 171: 172, 172: 171, 178: 179, 179: 178, 180: 181, 181: 180, 212: 213, 213: 212}
WIN, REF_WIN, MAX_U = 8.0, 10.0, 10.0
# pilot reference refine (exp-6 tuned, FIRE 500 steps, CPU), reference_all_refine.log: (cells, wall s from first log
# stamp to file mtime, refine s printed)
PILOT_REF = {'mexcup': (167, 124, 118), 'lijfug': (288, 205, 191), 'dihixl': (268, 221, 211),
             'dunven': (319, 254, 239), 'xdhurc': (577, 488, 469), 'fowbau': (657, 628, 600)}


def deltaml(fam):
    t = pd.concat([pd.read_csv(f, usecols=['id', 'spacegroup', 'energy']) for f in
                   glob.glob(os.path.join(LAND, fam, '*.csv'))]).drop_duplicates('id').set_index('id')
    t['frel'] = t.energy - t.energy.min()
    p = os.path.join(DML, fam, 'corrected.csv')
    t['crel'] = np.nan
    if os.path.exists(p):
        c = pd.read_csv(p, usecols=['structure', 'uncertainty', 'corrected_energy_kjmol'])
        c = c[np.isfinite(c.corrected_energy_kjmol) & np.isfinite(c.uncertainty) & (c.uncertainty <= MAX_U)]
        c = c.set_index('structure').corrected_energy_kjmol
        c = c[c.index.isin(t.index)]
        if len(c):
            t.loc[c.index, 'crel'] = c - c.min()
    has = t.crel.notna()
    ref = (t.frel <= REF_WIN) | (has & (t.crel <= REF_WIN))
    cons = (t.frel <= WIN) & (~has | (t.crel <= WIN))
    w = t[cons]
    return dict(n_ref10_union=int(ref.sum()), n_win8_consensus=int(cons.sum()),
                n_win8_consensus_our4=int(w.spacegroup.isin(OURS4).sum()),
                share_win8_consensus_our4=round(float(w.spacegroup.isin(OURS4).mean()) if len(w) else np.nan, 3),
                deltaml_coverage=round(float(has.mean()), 3))


def sgs(s):
    return [] if pd.isna(s) or s == '' else [int(float(x)) for x in str(s).split(';')]


def band(x, edges, labels):
    for e, l in zip(edges, labels):
        if x <= e:
            return l
    return labels[-1]


def table(t, col, caption, order=None):
    v = t[col].value_counts()
    if order:
        v = v.reindex(order).fillna(0).astype(int)
    print(f'\n{caption}\n| {col} | molecules (count) |\n|---|---|')
    for k, n in v.items():
        print(f'| {k} | {n} |')


def main():
    t = pd.read_csv(os.path.join(OUT, 'day_census.csv'), keep_default_na=False, na_values=[''])
    extra = pd.DataFrame([deltaml(f) for f in t.refcode])
    for c in extra:
        t[c] = extra[c]
    t = t.drop(columns=['deltaml'])
    eq = lambda g: g in DAY26 or ENANTIO.get(g) in DAY26
    t['exp_sg_primary_in_day26'] = t.exp_sg_primary.apply(lambda g: None if pd.isna(g) else eq(int(g)))
    t['exp_sg_any_in_day26'] = t.exp_sgs.apply(lambda s: any(eq(g) for g in sgs(s)) if sgs(s) else None)
    t['exp_sg_primary_in_our4'] = t.exp_sg_primary.apply(lambda g: None if pd.isna(g) else int(g) in OURS4)
    t['exp_sg_any_in_our4'] = t.exp_sgs.apply(lambda s: any(g in OURS4 for g in sgs(s)) if sgs(s) else None)
    t['exp_special_position'] = t.exp_zprime_min.apply(lambda z: None if pd.isna(z) else bool(z < 1))
    # reference cost estimate: pilot rate (wall s per reference cell) times cells; pilot molecules 7-8 heavy atoms
    cells = np.array([v[0] for v in PILOT_REF.values()])
    wall = np.array([v[1] for v in PILOT_REF.values()])
    rate = float(wall.sum() / cells.sum())
    t['est_ref_refine_cpu_min'] = (t.n_ref10_union * rate / 60).round(1)
    # seen flags
    t['seen_clari'] = t.clari_family.isin(['train', 'val']) | (t.clari_skeleton_other_family > 0)
    t['seen_oxtal'] = t.oxtal_family.eq('train') | (t.oxtal_skeleton_other_family > 0)
    t['seen_packflow'] = t.packflow_family.isin(['train', 'val']) | (t.packflow_skeleton_other_family > 0)
    t['seen_clari_family_only'] = t.clari_family.isin(['train', 'val'])
    t['seen_oxtal_family_only'] = t.oxtal_family.eq('train')
    t['heavy_band'] = t.n_heavy.apply(lambda n: 'unknown' if pd.isna(n) else
                                      band(n, [8, 10, 12, 14], ['<=8', '9-10', '11-12', '13-14', '>=15']))
    t['window_band'] = t.n_win8_consensus.apply(lambda n: band(n, [25, 50, 100, 200], ['<=25', '26-50', '51-100',
                                                                                        '101-200', '>200']))
    first = ['refcode', 'in_pilot', 'n_heavy', 'heavy_band', 'elements', 'mw', 'smiles', 'chirality', 'n_minima',
             'n_win8', 'n_win8_consensus', 'window_band', 'n_win8_our4', 'share_win8_our4', 'n_win8_consensus_our4',
             'share_win8_consensus_our4', 'lowest_sg', 'lowest_sg_in_our4', 'exp_refcodes', 'exp_sgs',
             'exp_sg_primary', 'exp_sg_primary_in_day26', 'exp_sg_any_in_day26', 'exp_sg_primary_in_our4',
             'exp_sg_any_in_our4', 'exp_zprime_min', 'exp_special_position', 'day_rank_of_expt', 'nnp_list',
             'clari_family', 'oxtal_family', 'packflow_family', 'seen_clari', 'seen_oxtal', 'seen_packflow', 'sala',
             'molcrystalflow', 'ours_pool_v1', 'ours_pool8', 'n_ref10_union', 'est_ref_refine_cpu_min']
    t = t[first + [c for c in t.columns if c not in first]]
    t.to_csv(os.path.join(OUT, 'day_census.csv'), index=False)

    print(f'reference refine rate {rate:.3f} wall s per cell (pilot, 6 molecules)')
    pil = t[t.in_pilot].set_index('refcode')
    print(pil[['n_ref10_union', 'n_win8_consensus', 'n_win8', 'est_ref_refine_cpu_min']])
    c, o, p = t.seen_clari, t.seen_oxtal, t.seen_packflow
    print('\nseen strata (molecule level incl. other-family skeleton matches):')
    print(' seen by Clari and OXtal', int((c & o).sum()), '| unseen by Clari', int((~c).sum()), '| unseen by OXtal',
          int((~o).sum()), '| unseen by both', int((~c & ~o).sum()), '| unseen by PackFlow', int((~p).sum()),
          '| unseen by all three', int((~c & ~o & ~p).sum()))
    cf, of = t.seen_clari_family_only, t.seen_oxtal_family_only
    print(' family-only: unseen by Clari', int((~cf).sum()), '| by OXtal', int((~of).sum()), '| by both',
          int((~cf & ~of).sum()))
    for col in ['heavy_band', 'window_band', 'exp_sg_primary_in_our4', 'exp_sg_primary_in_day26', 'chirality',
                'nnp_list', 'exp_special_position']:
        table(t, col, f'counts by {col}')
    held = t[~c & ~o]
    print(pd.crosstab(t.heavy_band, [~c & ~o]))
    cols = ['refcode', 'n_heavy', 'elements', 'mw', 'smiles', 'chirality', 'n_win8_consensus',
            'share_win8_consensus_our4', 'lowest_sg', 'exp_refcodes', 'exp_sgs', 'exp_zprime_min', 'packflow_family',
            'nnp_list', 'n_ref10_union', 'est_ref_refine_cpu_min', 'clari_family', 'oxtal_family',
            'n_other_family_skeleton_refcodes']
    held[cols].sort_values('n_heavy').to_csv(os.path.join(OUT, 'held_out_by_clari_and_oxtal.csv'), index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_rows', 200)
    print(held[cols].sort_values('n_heavy').to_string(index=False))


if __name__ == '__main__':
    main()
