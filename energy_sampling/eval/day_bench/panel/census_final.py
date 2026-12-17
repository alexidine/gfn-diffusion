"""Final pass over day_census.csv (CPU, one process): Day ESI Table S3 (parsed 2026-10-19 by the scouting report,
../day_filter_check/day_table_s3.csv) for experimental forms and ranks, designed hold-out lists, final seen flags,
strata tables and the held-out stratum. Run after build_census.py, census_post.py and check_unseen.py.

Seen rule per generator: the family (first six refcode letters) is in its list, OR a CSD-wide same-molecule refcode
(check_unseen.py: homomolecular crystal, stereo-free InChIKey block) of any family is in its list. PackFlow's CSD-wide
check ran only on molecules absent from Clari or OXtal; elsewhere its flag adds the csd_fd_v5 skeleton check
(Z' >= 1 entries only).
"""
import os

import numpy as np
import pandas as pd

OUT = os.path.dirname(os.path.abspath(__file__))
S3 = os.path.join(OUT, '..', 'day_filter_check', 'day_table_s3.csv')
OURS4 = {2, 14, 19, 61}
DAY26 = {1, 2, 4, 5, 7, 9, 13, 14, 15, 18, 19, 20, 29, 33, 43, 56, 60, 61, 76, 86, 88, 96, 145, 148, 154, 169}
ENANTIO = {76: 78, 78: 76, 91: 95, 95: 91, 92: 96, 96: 92, 144: 145, 145: 144, 151: 153, 153: 151, 152: 154, 154: 152,
           169: 170, 170: 169, 171: 172, 172: 171, 178: 179, 179: 178, 180: 181, 181: 180, 212: 213, 213: 212}
# generator_scouting_report.md Table 2 (OXtal rigid targets in Day + blind-test OBEQUJ; Clari Teaching Subset in Day)
OXTAL_TARGETS = {'antcen', 'boqqut', 'capryl', 'cumjoj', 'dezduh', 'gacgau', 'golhib', 'huryuq', 'ihepug', 'imazol',
                 'leczol', 'pahyon', 'rohbul', 'umimio', 'uracil', 'wexrey', 'xuldud', 'obequj'}
TEACHING = {'annule', 'antquo', 'benzen', 'bnzqui', 'cimnuh', 'civxio', 'coumar', 'cukciu', 'cychex', 'cyhexo',
            'ethlen', 'facfaq', 'fannul', 'fluren', 'furane', 'naphta', 'qqqcis', 'zzzsae', 'zzzweo'}
UNMATCHED = {'BUVGAC', 'DNNEPH10', 'IHEPUG02', 'MEGNES', 'QIBCEK', 'XUGHUD01'}


def in26(g):
    return g in DAY26 or ENANTIO.get(g) in DAY26


def table(t, col, caption, order=None):
    v = t[col].value_counts(dropna=False)
    if order:
        v = v.reindex(order).fillna(0).astype(int)
    print(f'\n{caption}\n| {col} | molecules (count) |\n|---|---|')
    for k, n in v.items():
        print(f'| {k} | {n} |')


def main():
    t = pd.read_csv(os.path.join(OUT, 'day_census.csv'), keep_default_na=False, na_values=[''])
    s3 = pd.read_csv(S3, na_values=['None'])
    s3['fam'] = s3.stem.str.lower()
    g = s3.groupby('fam')
    best = s3.sort_values('numerical_rank').groupby('fam').first()
    agg = pd.DataFrame({
        's3_refcodes': g.refcode.agg(';'.join),
        's3_sgs': g.sg_number.agg(lambda x: ';'.join(str(int(v)) for v in x)),
        's3_n_forms': g.size(),
        's3_ranks': g.numerical_rank.agg(lambda x: ';'.join('unmatched' if pd.isna(v) else str(int(v)) for v in x)),
        's3_best_rank': g.numerical_rank.min(),
        's3_best_e_above_min_kjmol': g.e_rank_kjmol.min(),
        's3_any_unmatched': g.numerical_rank.agg(lambda x: bool(x.isna().any())),
        's3_primary_sg': best.sg_number,
    })
    for c in agg:
        t[c] = t.refcode.map(agg[c])
    t['day_rank_of_expt'] = t.s3_ranks
    t['s3_primary_sg_in_day26'] = t.s3_primary_sg.apply(lambda v: None if pd.isna(v) else in26(int(v)))
    t['s3_primary_sg_in_our4'] = t.s3_primary_sg.apply(lambda v: None if pd.isna(v) else int(v) in OURS4)
    t['s3_any_sg_in_our4'] = t.s3_sgs.apply(lambda s: None if pd.isna(s) else any(int(v) in OURS4
                                                                                   for v in str(s).split(';')))
    t['designed_holdout'] = np.where(t.refcode.isin(OXTAL_TARGETS), 'OXtal target (all OXtal- and Clari-line)',
                                     np.where(t.refcode.isin(TEACHING), 'Clari Teaching Subset (Clari line only)', ''))
    # Day landscapes sharing a stereo-free skeleton: same molecule (equal isomeric SMILES) or a stereoisomer. A CSD-wide
    # hit in a stereoisomer sibling's family is a different molecule and is dropped.
    dm = pd.read_csv('D:/crystal_datasets/paper_review_nov02/data/day_molecules.csv.gz').set_index('refcode')

    def iso(f):
        from rdkit import Chem
        s = dm.smiles_day.get(f)
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        return Chem.MolToSmiles(m) if m is not None else None
    by_key = {}
    for f, k in zip(t.refcode, t.ik14):
        if isinstance(k, str):
            by_key.setdefault(k, []).append(f)
    sib, stereo_sib = {}, {}
    for f, k in zip(t.refcode, t.ik14):
        others = [g for g in by_key.get(k, []) if g != f] if isinstance(k, str) else []
        sib[f] = ';'.join(f'{g}({"same molecule" if iso(g) == iso(f) else "stereoisomer"})' for g in others)
        stereo_sib[f] = {g.upper() for g in others if iso(g) != iso(f)}
    t['day_skeleton_siblings'] = t.refcode.map(sib)
    has_stereo_sib = t.refcode.map(lambda f: bool(stereo_sib[f]))
    for gen in ['clari', 'oxtal', 'packflow']:
        col = f'csd_wide_{gen}_hits'
        t[col] = [';'.join(h for h in str(v).split(';') if h and h[:6] not in stereo_sib[f]) if isinstance(v, str)
                  else '' for f, v in zip(t.refcode, t[col])]
    for gen, fam_col, fam_seen in [('clari', 'clari_family', ['train', 'val']), ('oxtal', 'oxtal_family', ['train'])]:
        hits = t[f'csd_wide_{gen}_hits'].fillna('').astype(str)
        t[f'seen_{gen}'] = t[fam_col].isin(fam_seen) | (hits != '')
    pfh = t.csd_wide_packflow_hits.fillna('').astype(str)
    t['seen_packflow'] = (t.packflow_family.isin(['train', 'val']) | (pfh != '') |
                          ((t.packflow_skeleton_other_family > 0) & ~has_stereo_sib & ~t.csd_wide_checked))
    # seen only through another family's refcode (not the Day family itself): a weaker, stereo-free match
    t['seen_via_other_family_only'] = [';'.join(g for g, fc, ok in
                                                [('clari', r.clari_family, ['train', 'val']),
                                                 ('oxtal', r.oxtal_family, ['train'])]
                                                if fc not in ok and r[f'seen_{g}']) for _, r in t.iterrows()]
    c, o, p = t.seen_clari, t.seen_oxtal, t.seen_packflow
    t['leak_stratum'] = np.select([c & o, ~c & o, c & ~o, ~c & ~o],
                                  ['seen by Clari and OXtal', 'unseen by Clari only', 'unseen by OXtal only',
                                   'unseen by both'], default='')
    t['exp_rank_band'] = t.s3_best_rank.apply(lambda r: 'no S3 row' if pd.isna(r) else
                                              ('0' if r == 0 else '1-5' if r <= 5 else '6-35' if r <= 35 else '>35'))
    drop = ['exp_sg_primary_in_day26', 'exp_sg_any_in_day26', 'exp_sg_primary_in_our4', 'exp_sg_any_in_our4',
            'seen_clari_family_only', 'seen_oxtal_family_only']
    t = t.drop(columns=[x for x in drop if x in t])
    t.to_csv(os.path.join(OUT, 'day_census.csv'), index=False)

    print('S3 families matched:', int(t.s3_refcodes.notna().sum()), 'of', len(t))
    print(t[t.in_pilot][['refcode', 's3_refcodes', 's3_sgs', 's3_ranks', 'leak_stratum', 'seen_packflow']])
    print('\nseen-by-all (Clari, OXtal, PackFlow)', int((c & o & p).sum()))
    for col in ['leak_stratum', 'heavy_band', 'window_band', 's3_primary_sg_in_our4', 's3_primary_sg_in_day26',
                'exp_rank_band', 'designed_holdout', 'nnp_list', 'chirality']:
        table(t, col, f'counts by {col}')
    print('\nunseen by PackFlow', int((~p).sum()), '| unseen by all three', int((~c & ~o & ~p).sum()))
    print(pd.crosstab(t.heavy_band, t.leak_stratum))
    print(pd.crosstab(t.heavy_band, t.s3_primary_sg_in_our4))
    print(pd.crosstab(t.heavy_band, t.window_band))
    held = t[~c & ~o].sort_values(['n_heavy', 'refcode'])
    cols = ['refcode', 'n_heavy', 'elements', 'mw', 'smiles', 'chirality', 'n_win8_consensus',
            'share_win8_consensus_our4', 's3_refcodes', 's3_sgs', 's3_ranks', 's3_primary_sg_in_our4',
            'designed_holdout', 'seen_packflow', 'nnp_list', 'n_ref10_union', 'est_ref_refine_cpu_min']
    held[cols].to_csv(os.path.join(OUT, 'held_out_by_clari_and_oxtal.csv'), index=False)
    pd.set_option('display.width', 250)
    print(held[cols].to_string(index=False))
    # unseen by Clari only, small
    uc = t[~c & o].sort_values('n_heavy')
    print('\nunseen by Clari only:', uc[['refcode', 'n_heavy', 'designed_holdout', 's3_ranks']].to_string(index=False))


if __name__ == '__main__':
    main()


def report_other_family():
    t = pd.read_csv(os.path.join(OUT, 'day_census.csv'))
    x = t[t.seen_via_other_family_only.notna()]
    print('\nseen only via another family:')
    print(x[['refcode', 'chirality', 'seen_via_other_family_only', 'csd_wide_clari_hits', 'csd_wide_oxtal_hits',
             'designed_holdout', 'day_skeleton_siblings']].to_string(index=False))


report_other_family()
