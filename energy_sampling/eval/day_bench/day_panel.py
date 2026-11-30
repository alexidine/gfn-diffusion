"""One row per Day landscape molecule, for choosing benchmark molecules: size, how many low minima its landscape holds and
how many of them a set of space groups can express, and which samplers' training data hold the molecule (leak flags).

Leak flags, per molecule:
  ours     the molecule's stereo-free InChIKey block is among our training pool's (pool file, column ``key``);
  clari    the split of the molecule's CSD family in Clari's CSD manifest (``csd_clari.csv``: id, split): the most
           training-like split any family member is in ('train' > 'val' > 'test'), or '' when no member is listed;
  oxtal    a member of the family is in OXtal's training CSD ids (one id per line).
A CSD family is the refcode's first six letters; Day's landscape directories are named by family.

usage:
    python -m eval.day_bench.day_panel OUT_CSV [--landscapes DIR] [--molecules CSV] [--pool CSV] [--clari CSV]
        [--oxtal TXT] [--groups 2,14,19,61] [--window 8]
"""
import argparse
import glob
import os

import pandas as pd

D = 'D:/crystal_datasets'
LEAKS = 'C:/Users/mikem/Projects/mxt_gfn/external_generators/leak_lists'
SPLIT_RANK = {'train': 3, 'val': 2, 'test': 1}


def window_stats(csvs, groups, window):
    """(minima within ``window`` kJ/mol of the landscape's lowest, the share of them in ``groups``, the lowest
    structure's space group) over the union of a landscape's CSVs."""
    t = pd.concat([pd.read_csv(f, usecols=['id', 'spacegroup', 'energy']) for f in csvs]).drop_duplicates('id')
    t = t.reset_index(drop=True)
    rel = t.energy - t.energy.min()
    w = t[rel <= window]
    return len(w), float(w.spacegroup.isin(groups).mean()), int(t.spacegroup.iloc[int(t.energy.values.argmin())])


def family_split(ids_splits):
    """{family: most training-like split} from (CSD id, split) pairs."""
    out = {}
    for i, s in ids_splits:
        f = str(i)[:6].upper()
        if SPLIT_RANK.get(s, 0) > SPLIT_RANK.get(out.get(f), 0):
            out[f] = s
    return out


def panel(landscapes, molecules, pool, clari, oxtal, groups, window):
    mols = pd.read_csv(molecules).set_index('refcode')
    pool_blocks = set(pd.read_csv(pool, usecols=['key']).key.str.split('-').str[0])
    clari_fam = family_split(pd.read_csv(clari).itertuples(index=False))
    with open(oxtal) as fh:
        oxtal_fam = {line.strip()[:6].upper() for line in fh if line.strip()}
    rows = []
    for d in sorted(glob.glob(os.path.join(landscapes, '*', ''))):
        fam = os.path.basename(os.path.dirname(d))
        csvs = glob.glob(os.path.join(d, '*.csv'))
        if not csvs:
            continue
        n_win, share, gmin = window_stats(csvs, groups, window)
        m = mols.loc[fam] if fam in mols.index else None
        key = None if m is None or pd.isna(m.inchikey) else str(m.inchikey).split('-')[0]
        rows.append(dict(refcode=fam, n_heavy=None if m is None or pd.isna(m.n_heavy) else int(m.n_heavy),
                         n_atoms=None if m is None or pd.isna(m.n_atoms) else int(m.n_atoms), n_window=n_win, share_in_groups=round(share, 3),
                         lowest_sg=gmin, lowest_in_groups=gmin in groups,
                         ours=None if key is None else key in pool_blocks,
                         clari=clari_fam.get(fam.upper(), ''), oxtal=fam.upper() in oxtal_fam))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out_csv')
    ap.add_argument('--landscapes', default=f'{D}/day1000_fitdma/FIT-DMA_Landscapes')
    ap.add_argument('--molecules', default=f'{D}/paper_review_nov02/data/day_molecules.csv.gz')
    ap.add_argument('--pool', default=f'{D}/paper_review_nov02/pool/pool_v1.csv.gz')
    ap.add_argument('--clari', default=f'{LEAKS}/packora/csv_manifests/csd_clari.csv')
    ap.add_argument('--oxtal', default=f'{LEAKS}/oxtal_train_ccdc_ids.txt')
    ap.add_argument('--groups', default='2,14,19,61')
    ap.add_argument('--window', type=float, default=8.0)
    a = ap.parse_args()
    groups = {int(g) for g in a.groups.split(',')}
    t = panel(a.landscapes, a.molecules, a.pool, a.clari, a.oxtal, groups, a.window)
    t.to_csv(a.out_csv, index=False)
    print(f'{len(t)} landscapes -> {a.out_csv}. Minima within {a.window:g} kJ/mol: median {t.n_window.median():.0f}; '
          f'share in groups {sorted(groups)}: median {t.share_in_groups.median():.2f}; lowest in them: '
          f'{t.lowest_in_groups.mean():.2f}. In our pool: {int(t.ours.eq(True).sum())}; Clari split '
          f'{t.clari.replace("", "none").value_counts().to_dict()}; OXtal train: {int(t.oxtal.sum())}', flush=True)


if __name__ == '__main__':
    main()
