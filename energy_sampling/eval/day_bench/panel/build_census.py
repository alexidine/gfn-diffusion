"""Census of Day's 1,017 landscape molecules for benchmark panel design (CPU only, one process).

Matching rule: a Day landscape directory is named by a CSD refcode family (first six letters, lower case). A
generator's list "holds" a Day molecule at family level when any listed refcode's first six letters equal the family.
A second, molecule-level check maps the Day molecule's stereo-free InChIKey first block (ik14, both Day spellings from
day_keys.csv) to every refcode in the local CSD crystal table csd_fd_v5 (Z' <= 1, single component, no special
positions) carrying the same skeleton, and asks whether any of those refcodes (any family) is in the list.

Experimental forms: CSD API refcode-family search (prefix of the six letters); a member counts when it has 3D
coordinates, one component, Z' <= 1 and its heaviest component's ik14 matches the Day molecule.

usage: python build_census.py OUT_DIR
"""
import glob
import os
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

D = 'D:/crystal_datasets'
LAND = f'{D}/day1000_fitdma/FIT-DMA_Landscapes'
DML = f'{D}/day1000_deltaml/Delta-ML_Corr_Landscapes'
EXT = 'C:/Users/mikem/Projects/mxt_gfn/external_generators'
OURS4 = {2, 14, 19, 61}
PILOT = ['dihixl', 'dunven', 'fowbau', 'lijfug', 'mexcup', 'xdhurc']
WIN = 8.0
REF_WIN = 10.0
SPLIT_RANK = {'train': 3, 'val': 2, 'test': 1}


def ik14(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    try:
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return None


def fam_split(pairs):
    out = {}
    for i, s in pairs:
        f = str(i)[:6].upper()
        if SPLIT_RANK.get(s, 0) > SPLIT_RANK.get(out.get(f), 0):
            out[f] = s
    return out


def landscape_stats(fam):
    csvs = glob.glob(os.path.join(LAND, fam, '*.csv'))
    t = pd.concat([pd.read_csv(f, usecols=['id', 'spacegroup', 'energy']) for f in csvs]).drop_duplicates('id')
    rel = t.energy - t.energy.min()
    w = t[rel <= WIN]
    r = dict(n_minima=len(t), n_sg_landscape=t.spacegroup.nunique(), n_win8=len(w),
             n_win8_our4=int(w.spacegroup.isin(OURS4).sum()), n_sg_win8=w.spacegroup.nunique(),
             lowest_sg=int(t.spacegroup.iloc[int(np.argmin(t.energy.values))]))
    r['share_win8_our4'] = round(r['n_win8_our4'] / max(r['n_win8'], 1), 3)
    fit10 = set(t.id[rel <= REF_WIN])
    fit8 = set(w.id)
    p = os.path.join(DML, fam, 'corrected.csv')
    if os.path.exists(p):
        c = pd.read_csv(p, usecols=['structure', 'corrected_energy_kjmol'])
        crel = c.corrected_energy_kjmol - c.corrected_energy_kjmol.min()
        d10 = set(c.structure[crel <= REF_WIN])
        d8 = set(c.structure[crel <= WIN])
        r.update(deltaml=True, n_ref10_union=len(fit10 | d10), n_win8_consensus=len(fit8 & d8))
    else:
        r.update(deltaml=False, n_ref10_union=len(fit10), n_win8_consensus=np.nan)
    return r, set(t.spacegroup.unique())


def exp_forms(fam, keys):
    from ccdc.search import TextNumericSearch
    s = TextNumericSearch()
    s.add_identifier(fam.upper(), mode='start')
    good, other = [], []
    for h in s.search():
        if len(h.identifier) < 6 or h.identifier[:6] != fam.upper():
            continue
        try:
            e, c = h.entry, h.crystal
            ok3d = e.has_3d_structure
            ncomp = len(h.molecule.components)
            zp = c.z_prime
            sg = c.spacegroup_number_and_setting[0]
            k = ik14(h.molecule.heaviest_component.smiles)
        except Exception:
            other.append(h.identifier)
            continue
        if ok3d and ncomp == 1 and zp is not None and zp <= 1 and (not keys or k in keys):
            good.append((h.identifier, sg, zp))
        else:
            other.append(h.identifier)
    return good, other


def main():
    out = sys.argv[1]
    t0 = time.time()
    mols = pd.read_csv(f'{D}/paper_review_nov02/data/day_molecules.csv.gz').set_index('refcode')
    dk = pd.read_csv(f'{D}/paper_review_nov02/pool/day_keys.csv', keep_default_na=False).set_index('refcode')
    chiral = set(open(f'{LAND}/chiral.txt').read().split())
    nonchiral = set(open(f'{LAND}/non-chiral.txt').read().split())
    nnp_train = set(open(f'{DML}/training.txt').read().split())
    nnp_extra = set(open(f'{DML}/extrapolated.txt').read().split())

    # generator lists
    clari = pd.read_csv(f'{EXT}/leak_lists/packora/csv_manifests/csd_clari.csv')
    clari_fam = fam_split(clari.itertuples(index=False))
    clari_ids = set(clari.id.str.upper())
    oxtal_ids = {l.strip().upper() for l in open(f'{EXT}/leak_lists/oxtal_train_ccdc_ids.txt') if l.strip()}
    oxtal_fam = {i[:6] for i in oxtal_ids}
    pf = {}
    for sp in ['train', 'val', 'test', 'blind_test']:
        pf[sp] = {l.strip().upper() for l in open(f'{EXT}/packflow/data/refcodes/{sp}.txt') if l.strip()}
    pf_pairs = [(i, sp if sp != 'blind_test' else 'test') for sp, ids in pf.items() for i in ids]
    pf_fam = fam_split(pf_pairs)
    pf_trainval_ids = pf['train'] | pf['val']

    # ours: training pool v1 (Day excluded by construction) and pool8 (the molecules trained on)
    pool_ik = set(pd.read_csv(f'{D}/paper_review_nov02/pool/pool_v1.csv.gz', usecols=['ik14']).ik14)
    p8 = pd.read_csv(f'{D}/conditional/pool8_nov09/mols/pool8_mols.tsv', sep='\t', usecols=['key', 'split'])
    p8_ik = set(p8.key.str.split('-').str[0])
    print(f'lists loaded {time.time() - t0:.0f} s', flush=True)

    # molecule-level map: skeleton -> CSD refcodes (csd_fd_v5 manifest rows that were kept)
    import torch
    fd = torch.load(f'{D}/csd_fd_v5/data.pt', weights_only=True, mmap=True)
    day_keys = {}
    for fam, r in dk.iterrows():
        for k in (r.ik14_perceived, r.ik14_csd):
            if k:
                day_keys.setdefault(k, set()).add(fam)
    allowed = set('CNOFcno[]()=#@/\\+-H0123456789%.')
    sk_refs = {}
    n_parsed = 0
    for ident, smi in zip(fd['identifier'], fd['columns']['smiles']):
        if not isinstance(smi, str) or not set(smi) <= allowed or smi.count('C') + smi.count('c') > 20:
            continue
        n_parsed += 1
        k = ik14(smi)
        if k in day_keys:
            sk_refs.setdefault(k, set()).add(ident.upper())
    del fd
    print(f'csd_fd_v5 skeleton map: parsed {n_parsed}, Day skeletons hit {len(sk_refs)} ({time.time() - t0:.0f} s)',
          flush=True)

    rows, day_sgs = [], set()
    fams = sorted(os.path.basename(p.rstrip('/\\')) for p in glob.glob(os.path.join(LAND, '*', '')))
    for i, fam in enumerate(fams):
        ls, sgs = landscape_stats(fam)
        day_sgs |= sgs
        m = mols.loc[fam] if fam in mols.index and not pd.isna(mols.loc[fam].n_heavy) else None
        keys = set()
        if fam in dk.index:
            keys = {k for k in (dk.loc[fam].ik14_perceived, dk.loc[fam].ik14_csd) if k}
        good, other = exp_forms(fam, keys)
        sg_counts = Counter(g[1] for g in good)
        mol_refs = set().union(*[sk_refs.get(k, set()) for k in keys]) if keys else set()
        other_fam_refs = {r for r in mol_refs if r[:6] != fam.upper()}
        els = '' if m is None else ''.join(e for e in ['C', 'H', 'N', 'O', 'F'] if m[f'n_{e}'] > 0)
        r = dict(
            refcode=fam, in_pilot=fam in PILOT,
            n_heavy=None if m is None else int(m.n_heavy), n_atoms=None if m is None else int(m.n_atoms),
            elements=els, mw=None if m is None else round(float(m.mw), 2),
            smiles=None if m is None else m.key, ik14=';'.join(sorted(keys)),
            chirality='chiral' if fam in chiral else ('non-chiral' if fam in nonchiral else 'unlisted'),
            **ls,
            exp_refcodes=';'.join(g[0] for g in good),
            exp_sgs=';'.join(str(s) for s, _ in sg_counts.most_common()),
            exp_sg_primary=sg_counts.most_common(1)[0][0] if good else None,
            exp_zprime_min=min(g[2] for g in good) if good else None,
            n_exp_sgs=len(sg_counts),
            exp_other_family_members=len(other),
            day_rank_of_expt='not available locally',
            nnp_list='training' if fam in nnp_train else ('extrapolated' if fam in nnp_extra else 'none'),
            clari_family=clari_fam.get(fam.upper(), 'absent'),
            oxtal_family='train' if fam.upper() in oxtal_fam else 'absent',
            packflow_family=pf_fam.get(fam.upper(), 'absent'),
            n_csd_skeleton_refcodes=len(mol_refs), n_other_family_skeleton_refcodes=len(other_fam_refs),
            clari_skeleton_other_family=len(other_fam_refs & clari_ids),
            oxtal_skeleton_other_family=len(other_fam_refs & oxtal_ids),
            packflow_skeleton_other_family=len(other_fam_refs & pf_trainval_ids),
            sala='unknown', molcrystalflow='unknown',
            ours_pool_v1=bool(keys & pool_ik), ours_pool8=bool(keys & p8_ik),
        )
        rows.append(r)
        if i % 100 == 0:
            print(f'{i} / {len(fams)} {time.time() - t0:.0f} s', flush=True)
    t = pd.DataFrame(rows)
    day26 = sorted(day_sgs)
    t['exp_sg_any_in_day26'] = t.exp_sgs.apply(lambda s: any(int(x) in day_sgs for x in s.split(';')) if s else None)
    t['exp_sg_primary_in_day26'] = t.exp_sg_primary.apply(lambda s: None if pd.isna(s) else int(s) in day_sgs)
    t['exp_sg_any_in_our4'] = t.exp_sgs.apply(lambda s: any(int(x) in OURS4 for x in s.split(';')) if s else None)
    t['exp_sg_primary_in_our4'] = t.exp_sg_primary.apply(lambda s: None if pd.isna(s) else int(s) in OURS4)
    t['lowest_sg_in_our4'] = t.lowest_sg.isin(OURS4)
    t.to_csv(os.path.join(out, 'day_census.csv'), index=False)
    print(f'Day space groups ({len(day26)}): {day26}')
    print(f'wrote {len(t)} rows in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
