"""Molecule-level leak check, CSD-wide, for the Day molecules whose family is absent from the Clari split or OXtal's
list (CPU, one process, CSD Python API).

For each such molecule: CSD similarity search (Tanimoto >= 0.85 on the CSD fingerprint) from Day's stereo-free SMILES;
a hit counts as the same molecule when every component of its crystal has the Day molecule's stereo-free InChIKey
first block (homomolecular, any Z', special positions included; hydrates and co-crystals excluded). Stereo-free
matching can merge diastereomers (flagged by Day's chirality column). Each counted refcode is looked up in the Clari
manifest, OXtal's ids and PackFlow's train/val lists (any family).

Rerun 2026-12-16: the query is the KEKULIZED SMILES (aromatic queries returned nothing from SimilaritySearch).
usage: python check_unseen_kekule.py   (reads and writes day_census.csv beside this file; writes unseen_molecule_check.csv)
"""
import os
import time

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')
OUT = os.path.dirname(os.path.abspath(__file__))
EXT = 'C:/Users/mikem/Projects/mxt_gfn/external_generators'


def ik14(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    try:
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return None


def kekule(smi):
    m = Chem.MolFromSmiles(smi)
    Chem.Kekulize(m, clearAromaticFlags=True)
    return Chem.MolToSmiles(m, kekuleSmiles=True)


def main():
    from ccdc.molecule import Molecule
    from ccdc.search import SimilaritySearch
    t0 = time.time()
    t = pd.read_csv(os.path.join(OUT, 'day_census.csv'))
    clari = set(pd.read_csv(f'{EXT}/leak_lists/packora/csv_manifests/csd_clari.csv').id.str.upper())
    oxtal = {l.strip().upper() for l in open(f'{EXT}/leak_lists/oxtal_train_ccdc_ids.txt') if l.strip()}
    pf = set()
    for sp in ['train', 'val']:
        pf |= {l.strip().upper() for l in open(f'{EXT}/packflow/data/refcodes/{sp}.txt') if l.strip()}
    todo = t[(t.clari_family == 'absent') | (t.oxtal_family == 'absent')]
    rows = []
    for _, r in todo.iterrows():
        keys = set(str(r.ik14).split(';')) if isinstance(r.ik14, str) else set()
        found, err = [], ''
        if isinstance(r.smiles, str) and keys:
            try:
                hits = SimilaritySearch(Molecule.from_string(kekule(r.smiles), format='smiles'), threshold=0.85).search()
            except Exception as e:  # noqa: BLE001
                hits, err = [], f'search failed: {e}'
            for h in hits:
                try:
                    comps = h.molecule.components
                    ks = {ik14(c.smiles) for c in comps}
                except Exception:
                    continue
                if comps and ks <= keys:
                    found.append(h.identifier.upper())
        else:
            err = 'no SMILES or key'
        found = sorted(set(found))
        rows.append(dict(refcode=r.refcode, csd_same_molecule_refcodes=';'.join(found),
                         n_same_molecule=len(found),
                         other_family=';'.join(f for f in found if f[:6] != r.refcode.upper()),
                         clari_any=';'.join(f for f in found if f in clari),
                         oxtal_any=';'.join(f for f in found if f in oxtal),
                         packflow_any=';'.join(f for f in found if f in pf), note=err))
        print(f'{r.refcode}: {len(found)} same-molecule refcodes; clari {rows[-1]["clari_any"] or "-"}; '
              f'oxtal {rows[-1]["oxtal_any"] or "-"} ({time.time() - t0:.0f} s)', flush=True)
    u = pd.DataFrame(rows)
    u.to_csv(os.path.join(OUT, 'unseen_molecule_check_kekule.csv'), index=False)
    m = u.set_index('refcode')
    t['csd_wide_clari_hits'] = t.refcode.map(m.clari_any).fillna('')
    t['csd_wide_oxtal_hits'] = t.refcode.map(m.oxtal_any).fillna('')
    t['csd_wide_packflow_hits'] = t.refcode.map(m.packflow_any).fillna('')
    t['csd_wide_checked'] = t.refcode.isin(m.index)
    t.to_csv(os.path.join(OUT, 'day_census.csv'), index=False)
    print(f'done {len(u)} molecules in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
