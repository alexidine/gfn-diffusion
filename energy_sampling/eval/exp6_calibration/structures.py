"""Real crystal structures as seed rows for the exp-6 calibration's searches: CSD experimental forms and the Day
group's predicted minima (Taylor, Butler & Day 2025; FIT+DMA and Delta-ML deposits under D:/crystal_datasets).

Both sources go through ``eval.day_bench.p1_ingest.ingest`` with the structure's own first molecule as the rigid
reference: the full cell is split into molecules, each is fitted with that molecule, and spglib finds the Z' = 1
description in MXtalTools' setting of the source's space group, rebuilt and checked atom by atom (``residual_max``).
A CSD entry's hydrogens are first moved to the CSD's neutron-normalised X-H lengths (``panel.normalise_h``); a Day
structure's are kept as deposited.

``write_seed_set`` writes the molecule a search reads (``<name>_mol.pt``, as ``panel.rdkit_mol`` makes one, here from
the row's own molecule) and returns the row with identifier ``name``, so it matches the search's (molecule, space
group, Z') key. The search puts a seed's cell parameters and handedness on its own copy of that molecule
(``stream_search._seed_starts``); ``__main__`` checks exactly that path against the source cell.

usage (CPU, licensed CSD Python API):
    CUDA_VISIBLE_DEVICES=-1 python -m eval.exp6_calibration.structures [OUT_DIR] [--stems a,b,c] [--count N]
"""
import csv
import glob
import io
import itertools
import os

import numpy as np
import torch

from eval.exp6_calibration.common import SGS

FITDMA = 'D:/crystal_datasets/day1000_fitdma/FIT-DMA_Landscapes'
DELTAML = 'D:/crystal_datasets/day1000_deltaml/Delta-ML_Corr_Landscapes'
MAX_R_FACTOR = 10.0  # %
OUT = 'D:/crystal_datasets/exp6_known_crystals_nov30'


def _ingest(atoms, smiles, identifier, sg):
    """(row, ingest result) of a full cell in space group ``sg`` at Z' = 1, its first molecule the rigid reference;
    (None, result) when the ingest fails or finds another group or Z'."""
    from eval.day_bench.p1_ingest import ingest, make_reference, split_molecules
    ref = make_reference(split_molecules(atoms)[0], smiles=smiles)
    r = ingest(atoms, ref, identifier=identifier, prefer_sg=sg)
    if not r.ok or r.sg != sg or abs(float(r.z_prime) - 1.0) > 1e-6:
        return None, r
    return r.crystal, r


def csd_atoms(entry):
    """The full cell of a CSD entry (ASE), hydrogens at the CSD's normalised X-H lengths."""
    from ase.io import read
    from eval.exp6_recall.panel import normalise_h
    return normalise_h(read(io.StringIO(entry.crystal.to_string('cif')), format='cif'))


def _csd_refusal(e):
    """Why an entry is not usable, or None."""
    if not e.has_3d_structure:
        return 'no 3D coordinates'
    if e.has_disorder:
        return 'disorder'
    m = e.molecule
    if len(m.components) != 1:
        return f'{len(m.components)} components'
    if not m.all_atoms_have_sites:
        return 'atoms without sites'
    m2 = m.copy()
    m2.add_hydrogens(mode='missing')
    if len(m2.atoms) != len(m.atoms):
        return 'hydrogens missing'
    if abs(float(e.crystal.z_prime) - 1.0) > 1e-6:
        return f"Z' {e.crystal.z_prime}"
    sg = e.crystal.spacegroup_number_and_setting[0]
    if sg not in SGS:
        return f'space group {sg} not searched'
    if e.r_factor is not None and e.r_factor > MAX_R_FACTOR:
        return f'R {e.r_factor:.1f}%'
    return None


def csd_experimental(stem, reader=None, verbose=False):
    """(row, info) for the first member of ``stem``'s CSD refcode family (STEM, STEM01, ... STEM99) with 3D
    coordinates, no disorder, one molecular component with every hydrogen placed, Z' = 1, a space group in
    ``common.SGS`` and R <= MAX_R_FACTOR % where reported, whose ingest succeeds in that group at Z' = 1; None when no
    member qualifies. ``info``: refcode, sg, Z, R-factor (%, or None), ingest residual (A), smiles, and the members
    skipped with their reason."""
    from ccdc import io as ccdc_io
    reader = reader or ccdc_io.EntryReader('CSD')
    stem = stem.upper()
    skipped = []
    for code in [stem] + [f'{stem}{i:02d}' for i in range(1, 100)]:
        try:
            e = reader.entry(code)
        except RuntimeError:
            continue
        why = _csd_refusal(e)
        if why is None:
            sg = int(e.crystal.spacegroup_number_and_setting[0])
            row, r = _ingest(csd_atoms(e), e.molecule.smiles, code, sg)
            if row is not None:
                return row, dict(refcode=code, sg=sg, z=int(e.crystal.z_value), r_factor=e.r_factor,
                                 residual_A=r.residual_max, smiles=e.molecule.smiles, skipped=skipped)
            why = f'ingest: ok={r.ok} sg={r.sg} zp={r.z_prime} ({r.reason})'
        skipped.append((code, why))
        if verbose:
            print(f'{code}: {why}', flush=True)
    return None


def _day_ids(stem):
    """{structure id: (Day space group, FIT+DMA energy kJ/mol)} over every CSV of the stem's FIT+DMA folder."""
    out = {}
    for path in sorted(glob.glob(os.path.join(FITDMA, stem, '*.csv'))):
        for r in csv.DictReader(open(path)):
            out.setdefault(r['id'], (int(r['spacegroup']), float(r['energy'])))
    return out


def _day_blocks(stem, ids):
    """{structure id: CIF block text} for ``ids`` only, read line by line from the stem's CIFs."""
    want, out = set(ids), {}
    for path in sorted(glob.glob(os.path.join(FITDMA, stem, '*.cif'))):
        name, cur = None, None
        with open(path, encoding='utf-8', errors='replace') as fh:
            for line in fh:
                if line.startswith('data_'):
                    if cur is not None:
                        out[name] = ''.join(cur)
                    name = line[5:].strip()
                    cur = [line] if name in want and name not in out else None
                elif cur is not None:
                    cur.append(line)
        if cur is not None:
            out[name] = ''.join(cur)
        if want <= set(out):
            break
    return out


def day_structures(stem, max_above_kj=8.0, smiles=None, return_atoms=False):
    """[(structure id, row, FIT+DMA energy, corrected energy)] (kJ/mol per molecule) for ``stem``'s Day structures
    whose Delta-ML corrected energy is within ``max_above_kj`` of the lowest corrected energy of the landscape (ids the
    correction does not cover are left out), each ingested at Z' = 1 in Day's space group; lowest corrected first.
    A structure the ingest does not reproduce in that group at Z' = 1 is dropped with a printed reason. With
    ``return_atoms`` each tuple also carries the structure's full cell (ASE)."""
    if smiles is None:  # the bond orders exp-6's MMFF charges use; perceived from the geometry when not found
        try:
            from ccdc import io as ccdc_io
            from eval.day_bench.day_landscape import family_smiles
            smiles = family_smiles(ccdc_io.EntryReader('CSD'), stem.upper())
        except (ImportError, KeyError):
            smiles = None
    ids = _day_ids(stem)
    corr = {r['structure']: float(r['corrected_energy_kjmol'])
            for r in csv.DictReader(open(os.path.join(DELTAML, stem, 'corrected.csv')))}
    covered = {i: c for i, c in corr.items() if i in ids}
    c0 = min(covered.values())
    chosen = sorted((i for i, c in covered.items() if c - c0 <= max_above_kj), key=covered.get)
    from eval.day_bench.day_landscape import block_to_atoms
    blocks = _day_blocks(stem, chosen)
    out = []
    for i in chosen:
        sg, fit = ids[i]
        atoms = block_to_atoms(blocks[i])
        row, r = _ingest(atoms, smiles, i, sg)
        if row is None:
            print(f'{i}: dropped, ingest ok={r.ok} sg={r.sg} zp={r.z_prime} ({r.reason})', flush=True)
            continue
        out.append((i, row, fit, covered[i]) + ((atoms,) if return_atoms else ()))
    return out


def write_seed_set(name, row, out_dir):
    """Save ``<out_dir>/<name>_mol.pt`` ([MolData] from the row's own rigid molecule, identifier ``name``, as
    ``panel.rdkit_mol`` makes one) and return a clean copy of the row with identifier ``name``: a seed for a search
    whose cfg:mol_path is that file. Refuses to overwrite a molecule file that holds another geometry."""
    from mxtaltools.dataset_utils.data_classes import MolData
    from eval.exp6_recall.mirror_test import clean
    seed = clean(row)
    seed.identifier = name
    pos = row.pos.detach().float().clone()
    mol = MolData(z=row.z.detach().long().clone(), pos=pos, x=torch.zeros(len(row.z), 1),
                  smiles=getattr(row, 'smiles', None), identifier=name,
                  radius=(pos.double() - pos.double().mean(0)).norm(dim=1).max().float(), do_mol_analysis=True)
    path = os.path.join(out_dir, f'{name}_mol.pt')
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(path):
        old = torch.load(path, weights_only=False)[0]
        same = old.z.shape == mol.z.shape and bool((old.z == mol.z).all()) and torch.allclose(old.pos, mol.pos)
        if not same:
            raise FileExistsError(f'{path} holds another molecule')
    else:
        torch.save([mol], path)
    return seed


###############################################################################
# self-check
###############################################################################

def contacts(pos, mol, lattice, k=30):
    """The ``k`` shortest distances (A) from molecule 0's atoms to atoms of other molecules or of molecule 0's
    periodic images, ascending. ``pos`` [n, 3] Cartesian, ``mol`` [n] molecule labels, ``lattice`` [3, 3] rows a, b, c.
    For Z' = 1 every molecule is equivalent, so element 0 is the crystal's shortest intermolecular contact."""
    pos, lattice = np.asarray(pos, float), np.asarray(lattice, float)
    mol = np.asarray(mol)
    p0 = pos[mol == mol[0]]
    d = []
    for s in itertools.product((-2, -1, 0, 1, 2), repeat=3):
        q = pos + np.asarray(s, float) @ lattice
        dd = np.linalg.norm(p0[:, None] - q[None], axis=-1)
        if s == (0, 0, 0):
            dd[:, mol == mol[0]] = np.inf
        d.append(dd.ravel())
    return np.sort(np.concatenate(d))[:k]


def source_contacts(atoms, k=30):
    """``contacts`` of an ASE full cell, molecules as ``p1_ingest.split_molecules`` finds them (unwrapped)."""
    from eval.day_bench.p1_ingest import split_molecules
    mols = split_molecules(atoms)
    pos = np.concatenate([m.pos for m in mols])
    lab = np.concatenate([np.full(len(m.z), j) for j, m in enumerate(mols)])
    return contacts(pos, lab, np.asarray(atoms.cell), k), atoms.get_volume() / len(mols)


def row_contacts(r, k=30):
    """``contacts`` of a Z' = 1 crystal row built from its own parameters, and its volume per molecule (A^3)."""
    from mxtaltools.dataset_utils.utils import collate_data_list
    b = collate_data_list([r.clone()])
    b.pose_aunit()
    b.build_unit_cell()
    n_mol = int(b.sym_mult[0])
    T = b.T_fc[0].double().numpy()  # columns a, b, c
    lab = np.repeat(np.arange(n_mol), len(r.z))
    return contacts(b.unit_cell_pos.double().numpy(), lab, T.T, k), abs(np.linalg.det(T)) / n_mol


def search_built(seed, mol_path):
    """The crystal a stream search builds from ``seed`` with its molecule read from ``mol_path``: a template made as
    ``crystal_search.utils`` makes one, then ``stream_search._seed_starts`` on a one-row seeds file."""
    import tempfile
    from mxtaltools.crystal_search.stream_search import _seed_starts
    from mxtaltools.dataset_utils.data_classes import MolCrystalData
    mol = torch.load(mol_path, weights_only=False)[0]
    ones3, ones1 = torch.ones(3), torch.ones(1)
    tmpl = MolCrystalData(molecule=mol.clone(), sg_ind=int(seed.sg_ind), aunit_handedness=ones1, cell_lengths=ones3,
                          cell_angles=ones3, aunit_centroid=ones3, aunit_orientation=ones3, skip_box_analysis=True,
                          max_z_prime=1, z_prime=1, do_box_analysis=True)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'seeds.pt')
        torch.save([seed], path)
        out = _seed_starts(path, [tmpl], 'cpu', done=set())
    assert len(out) == 1, f'{len(out)} seed starts from one seed'
    return out[0][1]


def check(name, seed, atoms, out_dir):
    """Rebuild checks of one seed against its source cell: contacts and volume per molecule of the source, of the
    row rebuilt from its parameters (``common.rows_at``) and of the search's own build (``search_built``)."""
    from mxtaltools.crystal_search.minima import row_key
    from eval.exp6_calibration import common as C
    src, v_src = source_contacts(atoms)
    p = seed.full_cell_parameters().reshape(1, -1)
    rebuilt = C.rows_at(C.template(seed), p, [float(seed.aunit_handedness.reshape(-1)[0])])[0]
    built = search_built(seed, os.path.join(out_dir, f'{name}_mol.pt'))
    reb, v_reb = row_contacts(rebuilt)
    srch, v_srch = row_contacts(built)
    mol = torch.load(os.path.join(out_dir, f'{name}_mol.pt'), weights_only=False)[0]
    return dict(contact_cif=float(src[0]), contact_rebuilt=C.shortest_contact(rebuilt),
                contact_search=C.shortest_contact(built), dmax_rebuilt=float(np.abs(reb - src).max()),
                dmax_search=float(np.abs(srch - src).max()), vol_cif=v_src, vol_rebuilt=v_reb, vol_search=v_srch,
                key_match=row_key(seed) == (str(mol.identifier), int(seed.sg_ind), 1) == row_key(built),
                built=built)


def exp6_energies(rows):
    """FIT exp-6 + MMFF charges (kJ/mol per molecule) of rows at their own parameters."""
    from mxtaltools.crystal_search.minima import StageEnergy
    from eval.exp6_calibration.common import EXP6_FIT
    x = torch.stack([r.full_cell_parameters().reshape(-1) for r in rows]).float()
    se = StageEnergy(rows, 'exp6', 1.0, exp6_kwargs=dict(EXP6_FIT), device='cpu', chunk=8)
    return se.f(x, torch.arange(len(rows))).tolist()


def main():
    import argparse
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument('out_dir', nargs='?', default=OUT)
    ap.add_argument('--stems', default=None)
    ap.add_argument('--count', type=int, default=3, help='Day stems (first folders of FIT-DMA_Landscapes)')
    ap.add_argument('--per_stem', type=int, default=2, help='Day structures checked per stem (lowest corrected)')
    ap.add_argument('--window', type=float, default=8.0)
    a = ap.parse_args()
    torch.set_num_threads(4)
    from ccdc import io as ccdc_io
    reader = ccdc_io.EntryReader('CSD')
    stems = a.stems.split(',') if a.stems else sorted(os.listdir(FITDMA))[:a.count]
    table = []
    for stem in stems:
        t0 = time.time()
        got = csd_experimental(stem, reader)
        smiles = None
        if got is None:
            print(f'{stem}: no CSD entry qualifies', flush=True)
        else:
            row, info = got
            smiles = info['smiles']
            name = f'{stem}_csd'
            seed = write_seed_set(name, row, a.out_dir)
            torch.save([seed], os.path.join(a.out_dir, f'{name}_seeds.pt'))
            res = check(name, seed, csd_atoms(reader.entry(info['refcode'])), a.out_dir)
            table.append(dict(stem=stem, source=f"CSD {info['refcode']}", sg=info['sg'], day_kj=None, **res))
            print(f"{stem}: {info['refcode']} sg {info['sg']} Z {info['z']} R {info['r_factor']} residual "
                  f"{info['residual_A']:.3f} A; skipped {info['skipped']}", flush=True)
        day = day_structures(stem, a.window, smiles=smiles, return_atoms=True)
        print(f'{stem}: {len(day)} Day structures within {a.window:g} kJ/mol (corrected); {time.time() - t0:.0f} s',
              flush=True)
        for sid, row, fit, corr, atoms in day[:a.per_stem]:
            name = f'{stem}_day_{sid}'
            seed = write_seed_set(name, row, a.out_dir)
            torch.save([seed], os.path.join(a.out_dir, f'{name}_seeds.pt'))
            res = check(name, seed, atoms, a.out_dir)
            table.append(dict(stem=stem, source=f'Day {sid}', sg=int(row.sg_ind), day_kj=(fit, corr), **res))
    e = exp6_energies([t['built'] for t in table])
    print('\nSeeds as the stream search builds them (its molecule file + the seed\'s parameters) against the source cell.'
          '\nContacts: shortest intermolecular atom distance (A) in the CIF (CSD: hydrogens normalised), the row rebuilt '
          'by common.rows_at, and the search\'s build; dmax: largest change (A) among the 30 shortest intermolecular '
          'distances of one molecule, CIF vs search build; V: volume per molecule (A^3), CIF / search build. exp-6: FIT '
          '+ MMFF charges, kJ/mol per molecule, at the seed; Day: FIT+DMA / Delta-ML corrected (kJ/mol). key: row_key '
          'of seed and search build equal (molecule file identifier, sg, 1).')
    print(f"{'stem':8s} {'source':30s} {'sg':>3s} {'cif':>6s} {'rebuilt':>7s} {'search':>6s} {'dmax':>6s} "
          f"{'V cif':>7s} {'V srch':>7s} {'exp-6':>8s} {'Day FIT+DMA / corr':>19s} {'key':>4s}")
    for t, ei in zip(table, e):
        dk = '' if t['day_kj'] is None else f"{t['day_kj'][0]:.1f} / {t['day_kj'][1]:.1f}"
        print(f"{t['stem']:8s} {t['source']:30s} {t['sg']:3d} {t['contact_cif']:6.3f} {t['contact_rebuilt']:7.3f} "
              f"{t['contact_search']:6.3f} {t['dmax_search']:6.3f} {t['vol_cif']:7.1f} {t['vol_search']:7.1f} "
              f"{ei:8.1f} {dk:>19s} {str(t['key_match']):>4s}")


if __name__ == '__main__':
    main()
