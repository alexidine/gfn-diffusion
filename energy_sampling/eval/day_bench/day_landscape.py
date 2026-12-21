"""One molecule's Day landscape (Taylor, Butler & Day 2025, deposit 10.5258/SOTON/D3094) as a reference source.

A refcode's directory of the FIT+DMA archive holds one or more ``<stem>.csv`` (id, space group, density, FIT+DMA lattice
energy, ...) and ``<stem>.cif`` (one block per structure: asymmetric unit plus symmetry operators). A chiral molecule's
directory splits its structures over ``_all``, ``_racsg`` and ``_sohncke`` files, and ``_all.csv`` can hold the Sohncke
rows only, so ``landscape`` takes the union of ids over every CSV and finds each id's block in whichever CIF holds it.
The deposit's DFT-corrected re-ranking (the Delta-ML archive's ``<refcode>/corrected.csv``: ``corrected_energy_kjmol``,
B86bPBE+XDM level) is joined where it exists; it covers part of some landscapes only.

``main`` writes the reference for ``protocol_refine``: every structure within WINDOW kJ/mol of the lowest energy under
either ranking (FIT+DMA, or corrected where present), as its primitive P1 cell (``primitive``) in ``OUT_DIR/cifs/``,
with ``OUT_DIR/reference.csv`` (both energies, absolute and relative to the landscape's lowest, the space group and
the molecules per conventional and primitive cell) and ``OUT_DIR/conformer.txt`` (Day's own conformer as a
``load_reference`` spec: the rigid molecule of the landscape's lowest FIT+DMA structure). The reference then goes
through ``protocol_refine`` like any sampler's draws, so reference minima and samples share one substitution, one
relaxation and one description (P1 at Z' = Z); which minima count as modes, and their weights, is decided from Day's
energies in ``protocol_report``.

usage (licensed CSD Python API, for the SMILES of the refcode):
    python -m eval.day_bench.day_landscape OUT_DIR REFCODE LANDSCAPE_DIR [--corrected CSV_OR_DELTA_ML_ZIP]
        [--window 10]
"""
import csv
import glob
import io
import os
from collections import Counter

import numpy as np
from ase.io import write

from eval.day_bench.p1_ingest import make_reference, split_molecules


def blocks(cif_path):
    """{structure id: CIF text of its data block}."""
    out, cur, name = {}, [], None
    for line in open(cif_path, encoding='utf-8', errors='replace'):
        if line.startswith('data_'):
            if name:
                out[name] = ''.join(cur)
            name, cur = line[5:].strip(), [line]
        elif name:
            cur.append(line)
    if name:
        out[name] = ''.join(cur)
    return out


def block_to_atoms(text):
    """The full unit cell of one cspy CIF block: the asymmetric unit expanded by its listed operators
    (``_symmetry_equiv_pos_as_xyz``), images within 1e-4 fractional of one another merged. ASE's reader refuses these
    blocks because they name no space-group symbol."""
    from ase import Atoms
    from ase.cell import Cell
    cell, ops, sites, mode = {}, [], [], None
    for line in text.splitlines():
        t = line.strip()
        if t.startswith('_cell_length_') or t.startswith('_cell_angle_'):
            k, v = t.split()[:2]
            cell[k] = float(v)
        elif t == 'loop_':
            mode = 'loop'
        elif t.startswith('_symmetry_equiv_pos_as_xyz'):
            mode = 'ops'
        elif t.startswith('_atom_site_occupancy'):
            mode = 'sites'
        elif t.startswith('_') or not t or t.startswith('#'):
            continue
        elif mode == 'ops':
            ops.append(t.split()[-1])
        elif mode == 'sites':
            f = t.split()
            sites.append((f[1], [float(x) for x in f[2:5]]))

    def affine(op):
        exprs = op.split(',')
        def ev(v):
            x, y, z = v
            return np.array([eval(e, {}, {'x': x, 'y': y, 'z': z}) for e in exprs], dtype=float)
        t = ev((0.0, 0.0, 0.0))
        return np.stack([ev(u) - t for u in np.eye(3)], 1), t

    frac, sym = [], []
    for R, t in (affine(o) for o in ops):
        for el, xyz in sites:
            frac.append((R @ np.array(xyz) + t) % 1.0)
            sym.append(el)
    frac = np.array(frac)
    keep = []
    for i in range(len(frac)):
        d = frac[keep] - frac[i] if keep else np.zeros((0, 3))
        d -= np.round(d)
        if not keep or (np.abs(d).max(1) > 1e-4).all():
            keep.append(i)
    c = Cell.fromcellpar([cell['_cell_length_a'], cell['_cell_length_b'], cell['_cell_length_c'],
                          cell['_cell_angle_alpha'], cell['_cell_angle_beta'], cell['_cell_angle_gamma']])
    return Atoms(symbols=[sym[i] for i in keep], scaled_positions=frac[keep], cell=c, pbc=True)


def day_reference(stem_cif, structure_id, smiles):
    """Day's rigid conformer: the first molecule of one landscape structure's full cell, as a ``p1_ingest`` reference
    (every structure of a landscape carries the same conformer)."""
    return make_reference(split_molecules(block_to_atoms(blocks(stem_cif)[structure_id]))[0], smiles=smiles)


def family_smiles(reader, refcode):
    """SMILES of ``refcode``'s heaviest component, or of the first numbered member of its family when the bare family
    name (Day's directory names, e.g. IMAZOL) is not itself an entry."""
    for code in [refcode] + [f'{refcode}{i:02d}' for i in range(1, 100)]:
        try:
            return reader.entry(code).molecule.heaviest_component.smiles
        except RuntimeError:
            continue
    raise KeyError(f'no CSD entry for {refcode} or its numbered family members')


def usable_smiles(ref):
    """``ref`` with a SMILES that gives exp-6 charges on its own geometry: the CSD one when it does, else the one RDKit
    perceives from the geometry (net charge 0). The CSD drops the charge separation of some N-oxides (PINXAL is
    '[O]N1=CC=NO1', a four-valent neutral N that RDKit refuses), and the exp-6 charges, the generators' inputs and
    the scoring all read this SMILES."""
    import sys
    import torch
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds
    from mxtaltools.analysis.exp6_ff import rdkit_charges
    z, pos = torch.as_tensor(ref.mol.z).long(), torch.as_tensor(ref.mol.pos).double()
    try:
        rdkit_charges(z, pos, 'mmff', smiles=ref.smiles)
        return ref
    except ValueError:
        pass
    pt = Chem.GetPeriodicTable()
    mol = Chem.MolFromXYZBlock('\n'.join([str(len(z)), ''] + [f'{pt.GetElementSymbol(int(a))} {p[0]:.6f} {p[1]:.6f} '
                                                               f'{p[2]:.6f}' for a, p in zip(z.tolist(), pos.tolist())]))
    rdDetermineBonds.DetermineBonds(mol, charge=0)
    smiles = Chem.MolToSmiles(Chem.RemoveHs(mol))
    rdkit_charges(z, pos, 'mmff', smiles=smiles)  # raises if even the perceived one fails
    print(f'load_reference: CSD SMILES {ref.smiles!r} gives no exp-6 charges on this geometry; using the '
          f'geometry-perceived {smiles!r}', file=sys.stderr, flush=True)
    ref.smiles = smiles
    return ref


#: Angstrom: two heavy atoms whose distances from the heavy-atom centroid differ by less than this count as tied for
#: farthest. MXtalTools signs the molecule frame's axes by the farthest heavy atom
#: (``geometry_utils.batch_get_furthest_node_vector``), so under a tie a rebuilt copy can take the other atom and flip
#: axes (Day's CYCHEX and TRIZIN conformers: gap ~1e-6; BENZEN 1.85e-5 and ZZZSAE 1.96e-5 never flip).
FARTHEST_TIE = 5e-6
#: Angstrom: the radial move that breaks such a tie.
FARTHEST_NUDGE = 1e-3


def farthest_gap(z, pos):
    """Largest minus second-largest heavy-atom distance from the heavy-atom centroid (Angstrom); nan below 2 heavy
    atoms."""
    heavy = pos[z > 1]
    if len(heavy) < 2:
        return float('nan')
    d = np.sort(np.linalg.norm(heavy - heavy.mean(0), axis=1))
    return float(d[-1] - d[-2])


def untied(ref, refcode):
    """``ref`` with its farthest heavy atom unique: when the two largest heavy-atom distances from the heavy-atom
    centroid differ by less than ``FARTHEST_TIE``, the lowest-index heavy atom within ``FARTHEST_TIE`` of the largest
    moves radially outward by ``FARTHEST_NUDGE`` (H atoms, bond graph and automorphisms kept; one stderr line with the
    gap before and after). Fewer than 3 heavy atoms: unchanged, with a stderr warning that the pose about the heavy-atom
    axis is undefined. Untied molecules are returned as they are."""
    import sys
    z, pos = np.asarray(ref.mol.z), np.asarray(ref.mol.pos)
    heavy = np.nonzero(z > 1)[0]
    if len(heavy) < 3:
        print(f'load_reference: {refcode} has {len(heavy)} heavy atoms; its farthest heavy atom cannot fix the '
              f'molecule frame, so its pose about the heavy-atom axis is undefined (left unchanged)',
              file=sys.stderr, flush=True)
        return ref
    before = farthest_gap(z, pos)
    if before >= FARTHEST_TIE:
        return ref
    c = pos[heavy].mean(0)
    d = np.linalg.norm(pos[heavy] - c, axis=1)
    k = heavy[np.nonzero(d >= d.max() - FARTHEST_TIE)[0][0]]
    out = pos.copy()
    out[k] = pos[k] + FARTHEST_NUDGE * (pos[k] - c) / np.linalg.norm(pos[k] - c)
    ref.mol.pos = out
    print(f'load_reference: {refcode} farthest heavy atoms tied (gap {before:.2e} A); heavy atom {k} moved '
          f'{FARTHEST_NUDGE:g} A outward (gap {farthest_gap(z, out):.2e} A)', file=sys.stderr, flush=True)
    return ref


def save_reference(ref, path):
    """``ref`` as JSON (exact: Python floats round-trip), for ``load_reference``'s 'saved:<path>' on a machine without
    the CSD."""
    import json
    with open(path, 'w', newline='\n') as fh:
        json.dump(dict(z=[int(v) for v in ref.mol.z], pos=np.asarray(ref.mol.pos, dtype=float).tolist(),
                       nodes=[[int(n), int(d['z'])] for n, d in ref.mol.graph.nodes(data=True)],
                       edges=[[int(i), int(j)] for i, j in ref.mol.graph.edges()],
                       automorphisms=[[[int(k), int(v)] for k, v in a.items()] for a in ref.automorphisms],
                       smiles=ref.smiles), fh)


def saved_reference(path):
    """The reference written by ``save_reference``, as it was: no CSD lookup, tie-breaking or SMILES repair again."""
    import json
    import networkx as nx
    from eval.day_bench.p1_ingest import Molecule, Reference
    d = json.load(open(path))
    g = nx.Graph()
    for n, z in d['nodes']:
        g.add_node(n, z=z)
    g.add_edges_from([tuple(e) for e in d['edges']])
    return Reference(mol=Molecule(z=np.array(d['z']), pos=np.array(d['pos'], dtype=float), graph=g),
                     automorphisms=[{k: v for k, v in a} for a in d['automorphisms']], smiles=d['smiles'])


def csd_reader(conformer):
    """The CSD entry reader ``load_reference`` needs for ``conformer``; None for 'saved:', which needs no CSD."""
    if conformer.startswith('saved:'):
        return None
    from ccdc import io as ccdc_io
    return ccdc_io.EntryReader('CSD')


def load_reference(refcode, conformer, reader):
    """The rigid reference conformer named by ``conformer``: 'csd' (the refcode's deposited molecule) or
    'day:<stem CIF>:<structure id>' (Day's own, ``day_reference``), with its farthest heavy atom made unique
    (``untied``) and a SMILES that gives exp-6 charges (``usable_smiles``); or 'saved:<json>', a reference already
    loaded that way and written by ``save_reference``."""
    if conformer.startswith('saved:'):
        return saved_reference(conformer.split(':', 1)[1])
    from eval.day_bench.csd_roundtrip import p1_cell
    smiles = family_smiles(reader, refcode)
    if conformer == 'csd':
        return usable_smiles(untied(make_reference(split_molecules(p1_cell(refcode, reader)[0])[0], smiles=smiles),
                                    refcode))
    kind, rest = conformer.split(':', 1)  # the CIF path may itself hold a drive colon
    cif, structure_id = rest.rsplit(':', 1)
    assert kind == 'day', f'unknown conformer {conformer!r}'
    return usable_smiles(untied(day_reference(cif, structure_id, smiles), refcode))


#: kJ/mol: a correction whose committee uncertainty is above this is dropped (the structure keeps its FIT+DMA energy
#: only). Over the deposit's 3.9M corrections the median uncertainty is 1.1 and the 99.9th percentile 9.7, but some
#: entries are numerically broken: dunven-QR-2-12063-3 carries -2.0e29 kJ/mol at uncertainty 6.3e29, and the largest
#: uncertainty is 1.9e64. One such entry, taken as the landscape's lowest corrected energy, put every other structure
#: outside the window (dunven and fowbau, 2026-12-15). 3,875 corrections (0.1%) are above 10.
MAX_CORRECTION_UNCERTAINTY = 10.0


def usable_correction(row):
    """A corrected.csv row whose energy and committee uncertainty are finite and the uncertainty at most
    ``MAX_CORRECTION_UNCERTAINTY``."""
    try:
        e, u = float(row['corrected_energy_kjmol']), float(row['uncertainty'])
    except (KeyError, TypeError, ValueError):
        return False
    return bool(np.isfinite(e) and np.isfinite(u) and u <= MAX_CORRECTION_UNCERTAINTY)


def landscape(landscape_dir, corrected=None, refcode=None):
    """{id: row} over the union of every CSV in ``landscape_dir``: ``sg``, ``fitdma`` (kJ/mol), ``cif`` (the CIF holding
    its block) and, when ``corrected`` (a ``corrected.csv``, or the Delta-ML zip read at ``<refcode>/corrected.csv``)
    has the id, ``corrected`` (kJ/mol); ``fitdma_rel`` and ``corrected_rel`` are relative to the lowest of each, and
    ``corrected`` and ``corrected_rel`` are None for an id the correction does not cover."""
    rows = {}
    for path in sorted(glob.glob(os.path.join(landscape_dir, '*.csv'))):
        for r in csv.DictReader(open(path)):
            rows.setdefault(r['id'], dict(id=r['id'], sg=int(r['spacegroup']), fitdma=float(r['energy'])))
    where = {}
    for path in sorted(glob.glob(os.path.join(landscape_dir, '*.cif'))):
        for line in open(path, encoding='utf-8', errors='replace'):
            if line.startswith('data_'):
                where.setdefault(line[5:].strip(), path)
    missing = [i for i in rows if i not in where]
    assert not missing, f'{len(missing)} ids have no CIF block, e.g. {missing[:3]}'
    corr = {}
    if corrected:
        if corrected.endswith('.zip'):
            import zipfile
            with zipfile.ZipFile(corrected) as z:
                name = [n for n in z.namelist() if n.endswith(f'/{refcode}/corrected.csv')]
                text = z.read(name[0]).decode() if name else ''
        else:
            text = open(corrected).read()
        corr = {r['structure']: float(r['corrected_energy_kjmol']) for r in csv.DictReader(io.StringIO(text))
                if usable_correction(r)}
    f0 = min(r['fitdma'] for r in rows.values())
    c0 = min((corr[i] for i in rows if i in corr), default=None)
    for i, r in rows.items():
        r.update(cif=where[i], fitdma_rel=r['fitdma'] - f0, corrected=corr.get(i),
                 corrected_rel=corr[i] - c0 if i in corr else None)
    return rows


def primitive(atoms, symprec=1e-3):
    """The primitive P1 cell of a full conventional cell (``block_to_atoms``), by spglib; the cell itself when spglib
    finds no smaller one or the reduction does not divide the atom count."""
    import spglib
    from ase import Atoms
    cell = (np.asarray(atoms.cell), atoms.get_scaled_positions(), atoms.get_atomic_numbers())
    out = spglib.standardize_cell(cell, to_primitive=True, no_idealize=True, symprec=symprec)
    if out is None or len(out[2]) >= len(atoms) or len(atoms) % len(out[2]):
        return atoms
    lattice, frac, numbers = out
    return Atoms(numbers=numbers, scaled_positions=frac, cell=lattice, pbc=True)


def day_conformer_spec(rows):
    """'day:<stem CIF>:<structure id>' of the lowest FIT+DMA structure of ``landscape`` rows."""
    lowest = min(rows.values(), key=lambda r: r['fitdma'])
    return f'day:{lowest["cif"]}:{lowest["id"]}'


def in_window(r, window):
    """Within ``window`` kJ/mol of the lowest under FIT+DMA, or under the correction where the row has one."""
    return r['fitdma_rel'] <= window or (r['corrected_rel'] is not None and r['corrected_rel'] <= window)


def select(rows, window, groups=None):
    """The reference structures, lowest FIT+DMA first: in the window (energies relative to the whole landscape's
    lowest), and in one of ``groups`` (Day's space-group label) when given."""
    keep = [r for r in rows.values() if in_window(r, window) and (groups is None or r['sg'] in groups)]
    return sorted(keep, key=lambda r: r['fitdma'])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('out_dir')
    ap.add_argument('refcode')
    ap.add_argument('landscape_dir')
    ap.add_argument('--corrected', default=None)
    ap.add_argument('--window', type=float, default=10.0)
    ap.add_argument('--groups', default=None,
                    help="only Day's minima in these space groups (comma-separated), for a sampler that covers no more")
    a = ap.parse_args()
    from ccdc import io as ccdc_io
    reader = ccdc_io.EntryReader('CSD')
    rows = landscape(a.landscape_dir, a.corrected, a.refcode.lower())
    spec = day_conformer_spec(rows)
    ref = load_reference(a.refcode.upper(), spec, reader)
    n_at = len(ref.mol.z)
    groups = None if a.groups is None else {int(g) for g in a.groups.split(',')}
    chosen = select(rows, a.window, groups)
    n_corr = sum(r['corrected'] is not None for r in rows.values())
    print(f'{a.refcode}: {len(rows)} structures in the landscape ({n_corr} with a corrected energy); {len(chosen)} '
          f'within {a.window:g} kJ/mol of the lowest under either ranking'
          + ('' if groups is None else f' and in groups {sorted(groups)}'), flush=True)
    raw = os.path.join(a.out_dir, 'cifs')
    os.makedirs(raw, exist_ok=True)
    texts, out = {}, []
    for r in chosen:
        if r['cif'] not in texts:
            texts[r['cif']] = blocks(r['cif'])
        conv = block_to_atoms(texts[r['cif']][r['id']])
        prim = primitive(conv)
        assert len(conv) % n_at == 0 and len(prim) % n_at == 0, f'{r["id"]}: atoms not a whole number of molecules'
        write(os.path.join(raw, f'{r["id"]}.cif'), prim, format='cif')
        out.append(dict(file=f'{r["id"]}.extxyz', id=r['id'], day_sg=r['sg'], z_conv=len(conv) // n_at,
                        z_prim=len(prim) // n_at, fitdma=r['fitdma'], fitdma_rel=r['fitdma_rel'],
                        corrected='' if r['corrected'] is None else r['corrected'],
                        corrected_rel='' if r['corrected_rel'] is None else r['corrected_rel'], cif=r['cif']))
    with open(os.path.join(a.out_dir, 'reference.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    with open(os.path.join(a.out_dir, 'conformer.txt'), 'w') as fh:
        fh.write(spec + '\n')
    print(f'wrote {len(out)} primitive cells to {raw}; molecules per primitive cell '
          f'{dict(sorted(Counter(r["z_prim"] for r in out).items()))}; conformer {spec}', flush=True)


if __name__ == '__main__':
    main()
