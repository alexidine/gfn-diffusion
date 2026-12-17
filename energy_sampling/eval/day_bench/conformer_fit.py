"""Day's rigid conformer placed onto a generator's heavy-atom crystal: the adapter for generators that emit heavy atoms
only, in their own conformer (SALA, PackFlow; later OXtal once a cell is extracted).

A sample is a P1 cell of heavy atoms (``ase.io.read`` expands a CIF's symmetry operators). Its molecules are the
connected components of the heavy-atom bond graph under the minimum image (bond: distance below a scale times the
covalent radii sum), each rejoined whole. The scale steps down ``BOND_SCALES`` until every component has Day's heavy-atom
count: a severe intermolecular contact (two molecules about 1.5 A apart) otherwise joins two molecules into one.
Each component is matched to Day's heavy-atom graph (built at ``BOND_SCALES[0]``) by element-preserving isomorphism,
the component's own graph stepping down ``BOND_SCALES`` until one matches (a compressed cross-ring distance, as in a
four-membered ring, counts as a bond at the larger scales); over every isomorphism at that scale and over Day's
conformer and its mirror image, the Kabsch fit with the lowest heavy-atom RMSD is kept, and that rigid motion places
all of Day's atoms, hydrogens included. The mirror image is allowed per molecule: in a centrosymmetric packing half the
molecules are the other enantiomer of any one conformer, and the benchmark energy is mirror-invariant, so a crystal of
mirrored copies is the same crystal as its mirror; the count of mirrored placements is recorded, and so is the smallest
graph scale any molecule of the sample needed. A component whose graph matches Day's at no scale raises ValueError (the
sample is not a crystal of this molecule). ``fit_folder`` still writes such a sample, unchanged, so the relaxation step
counts it as not legit and every generator keeps its full sample count.

The heavy-atom fit RMSD is the generator's conformer distortion against Day's: the benchmark relaxes the placed
crystal rigidly, so it is reported per sample beside the coverage, not hidden.

usage (one folder):
    python -m eval.day_bench.conformer_fit RAW_DIR OUT_DIR DAY_CONFORMER_XYZ
writes OUT_DIR/cifs/<stem>.extxyz (molecule label per atom in bb_indices) and OUT_DIR/fit.csv (graph_scale: the
smallest bond scale at which a molecule's heavy-atom graph matched Day's).
"""
import argparse
import csv
import glob
import os
import warnings

import networkx as nx
import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from ase.io import read, write

BOND_SCALES = (1.25, 1.15, 1.10, 1.05)


def kabsch(p, q):
    """Rotation r and translation t minimising |q @ r.T + t - p| over proper rotations; (r, t, rmsd)."""
    pc, qc = p.mean(0), q.mean(0)
    u, _, vt = np.linalg.svd((q - qc).T @ (p - pc))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    t = pc - qc @ r.T
    return r, t, float(np.sqrt(((q @ r.T + t - p) ** 2).sum(1).mean()))


def bond_graph(z, d, scale=BOND_SCALES[0]):
    """Graph on atom indices with an edge where the distance d[i, j] is below ``scale`` times the covalent radii sum,
    nodes labelled by element."""
    g = nx.Graph()
    g.add_nodes_from((i, dict(z=int(zi))) for i, zi in enumerate(z))
    i, j = np.nonzero(np.triu(d < (covalent_radii[z][:, None] + covalent_radii[z][None]) * scale, 1))
    g.add_edges_from(zip(i.tolist(), j.tolist()))
    return g


def heavy_molecules(atoms, scale=BOND_SCALES[0]):
    """[(atom indices, Cartesian positions rejoined whole)] for the heavy-atom molecules of a periodic cell."""
    z = atoms.get_atomic_numbers()
    frac, cell = atoms.get_scaled_positions(), np.asarray(atoms.cell)
    df = frac[None] - frac[:, None]
    df -= np.round(df)
    vec = df @ cell  # vec[i, j]: minimum-image vector from atom i to atom j
    g = bond_graph(z, np.linalg.norm(vec, axis=-1) + np.eye(len(z)) * 1e9, scale)
    out = []
    for comp in nx.connected_components(g):
        idx = sorted(comp)
        pos = {idx[0]: frac[idx[0]] @ cell}
        for a, b in nx.bfs_edges(g.subgraph(idx), idx[0]):
            pos[b] = pos[a] + vec[a, b]
        out.append((np.array(idx), np.array([pos[k] for k in idx])))
    return out


class DayConformer:
    """Day's conformer (all atoms) with its heavy-atom graph and the mirror image, ready to fit."""

    def __init__(self, atoms):
        self.z = atoms.get_atomic_numbers()
        self.pos = atoms.get_positions()
        self.heavy = np.nonzero(self.z > 1)[0]
        hp = self.pos[self.heavy]
        self.graph = bond_graph(self.z[self.heavy], np.linalg.norm(hp[:, None] - hp[None], axis=-1)
                                + np.eye(len(hp)) * 1e9)

    def place(self, z_mol, pos_mol):
        """(all-atom positions of Day's conformer fitted onto this heavy-atom molecule, heavy-atom RMSD, mirrored,
        bond scale): the molecule's graph steps down ``BOND_SCALES``; the first scale with an isomorphism to Day's is
        used."""
        hp = pos_mol
        d = np.linalg.norm(hp[:, None] - hp[None], axis=-1) + np.eye(len(hp)) * 1e9
        for scale in BOND_SCALES:
            gm = nx.algorithms.isomorphism.GraphMatcher(self.graph, bond_graph(z_mol, d, scale),
                                                        node_match=lambda a, b: a['z'] == b['z'])
            best = (np.inf, None, False)
            for iso in gm.isomorphisms_iter():  # Day heavy k -> molecule atom iso[k]
                order = np.array([iso[k] for k in range(len(self.heavy))])
                for mirror in (False, True):
                    q = self.pos * (np.array([-1.0, 1.0, 1.0]) if mirror else 1.0)
                    r, t, rmsd = kabsch(hp[order], q[self.heavy])
                    if rmsd < best[0]:
                        best = (rmsd, q @ r.T + t, mirror)
            if best[1] is not None:
                return best[1], best[0], best[2], scale
        raise ValueError('heavy-atom bond graph differs from Day\'s conformer at every bond scale')


def fit_crystal(atoms, day):
    """(all-atom P1 cell with bb_indices, per-molecule heavy RMSD list, mirrored count) for a heavy-atom cell; the
    cell's info['graph_scale'] is the smallest bond scale at which a molecule's graph matched Day's."""
    z = atoms.get_atomic_numbers()
    if (z == 1).any():
        raise ValueError('the sample has hydrogens: it needs no conformer fit')
    for scale in BOND_SCALES:
        mols = heavy_molecules(atoms, scale)
        sizes = {len(idx) for idx, _ in mols}
        if sizes == {len(day.heavy)}:
            break
    else:
        raise ValueError(f'molecules of {sorted(sizes)} heavy atoms at every bond scale, Day\'s has {len(day.heavy)}')
    pos, labels, rmsd, mirrored, scales = [], [], [], 0, []
    for m, (idx, p) in enumerate(mols):
        placed, e, mir, s = day.place(z[idx], p)
        pos.append(placed)
        labels += [m] * len(day.z)
        rmsd.append(e)
        mirrored += int(mir)
        scales.append(s)
    out = Atoms(numbers=np.tile(day.z, len(pos)), positions=np.concatenate(pos), cell=atoms.cell, pbc=True)
    out.arrays['bb_indices'] = np.array(labels)
    out.info['graph_scale'] = min(scales)
    return out, rmsd, mirrored


def fit_folder(raw, out_dir, conformer_xyz, start=0):
    """Fit every *.cif / *.extxyz under raw (recursively); write out_dir/cifs and append rows to out_dir/fit.csv.
    Returns (next sample number, rows)."""
    day = DayConformer(read(conformer_xyz))
    os.makedirs(os.path.join(out_dir, 'cifs'), exist_ok=True)
    rows, k = [], start
    paths = sorted(glob.glob(os.path.join(raw, '**', '*.cif'), recursive=True)
                   + glob.glob(os.path.join(raw, '**', '*.extxyz'), recursive=True))
    for p in paths:
        stem = f'sample_{k:06d}'
        k += 1
        row = dict(file=f'{stem}.extxyz', source=os.path.relpath(p, raw), ok=False)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                atoms = read(p)
            placed, rmsd, mirrored = fit_crystal(atoms, day)
        except ValueError as err:
            row['note'] = str(err)[:100]
            rows.append(row)
            write(os.path.join(out_dir, 'cifs', row['file']), atoms, format='extxyz')  # counted, as not legit
            continue
        write(os.path.join(out_dir, 'cifs', row['file']), placed, format='extxyz')
        row.update(ok=True, molecules=len(rmsd), max_fit_rmsd=round(max(rmsd), 4),
                   mean_fit_rmsd=round(float(np.mean(rmsd)), 4), mirrored=mirrored,
                   graph_scale=placed.info['graph_scale'])
        rows.append(row)
    path = os.path.join(out_dir, 'fit.csv')
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as fh:
        w = csv.DictWriter(fh, ['file', 'source', 'ok', 'molecules', 'max_fit_rmsd', 'mean_fit_rmsd', 'mirrored',
                                'graph_scale', 'note'])
        if new:
            w.writeheader()
        w.writerows(rows)
    return k, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('raw')
    ap.add_argument('out_dir')
    ap.add_argument('conformer_xyz')
    a = ap.parse_args()
    _, rows = fit_folder(a.raw, a.out_dir, a.conformer_xyz)
    ok = [r for r in rows if r['ok']]
    print(f'{len(rows)} samples, {len(ok)} placed; max heavy-atom fit RMSD per sample (A): median '
          f'{np.median([r["max_fit_rmsd"] for r in ok]) if ok else float("nan"):.3f}; '
          f'{sum(r["mirrored"] > 0 for r in ok)} with a mirrored placement; '
          f'{sum(r["graph_scale"] < BOND_SCALES[0] for r in ok)} with a graph matched below bond scale {BOND_SCALES[0]}',
          flush=True)


if __name__ == '__main__':
    main()
