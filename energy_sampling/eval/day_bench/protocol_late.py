"""Late conformer placement (docs/design/day_benchmark_scope.md, D2): each raw sample relaxed as generated, its own
molecules flexible and its cell free, under an MLIP through ASE, so that the packing settles around the generator's
molecule before Day's conformer replaces it. The relaxed cells are written as a sample folder for ``protocol_refine``,
which then substitutes the constant conformer into each relaxed packing and polishes it rigidly. Early placement is
``protocol_refine`` on the raw samples directly; ``protocol_placement`` compares the two.

The relaxation follows the field's practice (Packora: UMA through ASE BFGS at fmax 0.02 eV/A, at most 500 steps), with
the cell relaxed through FrechetCellFilter. One energy-and-force call per optimiser step.

MLIPs (--mlip): ``mace`` (default) is MACE-CSP-25.2 large plus D3(BJ, PBE) with a 15 A cutoff, the flagship MLIP's
working assumption (owner, 2026-11-30) and the form docs/results/mace-csp-transfer-2026-11-23.md used; ``uma`` is a
fairchem checkpoint (UMA-s 1.1) on its molecular-crystal head.

The control path (substitute first, then relax flexibly) reads protocol_refine's substituted raw cells:
``--subdir depth_0`` on an early-placement refine folder.

usage (GPU):
    python -m eval.day_bench.protocol_late SAMPLE_DIR OUT_DIR [--mlip mace|uma] [--model PATH] [--subdir cifs]
        [--fmax 0.02] [--steps 500] [--device cuda] [--limit N]

Writes OUT_DIR/cifs/<stem>.extxyz (the relaxed cell, unlabelled: protocol_refine splits it by its bond graph) and
OUT_DIR/late_relax.csv: file, steps (energy calls), converged, energy per molecule (kJ/mol) before and after, largest
atomic force after (eV/A), volume after over before.
"""
import argparse
import csv
import glob
import os
import time
import warnings

import numpy as np
from ase.io import read, write

EV_TO_KJMOL = 96.485332
MODELS = {'mace': 'D:/crystal_datasets/day_models/mace_csp_25.2_large.model',
          'uma': 'D:/crystal_datasets/uma-s-1p1.pt'}
D3_CUTOFF = 15.0  # Angstrom, MACE-CSP's D3


def d3_calculator(device, cutoff=D3_CUTOFF):
    """An ASE calculator of MXtalTools' D3(BJ, PBE) (mlip_interfaces/dispersion.py::D3Dispersion, eV): energy, forces
    from the position gradient and stress from a symmetric strain applied to positions and cell together. Built here
    because torch-dftd's own ASE calculator needs pymatgen for its neighbour list."""
    import torch
    from ase.calculators.calculator import Calculator, all_changes
    from mxtaltools.mlip_interfaces.dispersion import D3Dispersion

    class D3(Calculator):
        implemented_properties = ['energy', 'free_energy', 'forces', 'stress']

        def __init__(self):
            super().__init__()
            self.d3 = D3Dispersion(xc='pbe', damping='bj', cutoff=cutoff)

        def calculate(self, atoms=None, properties=('energy',), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            dt = torch.float64
            eps = torch.zeros(3, 3, dtype=dt, device=device, requires_grad=True)
            strain = torch.eye(3, dtype=dt, device=device) + 0.5 * (eps + eps.T)
            pos = torch.tensor(self.atoms.positions, dtype=dt, device=device, requires_grad=True)
            cell = torch.tensor(np.asarray(self.atoms.cell), dtype=dt, device=device)
            z = torch.tensor(self.atoms.numbers, dtype=torch.long, device=device)
            e = self.d3(z, pos @ strain.T, torch.zeros(len(z), dtype=torch.long, device=device),
                        (cell @ strain.T).T[None], pbc=True).sum()
            g_pos, g_eps = torch.autograd.grad(e, (pos, eps))
            sigma = (g_eps / self.atoms.cell.volume).detach().cpu().numpy()
            self.results = dict(energy=float(e), free_energy=float(e), forces=-g_pos.detach().cpu().numpy(),
                                stress=sigma.flat[[0, 4, 8, 5, 2, 1]])

    return D3()


def calculator(mlip, model, device, task='omc'):
    """An ASE calculator: MACE-CSP + D3(BJ, PBE), or a fairchem UMA checkpoint on ``task``."""
    if mlip == 'mace':
        from ase.calculators.mixing import SumCalculator
        from mace.calculators import MACECalculator
        return SumCalculator([MACECalculator(model_paths=model, device=device, default_dtype='float64'),
                              d3_calculator(device)])
    if mlip == 'uma':
        from fairchem.core.calculate import pretrained_mlip
        from fairchem.core.calculate.ase_calculator import FAIRChemCalculator
        return FAIRChemCalculator(pretrained_mlip.load_predict_unit(model, device=device), task_name=task)
    raise ValueError(f'mlip {mlip!r}: mace or uma')


def relax(atoms, calc, fmax, steps):
    """(relaxed copy, optimiser steps, converged, energy before and after in eV) of one cell, atoms and cell free."""
    from ase.filters import FrechetCellFilter
    from ase.optimize import BFGS
    a = atoms.copy()
    a.calc = calc
    e0 = float(a.get_potential_energy())
    opt = BFGS(FrechetCellFilter(a), logfile=None)
    converged = bool(opt.run(fmax=fmax, steps=steps))
    return a, int(opt.nsteps), converged, e0, float(a.get_potential_energy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sample_dir')
    ap.add_argument('out_dir')
    ap.add_argument('--mlip', default='mace', choices=sorted(MODELS))
    ap.add_argument('--model', default=None, help='model file (default per --mlip: MODELS)')
    ap.add_argument('--task', default='omc', help="uma: fairchem task head; 'omc' is the molecular-crystal head")
    ap.add_argument('--subdir', default='cifs', help='the sample folder holding the cells (depth_0: the control path)')
    ap.add_argument('--fmax', type=float, default=0.02, help='eV/A')
    ap.add_argument('--steps', type=int, default=500)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    from eval.day_bench.p1_ingest import split_molecules
    calc = calculator(a.mlip, a.model or MODELS[a.mlip], a.device, a.task)
    paths = sorted(glob.glob(os.path.join(a.sample_dir, a.subdir, '*.cif'))
                   + glob.glob(os.path.join(a.sample_dir, a.subdir, '*.extxyz')))
    if a.limit:
        paths = paths[:a.limit]
    os.makedirs(os.path.join(a.out_dir, 'cifs'), exist_ok=True)
    rows, t0 = [], time.time()
    for k, p in enumerate(paths):
        stem = os.path.splitext(os.path.basename(p))[0]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            atoms = read(p)
        row = dict(file=f'{stem}.extxyz')
        try:
            n_mol = len(split_molecules(atoms))
        except ValueError as err:
            row['note'] = f'molecules: {err}'[:100]
            rows.append(row)
            continue
        out, steps, ok, e0, e1 = relax(atoms, calc, a.fmax, a.steps)
        f_end = float(np.linalg.norm(out.get_forces(), axis=1).max())
        write(os.path.join(a.out_dir, 'cifs', row['file']), out, format='extxyz')
        row.update(steps=steps, converged=ok, e_before=e0 * EV_TO_KJMOL / n_mol, e_after=e1 * EV_TO_KJMOL / n_mol,
                   fmax_after=f_end, volume_ratio=out.cell.volume / atoms.cell.volume, note='')
        rows.append(row)
        if (k + 1) % 10 == 0:
            print(f'{k + 1} of {len(paths)} relaxed, {time.time() - t0:.0f} s', flush=True)
    keys = ['file', 'steps', 'converged', 'e_before', 'e_after', 'fmax_after', 'volume_ratio', 'note']
    with open(os.path.join(a.out_dir, 'late_relax.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows({k: r.get(k, '') for k in keys} for r in rows)
    done = [r for r in rows if 'steps' in r]
    print(f'{len(done)} of {len(paths)} relaxed in {time.time() - t0:.0f} s; converged {sum(r["converged"] for r in done)}'
          f'; steps median {np.median([r["steps"] for r in done]):.0f}; energy per molecule median '
          f'{np.median([r["e_before"] for r in done]):.1f} -> {np.median([r["e_after"] for r in done]):.1f} kJ/mol',
          flush=True)


if __name__ == '__main__':
    main()
