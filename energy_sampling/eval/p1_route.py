"""Space group first, then P1: relax Z'=1 crystals in their own space group, expand each minimum into a P1 box of N
molecules (MXtalTools crystal_building/p1_expansion.py::expand_crystal), relax the box with every molecule free, and
read what the P1 relaxation did:

    e_sg        energy per molecule of the space-group minimum
    e_p1_start  energy per molecule of its P1 box before the P1 relaxation (equal to e_sg: the box is the same crystal)
    e_p1        energy per molecule after the P1 relaxation
    rdf_dist    envwise RDF distance (p1_rows.rdfs, coordinator.rdf_distance_matrix) between the relaxed box and the
                space-group minimum: 0 when the box stayed on the same crystal
    sg_found    the space group spglib finds in the relaxed box at each tolerance in SYMPRECS (p1_expansion.box_symmetry)

Machinery for comparing search routes (space group only, space group then P1); it does not rank them. Every crystal
is posed in MXtalTools' default frame (std_orientation True), as the relaxer builds it. A crystal whose primitive cell
does not divide N is skipped and listed.

usage (CPU):
    python -m eval.p1_route CRYSTALS.pt N [elj|exp6] [N_CRYSTALS] [OUT.csv] [STEP_SCALE]

CRYSTALS.pt is a torch-saved list of Z'=1 MolCrystalData; STEP_SCALE multiplies every stage's step count (1 = the
two stages of eval/day_bench/p1_relax.py).
"""
import csv
import sys
import tempfile

import torch

#: Angstrom: tolerances at which spglib names the relaxed box's space group
SYMPRECS = (1e-2, 5e-2, 0.1)


def stages(energy: str = 'elj', step_scale: float = 1.0, exp6_kwargs=None):
    """eval/day_bench/p1_relax.py's two stages with `energy` as the target, step counts scaled by step_scale; exp6
    takes exp6_kwargs (default the tuned_v2 set with MMFF charges)."""
    from eval.day_bench.p1_relax import STAGES
    out = []
    for s in STAGES:
        s = dict(s, optim_target=energy, max_num_steps=max(1, int(round(s['max_num_steps'] * step_scale))))
        if energy == 'exp6':
            s['exp6_kwargs'] = exp6_kwargs or {'params': 'energies/exp6_params/tuned_v2.json', 'charges': 'mmff'}
        out.append(s)
    return out


def energies(crystals, stage, zp: int) -> torch.Tensor:
    """[n] float64 energy per molecule of crystals (a list of MolCrystalData of one Z' = zp) under the stage's target,
    scored as the relaxer builds them (cutoff 10, std_orientation True): eLJ is a pair sum over the Z' molecules and is
    divided by Z', exp6 is per molecule already."""
    from mxtaltools.dataset_utils.utils import collate_data_list
    key = stage['optim_target']
    kw = dict(cutoff=10)
    if key == 'exp6':
        kw.update({f'exp6_{k}': v for k, v in stage['exp6_kwargs'].items()})
    with torch.no_grad():
        e = collate_data_list([c.clone() for c in crystals], max_z_prime=zp).analyze([key], **kw)[key]
    e = e.double().reshape(-1)
    return e / zp if key == 'elj' else e


def route(crystals, n_molecules: int, stage_list, p1_stage_list=None, generator=None, device='cpu',
          symprecs=SYMPRECS):
    """(rows, skipped): one dict per crystal that fits N (identifier, sg, box, e_sg, e_p1_start, e_p1, rdf_dist,
    sg_found {symprec: sg}), and the identifiers skipped because Z_A does not divide N. Crystals are relaxed in their
    space group by stage_list, their boxes by p1_stage_list (default: stage_list's last stage alone, so that a stage
    with a compression term does not push a relaxed crystal off its minimum). Every energy is a fresh score of the
    crystal it names (`energies`). The P1 box lattice of each crystal is drawn uniformly with `generator`."""
    from eval.day_bench.p1_relax import relax
    from mxtaltools.crystal_building.p1_expansion import box_symmetry, expand_crystal, primitive_content
    from mxtaltools.crystal_search.coordinator import rdf_distance_matrix
    from mxtaltools.dataset_utils.utils import collate_data_list
    import p1_rows as P1
    p1_stage_list = p1_stage_list or stage_list[-1:]
    scratch = tempfile.mkdtemp(prefix='p1_route_')
    sg_min, _, _, _ = relax(collate_data_list([c.clone() for c in crystals]), stage_list, device=device,
                            scratch=f'{scratch}/sg.pt')
    minima = sg_min.batch_to_list()
    fit, skipped, p1s, boxes = [], [], [], []
    for i, m in enumerate(minima):
        ops = torch.as_tensor(m.symmetry_operators, dtype=torch.float64).reshape(-1, 4, 4)
        if n_molecules % primitive_content(ops)[0]:
            skipped.append(str(m.identifier))
            continue
        p1, out = expand_crystal(m, n_molecules, generator=generator, check=True)
        fit.append(i)
        p1s.append(p1)
        boxes.append(out['box'])
    if not p1s:
        return [], skipped
    p1_batch = collate_data_list([p.clone() for p in p1s], max_z_prime=n_molecules)
    relaxed, _, _, _ = relax(p1_batch, p1_stage_list, device=device, scratch=f'{scratch}/p1.pt')
    relaxed = relaxed.batch_to_list()
    last = p1_stage_list[-1]
    e_min = energies([minima[i] for i in fit], last, 1)
    e_start = energies(p1s, last, n_molecules)
    e_end = energies(relaxed, last, n_molecules)
    d = torch.zeros(len(fit))  # each box against its own minimum, fingerprints per molecule (P1.rdfs)
    ids = [P1._ident(minima[i]) for i in fit]
    for ident in sorted(set(ids)):
        js = [j for j, x in enumerate(ids) if x == ident]
        d[js] = rdf_distance_matrix(P1.rdfs([relaxed[j] for j in js], True),
                                    P1.rdfs([minima[fit[j]] for j in js], True)).diagonal()
    rows = []
    for j, i in enumerate(fit):
        found = {}
        for sp in symprecs:
            try:
                found[sp] = box_symmetry(relaxed[j], symprec=sp)['sg']
            except RuntimeError:
                found[sp] = -1
        m = minima[i]
        rows.append(dict(identifier=str(m.identifier if not isinstance(m.identifier, (list, tuple)) else m.identifier[0]),
                         sg=int(m.sg_ind), box=int(boxes[j]), e_sg=float(e_min[j]), e_p1_start=float(e_start[j]),
                         e_p1=float(e_end[j]), rdf_dist=float(d[j]), sg_found=found))
    return rows, skipped


def table(rows, n_molecules, energy) -> str:
    unit = 'kJ/mol per molecule' if energy == 'exp6' else 'raw eLJ units per molecule'
    head = (f'Space group first, then P1 at N = {n_molecules}: each crystal relaxed in its space group, expanded on '
            f'one random box lattice and relaxed again with every molecule free ({energy}, {unit}; every column a '
            f'fresh score). e_p1_start equals e_sg up to float rounding (the box is the same crystal); rdf_dist 0 '
            f'means the box stayed on the space-group minimum; sg_found is spglib at '
            f'{", ".join(str(s) for s in SYMPRECS)} A.')
    lines = [head, f"{'crystal':12s} {'sg':>4s} {'box':>4s} {'e_sg':>10s} {'e_p1_start':>11s} {'e_p1':>10s} "
                   f"{'e_p1-e_sg':>10s} {'rdf_dist':>9s}  sg_found"]
    for r in rows:
        lines.append(f"{r['identifier'][:12]:12s} {r['sg']:4d} {r['box']:4d} {r['e_sg']:10.3f} {r['e_p1_start']:11.3f} "
                     f"{r['e_p1']:10.3f} {r['e_p1'] - r['e_sg']:10.3f} {r['rdf_dist']:9.4f}  "
                     f"{'/'.join(str(v) for v in r['sg_found'].values())}")
    return '\n'.join(lines)


def main(argv):
    path, N = argv[0], int(argv[1])
    energy = argv[2] if len(argv) > 2 else 'elj'
    n = int(argv[3]) if len(argv) > 3 else None
    out_csv = argv[4] if len(argv) > 4 else None
    scale = float(argv[5]) if len(argv) > 5 else 1.0
    crystals = torch.load(path, weights_only=False)
    crystals = [c for c in crystals if int(c.z_prime) == 1][:n]
    rows, skipped = route(crystals, N, stages(energy, scale), generator=torch.Generator().manual_seed(0))
    print(table(rows, N, energy))
    if skipped:
        print(f'skipped (primitive cell does not divide {N}): {skipped}')
    if out_csv:
        with open(out_csv, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['identifier', 'sg', 'box', 'e_sg', 'e_p1_start', 'e_p1', 'rdf_dist']
                       + [f'sg_found_{s}' for s in SYMPRECS])
            for r in rows:
                w.writerow([r['identifier'], r['sg'], r['box'], r['e_sg'], r['e_p1_start'], r['e_p1'], r['rdf_dist']]
                           + list(r['sg_found'].values()))


if __name__ == '__main__':
    main(sys.argv[1:])
