"""Store files: a crystal search's prior rows in the row store's own layout on disk, read by the trainer without
building or scoring a crystal per row (data_processing/net_to_store.py writes them; train.py::Modeller._load_store_file
reads them when cfg:prior_path names one; docs/wiki/row-store.md, "Store files").

A store file is a torch-saved dict, format FORMAT:

    keys         [(identifier, space group, Z')] per condition (Z' = 1 only)
    molecules    list of MolData, one per identifier: the frame the search scored (pos, z, radius, mol_volume)
    mol_of_key   int32 [n_keys] index into molecules
    E_min        float32 [n_keys] the condition's lowest search minimum (kJ/mol per molecule, the search's energy)
    split        str per molecule (the split table's label: train, heldout_random, heldout_scaffold)
    condition    int32 [n] into keys                                         \
    s            float32 [n, CHART_WIDTH] the FD chart point (energies/fd_coordinates.py::FDCoordinates at the
                 condition's space group and molecule radius), in chart order, zero past the group's width
    E            float32 [n] the search's energy (kJ/mol per molecule)          | ROW_COLUMNS: 68 bytes per row
    packing      float32 [n] packing coefficient (mol_volume x sym_mult / cell volume)
    log_ref      float32 [n] the chart's log reference density at s (nats)
    group        int32 [n] the search minimum the row's descent ended at (-1: none)  /
    record       provenance (the converter's settings, source files, energy record, split file, counts)
    force        optional, float32 [n, CHART_WIDTH]: dE/ds (kJ/mol per chart unit, chart order, 0 past the group's
                 width; NaN over the width for a row without one), from the search's gradients
                 (data_processing/store_forces.py attach). Not a ROW_COLUMN: the loader does not read it yet.

The chart point is stored in chart order, not in a run's FD slot layout (which depends on the run's space groups):
`pack` places it. The terms that rebuild log R with no energy call (MolecularCrystal.log_r_from_terms) follow from the
row's packing, log reference and molecule (`row_terms`); the reduction penalty is zero on a chart point (every s is a
reduced cell), which the trainer's load check verifies by re-scoring a sample through the live energy."""
import torch

FORMAT = 'store_rows/1'
#: the per-row columns, in this order, and their dtypes
ROW_COLUMNS = (('condition', torch.int32), ('s', torch.float32), ('E', torch.float32), ('packing', torch.float32),
               ('log_ref', torch.float32), ('group', torch.int32))
#: chart width of a stored row: the widest Z' = 1 chart (triclinic: 12 coordinates)
CHART_WIDTH = 12
#: MolecularCrystal.generator_energy's PV conversion: Pa A^3 -> kJ/mol, and atm -> Pa
PV_EN_CONV, ATM = 6.022 * 10 ** -10, 101325


def is_store_file(data) -> bool:
    """Whether a torch-loaded prior file is a store file."""
    return isinstance(data, dict) and data.get('format') == FORMAT


def chart_dim(sg: int) -> int:
    """The FD chart's width for space group sg (Z' = 1); it does not depend on the molecule radius."""
    from energies.fd_coordinates import FDCoordinates
    return int(FDCoordinates(int(sg), 4.0).dim)


def rounded_radius(radius):
    """[n] float64 molecule radii rounded to 6 decimals, as MolecularCrystal.fd_coordinates_rows keys its charts."""
    return torch.round(torch.as_tensor(radius, dtype=torch.float64).reshape(-1) * 1e6) / 1e6


def cell_volume(params):
    """[n] float64 cell volume (A^3) of [n, >=6] cell parameters (lengths, angles in radians)."""
    p = torch.as_tensor(params, dtype=torch.float64)
    a, b, c = p[:, 0], p[:, 1], p[:, 2]
    ca, cb, cg = torch.cos(p[:, 3]), torch.cos(p[:, 4]), torch.cos(p[:, 5])
    return a * b * c * torch.sqrt((1 - ca ** 2 - cb ** 2 - cg ** 2 + 2 * ca * cb * cg).clamp_min(0))


def sym_mult(sg: int) -> int:
    from mxtaltools.constants.space_group_info import SYM_OPS
    return len(SYM_OPS[int(sg)])


def pack(layout, s, sg):
    """[n, layout.dim] float32 trainer states of stored chart points s [n, CHART_WIDTH] of space groups sg [n], in the
    run's FD slot layout (energies/fd_coordinates.py::FDSlotLayout; pads 0). Raises on a group outside the layout, or a
    row with a nonzero value past its group's chart width."""
    s = torch.as_tensor(s)
    sg = torch.as_tensor(sg).long().reshape(-1)
    layout.group_index(sg)
    out = torch.zeros(s.shape[0], layout.dim, dtype=torch.float32)
    for g in torch.unique(sg).tolist():
        rows = torch.nonzero(sg == g).flatten()
        slot = layout.slots[int(g)]
        d = len(slot)
        if bool((s[rows, d:] != 0).any()):
            raise ValueError(f'store file: sg {g} rows carry nonzero values past the chart width {d}')
        out[rows[:, None], slot[None, :]] = s[rows, :d].float()
    return out


def row_terms(ef, E, packing, log_ref, mol_volume):
    """[n, 4] float32, the MolecularCrystal.STORE_TERM_KEYS columns of stored chart rows (density wall, PV term, the
    bounding plus reduction penalties in nats, the log reference), as generator_energy composes them for a crystal
    built from the chart point: density_penalty(packing) from ef.density_wall_start; pressure x V / (sym_mult Z') = pressure x mol_volume /
    packing at Z' = 1; penalties 0 (a chart point is a reduced cell and a stored row has no raw latent); log_ref."""
    from energies.molecular_crystal import density_penalty
    packing = torch.as_tensor(packing, dtype=torch.float32).reshape(-1)
    dens = density_penalty(packing, lo=ef.density_wall_start)
    pv = float(ef.pressure) * PV_EN_CONV * ATM * torch.as_tensor(mol_volume, dtype=torch.float32) / packing
    return torch.stack([dens, pv, torch.zeros_like(dens), torch.as_tensor(log_ref, dtype=torch.float32)], 1)


def seed_energy(ef, E, terms):
    """[n] float64, MolecularCrystal.seed_energy_from of stored rows: E + density_coeff x dens + pv."""
    return (torch.as_tensor(E, dtype=torch.float64) + float(ef.density_coeff) * terms[:, 0].double()
            + terms[:, 1].double())


def crystal_rows(molecules, sg, params, identifiers):
    """Collated MolCrystalData of Z' = 1 crystals: molecule molecules[i] (a MolData, kept as it is, in its frame) in
    space group sg[i] at cell parameters params[i] [12] (handedness +1), each carrying identifiers[i] and the
    molecule's smiles. Read with std_orientation False, as the trainer reads every crystal."""
    from mxtaltools.dataset_utils.data_classes import MolCrystalData
    from mxtaltools.dataset_utils.utils import collate_data_list
    params = torch.as_tensor(params, dtype=torch.float32)
    rows = []
    for i, m in enumerate(molecules):
        p = params[i]
        row = MolCrystalData(molecule=m.clone(), sg_ind=int(sg[i]), cell_lengths=p[:3], cell_angles=p[3:6],
                             aunit_centroid=p[6:9], aunit_orientation=p[9:12],
                             aunit_handedness=torch.ones(1, dtype=torch.long), identifier=str(identifiers[i]),
                             do_box_analysis=True)
        rows.append(row)
    return collate_data_list(rows)


def chart_params(s, sg, radius):
    """([n, 12] float32 cell parameters, [n] handedness, [n] float64 log reference) of stored chart points s
    [n, CHART_WIDTH] in space groups sg [n] at molecule radii radius [n], through FDCoordinates.to_params."""
    from energies.fd_coordinates import FDCoordinates
    s = torch.as_tensor(s)
    sg = torch.as_tensor(sg).long().reshape(-1)
    r = rounded_radius(radius)
    n = s.shape[0]
    params, hand, log_ref = torch.zeros(n, 12), torch.ones(n), torch.zeros(n, dtype=torch.float64)
    for g in torch.unique(sg).tolist():
        rows = torch.nonzero(sg == g).flatten()
        fc = FDCoordinates(int(g), r[rows])
        p, h, lr = fc.to_params(s[rows, :fc.dim].double())
        params[rows], hand[rows], log_ref[rows] = p, h, lr
    return params, hand, log_ref


def open_box_log_ref(data, rows, sg, radius):
    """([len(rows)] float32 log reference, number recomputed) of the file rows `rows` in space groups sg at molecule
    radii radius, as the trainer's live chart reads them: MolecularCrystal.fd_rows_to_params clamps every chart point
    into the open box [-1 + FD_OPEN_EPS, 1 - FD_OPEN_EPS] (a chart face is a degenerate crystal, log reference -inf)
    before FDCoordinates.to_params, and data_processing/net_to_store.py::chart_points stored the unclamped point's.
    Rows inside the open box keep their stored value; rows on or past it get the clamped point's, so a stored row's
    log R is the one a live score of the same point gives (store_dec04: a P2_1/c row at beta 90.0001 deg, coordinate
    -0.99999994, stored -17.44 against -14.30 live)."""
    from energies.molecular_crystal import FD_OPEN_EPS
    rows = torch.as_tensor(rows).long()
    log_ref = torch.as_tensor(data['log_ref'])[rows].float().clone()
    s = torch.as_tensor(data['s'])[rows]
    face = torch.nonzero((s.abs() > 1 - FD_OPEN_EPS).any(1)).flatten()
    if face.numel():
        s_open = s[face].double().clamp(-1 + FD_OPEN_EPS, 1 - FD_OPEN_EPS)
        _, _, lr = chart_params(s_open, torch.as_tensor(sg)[face], torch.as_tensor(radius)[face])
        log_ref[face] = lr.float()
    return log_ref, int(face.numel())


def key_space_groups(data) -> torch.Tensor:
    """[n_keys] long, each condition's space group."""
    return torch.tensor([int(k[1]) for k in data['keys']], dtype=torch.long)


def key_radius(data) -> torch.Tensor:
    """[n_keys] float64, each condition's molecule radius (MolData.radius, the FD chart's length box)."""
    return torch.tensor([float(data['molecules'][int(i)].radius) for i in data['mol_of_key'].tolist()],
                        dtype=torch.float64)


def key_mol_volume(data) -> torch.Tensor:
    return torch.tensor([float(data['molecules'][int(i)].mol_volume) for i in data['mol_of_key'].tolist()],
                        dtype=torch.float64)


def condition_templates(data, keys=None):
    """Collated crystals, one per condition (all, or the key indices `keys`): the condition's molecule as stored, in
    its space group, at the cell of the condition's first stored row (a template's cell is never read: the trainer cuts
    it to Modeller.STORE_TEMPLATE_KEYS)."""
    n_keys = len(data['keys'])
    keys = torch.arange(n_keys) if keys is None else torch.as_tensor(keys).long()
    cond = torch.as_tensor(data['condition']).long()
    first = torch.full((n_keys,), cond.numel(), dtype=torch.long)
    first.scatter_reduce_(0, cond, torch.arange(cond.numel()), reduce='amin', include_self=True)
    if bool((first[keys] >= cond.numel()).any()):
        raise ValueError('store file: a condition holds no row')
    sg, radius = key_space_groups(data), key_radius(data)
    params, _, _ = chart_params(data['s'][first[keys]], sg[keys], radius[keys])
    mols = [data['molecules'][int(data['mol_of_key'][int(k)])] for k in keys.tolist()]
    return crystal_rows(mols, sg[keys].tolist(), params, [str(data['keys'][int(k)][0]) for k in keys.tolist()])


def file_bytes_per_row() -> int:
    """Bytes per row of the ROW_COLUMNS on disk."""
    width = {'s': CHART_WIDTH}
    return sum(width.get(k, 1) * torch.tensor([], dtype=t).element_size() for k, t in ROW_COLUMNS)


def finite_rows(data) -> torch.Tensor:
    """[n] bool: rows whose s, E, packing and log_ref are finite and packing positive."""
    return (torch.isfinite(data['s']).all(1) & torch.isfinite(data['E']) & torch.isfinite(data['log_ref'])
            & torch.isfinite(data['packing']) & (data['packing'] > 0))


def recorded_exp6_envelopes(data) -> set:
    """The exp-6 cutoff switch widths (exp6_kwargs.envelope, None = sharp) the file's shards record their energy under,
    from each shard record's energy.exp6_kwargs; empty when no shard records an energy."""
    rec = (data.get('record') or {}).get('shards') or [data.get('record') or {}]
    return {((r['energy'].get('exp6_kwargs') or {}).get('envelope')) for r in rec if (r or {}).get('energy')}


def describe(data) -> str:
    n = int(data['E'].numel())
    return (f"{n:,} rows over {len(data['keys'])} conditions of {len(data['molecules'])} molecules; "
            f"{file_bytes_per_row()} bytes per row ({n * file_bytes_per_row() / 2 ** 30:.2f} GiB of row columns)")


def load(path):
    """A store file, memory-mapped (its row columns are read as they are touched); None for any other file (a file
    torch cannot memory-map, such as a legacy-format save, or one that is not a store file)."""
    try:
        data = torch.load(path, weights_only=False, mmap=True, map_location='cpu')
    except RuntimeError:
        return None
    return data if is_store_file(data) else None
