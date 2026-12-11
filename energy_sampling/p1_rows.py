"""P1 rows: crystals as N molecules in a P1 box, the layout that P1 training data, P1 searches and P1 analysis share
(docs/wiki/p1-boxes.md).

A P1 row is one periodic box of N molecules (space group P1, Z' = N), every row of a file at the same N:

    cell       float32 [n, 6]     lengths (A), angles (radians); the box in its tri_niggli reduced basis
    centroid   float32 [n, N, 3]  fractional centres in [0, 1)
    rotvec     float32 [n, N, 3]  orientations, canonical rotation vectors (+z hemisphere)
    hand       int8    [n, N]     handedness of each molecule: +1 the stored molecule, -1 its mirror image
    condition  int32   [n]        index into keys
    E          float32 [n]        energy per molecule (kJ/mol, the source's energy model); NaN when not scored
    source     int64   [n]        the source row it came from (store row, search output); -1 none
    box        int16   [n]        the box lattice it was expanded on (sublattice_bases(k) index); -1 for a native P1 row

A P1 file (FORMAT) is a torch-saved dict of those columns plus

    n_molecules      N
    std_orientation  the frame the poses act on: False, the stored molecule as it is (the trainer's frame, every
                     store file's); True, the molecule aligned to its principal axes (MXtalTools' default)
    keys             [(identifier, N+, N-)] per condition: the molecule and the hand composition
    molecules        list of MolData, one per identifier: the frame the rows are posed on
    mol_of_key       int32 [n_keys] index into molecules
    record           provenance

A molecule's atoms are R(rotvec) diag(hand, 1, 1) X + T_fc centroid, with X the molecule recentred on its heavy-atom
centroid and, under std_orientation True, aligned to its principal axes. MXtalTools' builders apply the hand only under
std_orientation True; under False they pose the stored coordinates as they are, so crystals_from_rows builds a hand -1
molecule there from a mirrored copy, diag(-1, 1, 1) X. A file's poses hold only in its own frame: converting between
the two needs each molecule's principal-axes rotation and is not done here.

The molecules of a row are a set: their order carries no meaning (an expansion writes operator order). Nothing here
pins a molecule or chooses a model's coordinates or reference measure.

store_to_p1 is the loader from store files (store_file.py): each stored chart point is turned into its crystal
(store_file.chart_params) and expanded into a box of N molecules on one box lattice drawn uniformly (boxes='random',
the training augmentation) or on every one (boxes='all'), by MXtalTools crystal_building/p1_expansion.py::expand_rows.
The stored energy per molecule carries over unchanged: the P1 box is the same crystal. rows_from_crystals writes P1
crystals (a P1 search's outputs, expanded crystals) as rows, their boxes reduced; crystals_from_rows builds the
MolCrystalData batch that scores or analyses rows.
"""
import torch

FORMAT = 'p1_rows/1'
#: per-row columns: (name, dtype, values per molecule (0: one per row))
ROW_COLUMNS = (('cell', torch.float32, 0), ('centroid', torch.float32, 3), ('rotvec', torch.float32, 3),
               ('hand', torch.int8, 1), ('condition', torch.int32, 0), ('E', torch.float32, 0),
               ('source', torch.int64, 0), ('box', torch.int16, 0))
#: values per row of the per-row columns
ROW_WIDTH = {'cell': 6}


def bytes_per_row(n_molecules: int) -> int:
    """Bytes per row of the ROW_COLUMNS at N molecules (242 at N = 8)."""
    total = 0
    for name, dtype, per_mol in ROW_COLUMNS:
        width = per_mol * n_molecules if per_mol else ROW_WIDTH.get(name, 1)
        total += width * torch.tensor([], dtype=dtype).element_size()
    return total


def is_p1_file(data) -> bool:
    return isinstance(data, dict) and data.get('format') == FORMAT


def build(cell, centroid, rotvec, hand, identifiers, molecules, std_orientation: bool, E=None, source=None, box=None,
          record=None) -> dict:
    """A P1 file dict from its columns. cell [n, 6], centroid / rotvec [n, N, 3], hand [n, N] (+-1), identifiers [n]
    str (each row's molecule), molecules: MolData with those identifiers (extra ones are dropped, a missing one
    raises), std_orientation: the frame the poses act on. Keys are (identifier, N+, N-) in order of first
    appearance."""
    cell = torch.as_tensor(cell).float().reshape(-1, 6)
    n = cell.shape[0]
    centroid = torch.as_tensor(centroid).float().reshape(n, -1, 3)
    N = centroid.shape[1]
    hand_t = torch.as_tensor(hand).reshape(n, N)
    if not bool(((hand_t == 1) | (hand_t == -1)).all()):
        raise ValueError('hand must be +-1')
    n_plus = (hand_t > 0).sum(1).tolist()
    by_id = {}
    for m in molecules:
        by_id.setdefault(str(m.identifier), m)
    keys, key_of, cond = [], {}, []
    for i in range(n):
        key = (str(identifiers[i]), int(n_plus[i]), N - int(n_plus[i]))
        if key not in key_of:
            if key[0] not in by_id:
                raise ValueError(f'no molecule for identifier {key[0]}')
            key_of[key] = len(keys)
            keys.append(key)
        cond.append(key_of[key])
    mol_ids = list(dict.fromkeys(k[0] for k in keys))
    mols = [by_id[i] for i in mol_ids]
    at = {m: i for i, m in enumerate(mol_ids)}
    mol_of_key = torch.tensor([at[k[0]] for k in keys], dtype=torch.int32)
    full = lambda v, fill, dt: (torch.full((n,), fill, dtype=dt) if v is None else torch.as_tensor(v).to(dt).reshape(n))
    return dict(format=FORMAT, n_molecules=N, std_orientation=bool(std_orientation), keys=keys, molecules=mols,
                mol_of_key=mol_of_key, cell=cell,
                centroid=centroid, rotvec=torch.as_tensor(rotvec).float().reshape(n, N, 3), hand=hand_t.to(torch.int8),
                condition=torch.tensor(cond, dtype=torch.int32), E=full(E, float('nan'), torch.float32),
                source=full(source, -1, torch.int64), box=full(box, -1, torch.int16), record=dict(record or {}))


def store_to_p1(data, n_molecules: int, rows=None, boxes: str = 'random', generator=None,
                reduce_device=None) -> dict:
    """P1 rows of N = n_molecules molecules from a store file's rows (all, or the indices `rows`). Each stored chart
    point becomes its crystal (store_file.chart_params, on the condition's stored molecule) and is expanded on one box
    lattice drawn uniformly with `generator` (boxes='random') or on every one of its a(k) (boxes='all', a(k) rows per
    stored row). A row whose space group's primitive cell does not divide N is left out; the record counts them per
    space group. Rows come out ordered by source row, then box. E, the stored energy per molecule, carries over.
    reduce_device runs the box reduction, most of the cost, on that device (expand_rows); the rows are the same."""
    from mxtaltools.constants.space_group_info import SYM_OPS
    from mxtaltools.crystal_building.p1_expansion import expand_rows, n_box_lattices, primitive_content
    import store_file as SF
    if boxes not in ('random', 'all'):
        raise ValueError(f"boxes must be 'random' or 'all', got {boxes!r}")
    n_all = int(torch.as_tensor(data['condition']).numel())
    rows = torch.arange(n_all) if rows is None else torch.as_tensor(rows).long().reshape(-1)
    cond = torch.as_tensor(data['condition'])[rows].long()
    sg = SF.key_space_groups(data)[cond]
    radius = SF.key_radius(data)[cond]
    params, hand, _ = SF.chart_params(torch.as_tensor(data['s'])[rows], sg, radius)
    parts, skipped = [], {}
    for g in torch.unique(sg).tolist():
        idx = torch.nonzero(sg == g).flatten()
        ops = torch.as_tensor(SYM_OPS[int(g)], dtype=torch.float64)
        z_a = primitive_content(ops)[0]
        if n_molecules % z_a:
            skipped[int(g)] = int(idx.numel())
            continue
        nb = n_box_lattices(n_molecules // z_a)
        if boxes == 'random':
            rep, box = idx, torch.randint(nb, (idx.numel(),), generator=generator)
        else:
            rep, box = idx.repeat_interleave(nb), torch.arange(nb).repeat(idx.numel())
        p = params[rep].double()
        out = expand_rows(p[:, :6], p[:, 6:9], p[:, 9:12], hand[rep], ops, n_molecules, box,
                          reduce_device=reduce_device, reduce_chunk=4096 if reduce_device is not None else 256)
        parts.append((rep, box, out))
    if not parts:
        raise ValueError(f'no stored row fits a box of {n_molecules} molecules (skipped per space group: {skipped})')
    rep = torch.cat([p[0] for p in parts])
    box = torch.cat([p[1] for p in parts])
    order = torch.argsort(rows[rep] * 10 ** 6 + box)
    cat = lambda key: torch.cat([p[2][key] for p in parts])[order]
    rep, box = rep[order], box[order]
    keys = data['keys']
    identifiers = [str(keys[int(c)][0]) for c in cond[rep].tolist()]
    record = dict(source_format=data.get('format'), n_molecules=n_molecules, boxes=boxes,
                  stored_rows=int(rows.numel()), skipped_rows_by_sg=skipped,
                  energy_record=data.get('record', {}).get('energy') if isinstance(data.get('record'), dict) else None)
    # store rows are posed on the stored molecule as it is (store_file.crystal_rows reads std_orientation False)
    return build(cat('cell'), cat('centroid'), cat('rotvec'), cat('handedness').round().to(torch.int8), identifiers,
                 data['molecules'], False, E=torch.as_tensor(data['E'])[rows][rep], source=rows[rep], box=box,
                 record=record)


def rows_from_crystals(crystals, std_orientation: bool = True, E=None, source=None, record=None,
                       batch_size: int = 4096, reduce_device=None) -> dict:
    """P1 rows of P1 crystals (a collated MolCrystalData batch or a list of them, sg 1, all at one Z' = N, each N
    copies of one molecule), their boxes put in the reduced basis (MXtalTools p1_expansion.reduce_p1_rows). The
    molecule is each identifier's first crystal's first unit, in the frame its rows are posed on; a crystal whose units
    differ is refused (a std_orientation False build with mirrored copies among them included). std_orientation names
    the frame the crystals' poses act on (True for MXtalTools' default builds, as a search's outputs and
    expand_crystal's are scored). box is -1 (native P1). Read in bulk: a list is collated batch_size crystals at a
    time, and every check and column is a tensor operation over the batch. reduce_device runs the box reduction, most
    of the cost, on that device."""
    from mxtaltools.crystal_building.p1_expansion import reduce_p1_rows
    from mxtaltools.dataset_utils.data_classes import MolData
    from mxtaltools.dataset_utils.utils import collate_data_list
    if hasattr(crystals, 'batch_to_list'):
        batches = [crystals]
    else:
        items = list(crystals)
        if not items:
            raise ValueError('no crystals')
        zp = int(items[0].z_prime)
        batches = [collate_data_list(items[lo:lo + batch_size], max_z_prime=zp)
                   for lo in range(0, len(items), batch_size)]
    N = int(batches[0].z_prime.reshape(-1)[0])
    cells, cens, rvs, hands, ids, mols = [], [], [], [], [], {}
    for b in batches:
        sg, zp = b.sg_ind.reshape(-1), b.z_prime.reshape(-1)
        if bool((sg != 1).any()) or bool((zp != N).any()):
            raise ValueError(f"rows_from_crystals needs sg 1 crystals of Z'={N}, got space groups "
                             f"{sorted(set(sg.tolist()))} and Z' {sorted(set(zp.tolist()))}")
        n_g = int(b.num_graphs)
        counts = torch.bincount(b.batch, minlength=n_g)
        if bool((counts % N != 0).any()):
            raise ValueError(f'a crystal holds a number of atoms that is not a multiple of Z\'={N}')
        n_at = counts // N
        local = torch.arange(int(counts.sum())) - b.ptr[b.batch]
        ref = b.ptr[b.batch] + local % n_at[b.batch]       # the same atom in the crystal's first unit
        bad = (b.z != b.z[ref]) | ((b.pos - b.pos[ref]).abs().amax(-1) > 1e-5)
        if bool(bad.any()):
            g = int(b.batch[bad][0])
            raise ValueError(f'crystal {b.identifier[g]}: its {N} units are not one molecule')
        ident = [str(i[0] if isinstance(i, (list, tuple)) else i) for i in b.identifier]
        smiles = getattr(b, 'smiles', None)
        for g, i in enumerate(ident):
            if i in mols:
                continue
            lo, hi = int(b.ptr[g]), int(b.ptr[g]) + int(n_at[g])
            sm = smiles[g] if isinstance(smiles, (list, tuple)) else smiles
            sm = sm.split('|')[0] if isinstance(sm, str) else sm
            x = b.x[lo:hi].clone() if getattr(b, 'x', None) is not None else torch.zeros(hi - lo, 1)
            mols[i] = MolData(z=b.z[lo:hi].clone(), pos=b.pos[lo:hi].clone(), x=x, smiles=sm, identifier=i,
                              do_mol_analysis=True)
        cells.append(torch.cat([b.cell_lengths.reshape(n_g, 3), b.cell_angles.reshape(n_g, 3)], 1).double())
        cens.append(b.aunit_centroid.reshape(n_g, -1)[:, :3 * N].reshape(n_g, N, 3).double())
        rvs.append(b.aunit_orientation.reshape(n_g, -1)[:, :3 * N].reshape(n_g, N, 3).double())
        hands.append(b.aunit_handedness.reshape(n_g, -1)[:, :N].double())
        ids += ident
    red = reduce_p1_rows(torch.cat(cells), torch.cat(cens), torch.cat(rvs), torch.cat(hands),
                         reduce_device=reduce_device, reduce_chunk=4096 if reduce_device is not None else 256)
    return build(red['cell'], red['centroid'], red['rotvec'], red['handedness'].round().to(torch.int8), ids,
                 list(mols.values()), std_orientation, E=E, source=source, record=record)


def mirrored(mol):
    """A copy of MolData `mol` mirrored through its heavy-atom centroid along x: diag(-1, 1, 1) about that centroid,
    the hand -1 molecule of a std_orientation False build."""
    m = mol.clone()
    heavy = m.z != 1 if bool((m.z != 1).any()) else torch.ones_like(m.z, dtype=torch.bool)
    c = m.pos[heavy].mean(0)
    p = m.pos - c
    p[:, 0] = -p[:, 0]
    m.pos = p + c
    return m


def _template(data, key: int):
    """One P1 crystal of key `key`: its molecule N times, the N+ hand +1 units first; under std_orientation False the
    N- others are mirrored copies (mirrored). Cell and poses are placeholders, set by crystals_from_rows."""
    from mxtaltools.dataset_utils.data_classes import MolCrystalData
    N = int(data['n_molecules'])
    ident, n_plus, _ = data['keys'][key]
    mol = data['molecules'][int(data['mol_of_key'][key])]
    other = mol if bool(data['std_orientation']) else mirrored(mol)
    units = [mol.clone() for _ in range(int(n_plus))] + [other.clone() for _ in range(N - int(n_plus))]
    hands = torch.tensor([1.0] * int(n_plus) + [-1.0] * (N - int(n_plus)))
    return MolCrystalData(molecule=units if N > 1 else units[0], sg_ind=1, z_prime=torch.tensor([N]), max_z_prime=N,
                          cell_lengths=torch.full((3,), 10.0), cell_angles=torch.full((3,), torch.pi / 2),
                          aunit_centroid=torch.full((3 * N,), 0.5), aunit_orientation=torch.full((3 * N,), 0.1),
                          aunit_handedness=hands, identifier=str(ident), do_box_analysis=True)


class P1Templates:
    """One template crystal (_template) per condition key of a P1 file, built once and collated, so that a batch of
    rows is one subsample_new_batch over it. Building costs about a millisecond per key on a CPU; tiling 1,024 rows
    from it a few milliseconds. keys: the key indices to build (all of the file's by default)."""

    def __init__(self, data, keys=None):
        from mxtaltools.dataset_utils.utils import collate_data_list
        n_keys = len(data['keys'])
        keys = torch.arange(n_keys) if keys is None else torch.unique(torch.as_tensor(keys).long())
        self.n_molecules = int(data['n_molecules'])
        self.index = torch.full((n_keys,), -1, dtype=torch.long)
        self.index[keys] = torch.arange(len(keys))
        self.batch = collate_data_list([_template(data, int(k)) for k in keys.tolist()], max_z_prime=self.n_molecules)

    def tile(self, keys):
        """A collated batch of the templates of keys [n] (key indices), in that order."""
        pos = self.index[torch.as_tensor(keys).long()]
        if bool((pos < 0).any()):
            raise KeyError(f'{int((pos < 0).sum())} rows of keys this P1Templates was not built for')
        return self.batch.subsample_new_batch(pos)


def crystals_from_rows(data, rows=None, templates: 'P1Templates' = None):
    """Collated MolCrystalData (sg 1, Z' = N) of P1 rows (all, or the indices `rows`), each its condition's molecule
    N times, posed by the row, for scoring or analysis with analyze(..., std_orientation=data['std_orientation']):
    under any other flag the poses are wrong. Under std_orientation False a hand -1 molecule is built from a mirrored
    copy (mirrored), since the builders then pose the stored coordinates without reading the hand.

    The batch tiles one template per condition key (P1Templates; pass one to reuse it across calls, otherwise the keys
    of these rows are built here), with every row's cell and poses written in bulk. A row's molecules are a set, so
    they are reordered hand +1 first (stable) to match their template; the crystal is unchanged."""
    N = int(data['n_molecules'])
    n_all = int(data['cell'].shape[0])
    rows = torch.arange(n_all) if rows is None else torch.as_tensor(rows).long().reshape(-1)
    n = int(rows.numel())
    cond = torch.as_tensor(data['condition'])[rows].long()
    if templates is None:
        templates = P1Templates(data, cond)
    b = templates.tile(cond)
    hand = torch.as_tensor(data['hand'])[rows].float()
    order = torch.argsort(-hand, dim=1, stable=True)
    take = lambda x: torch.gather(torch.as_tensor(x)[rows].float(), 1, order[..., None].expand(n, N, 3))
    cell = torch.as_tensor(data['cell'])[rows].float()
    b.cell_lengths = cell[:, :3].contiguous()
    b.cell_angles = cell[:, 3:].contiguous()
    b.aunit_centroid = take(data['centroid']).reshape(n, 3 * N)
    b.aunit_orientation = take(data['rotvec']).reshape(n, 3 * N)
    b.aunit_handedness = torch.gather(hand, 1, order)
    b.box_analysis()
    return b


def principal_frames(molecules) -> dict:
    """identifier -> Ip [3, 3] float64, the matrix MXtalTools' std_orientation True build applies to each molecule
    (crystal_building/utils.py::align_mol_batch_to_standard_axes at hand +1, computed on the CPU): rows the heavy-atom
    principal axes with that function's sign conventions. det Ip = -1 where those axes form a left-handed frame on the
    stored coordinates."""
    from mxtaltools.crystal_building.utils import align_mol_batch_to_standard_axes
    from mxtaltools.dataset_utils.utils import collate_data_list
    mols = list(molecules)
    b = collate_data_list([m.clone().cpu() for m in mols])
    _, rot = align_mol_batch_to_standard_axes(b, handedness=torch.ones(len(mols), 1), return_rot=True)
    return {str(m.identifier): rot[i].double() for i, m in enumerate(mols)}


def convert_frame(data, std_orientation: bool) -> dict:
    """The same rows posed for the other frame. With P = R diag(hand, 1, 1) a row's pose and Ip the molecule's
    principal_frames matrix, the two builds put the same atoms where P_stored = P_standard Ip (std_orientation False
    and True), so P_standard = P_stored Ip^T; each new pose is split by proper_rotvecs_polar, and a hand flips where
    det Ip = -1, which can move a row to another (identifier, N+, N-) key. Every other column is kept."""
    from mxtaltools.crystal_building.p1_expansion import proper_rotvecs_polar
    from mxtaltools.common.geometry_utils import rotvec2rotmat
    if bool(data['std_orientation']) == bool(std_orientation):
        return data
    n, N = int(data['cell'].shape[0]), int(data['n_molecules'])
    frames = principal_frames(data['molecules'])
    ident = [str(data['keys'][int(c)][0]) for c in data['condition'].tolist()]
    Ip = torch.stack([frames[i] for i in ident])  # [n, 3, 3]
    M = Ip if not std_orientation else Ip.transpose(1, 2)  # to stored: P Ip; to standard: P Ip^T
    flip = torch.ones(n, N, 3, dtype=torch.float64)
    flip[..., 0] = data['hand'].double()
    P = rotvec2rotmat(data['rotvec'].double().reshape(-1, 3)).double().reshape(n, N, 3, 3) * flip[:, :, None, :]
    rv, h = proper_rotvecs_polar((P @ M[:, None]).reshape(-1, 3, 3))
    return build(data['cell'], data['centroid'], rv.reshape(n, N, 3), h.reshape(n, N).round().to(torch.int8), ident,
                 data['molecules'], std_orientation, E=data['E'], source=data['source'], box=data['box'],
                 record=dict(data.get('record', {}), converted_from_std_orientation=bool(data['std_orientation'])))


def _ident(c) -> str:
    i = getattr(c, 'identifier', None)
    return str(i[0] if isinstance(i, (list, tuple)) else i)


def rdfs(crystals, std_orientation: bool, batch_size: int = 64) -> torch.Tensor:
    """[n, channels, bins] envwise RDFs of crystals of ONE molecule (a collated batch or a list of MolCrystalData),
    the fingerprint of MXtalTools' crystal_search/coordinator.py (RDF_KW) read in the frame the crystals' poses act
    on. Its channels are pairs of the bonded-environment labels the batch holds, so fingerprints of different
    molecules do not share channels; crystals of several identifiers are refused. It does not depend on the box a
    crystal is described in: the a(k) boxes of a crystal and the crystal itself are 1e-5 apart in
    rdf_distance_matrix, different crystals of the MXtalTools test set at least 3. (The atomwise mode cannot compare
    across Z': its channels are atom pairs of the asymmetric unit.)"""
    from mxtaltools.crystal_search.coordinator import RDF_KW
    from mxtaltools.dataset_utils.utils import collate_data_list
    if hasattr(crystals, 'batch_to_list'):    # a collated batch: sliced, never unpacked
        batch = crystals
        ident = batch.identifier if isinstance(batch.identifier, (list, tuple)) else [batch.identifier]
        ids = {str(i) for i in ident}
    else:
        items = list(crystals)
        ids = {_ident(c) for c in items}
        batch = collate_data_list([c.clone() for c in items]) if items else None
    if len(ids) > 1:
        raise ValueError(f'rdfs takes crystals of one molecule; got {len(ids)} identifiers (envwise channels are '
                         f'per molecule)')
    kw = dict(RDF_KW, rdf_mode='envwise', std_orientation=bool(std_orientation))
    out = []
    n = 0 if batch is None else int(batch.num_graphs)
    for lo in range(0, n, batch_size):
        b = batch.subsample_new_batch(torch.arange(lo, min(n, lo + batch_size), device=batch.device))
        with torch.no_grad():
            o = b.analyze(['rdf'], assign_outputs=False, **kw)
        r = o['rdf'][0] if isinstance(o['rdf'], (tuple, list)) else o['rdf']
        out.append(r.detach().cpu().float())
    return torch.cat(out) if out else torch.zeros(0)


def assign(data, references, cut: float, reference_std_orientation: bool = True, rows=None):
    """(index [n] long, distance [n]): the reference crystal each P1 row is (the nearest by RDF distance,
    coordinator.rdf_distance_matrix), -1 when the nearest is `cut` or further. references: MolCrystalData of any space
    group and Z', posed in the frame reference_std_orientation names (True for MXtalTools' default). Every box of a
    crystal lands on that crystal, so this merges a crystal's boxes; it does not decide what cut separates two
    polymorphs, which is calibrated per system. Rows and references are compared within each molecule identifier
    (rdfs); a row whose molecule has no reference gets -1 and distance inf. index counts into `references`."""
    from mxtaltools.crystal_search.coordinator import rdf_distance_matrix
    n_all = int(data['cell'].shape[0])
    rows = torch.arange(n_all) if rows is None else torch.as_tensor(rows).long().reshape(-1)
    references = list(references)
    ref_ids = [_ident(c) for c in references]
    row_ids = [str(data['keys'][int(c)][0]) for c in torch.as_tensor(data['condition'])[rows].tolist()]
    idx = torch.full((len(rows),), -1, dtype=torch.long)
    best = torch.full((len(rows),), float('inf'))
    for ident in sorted(set(row_ids)):
        refs = [j for j, r in enumerate(ref_ids) if r == ident]
        if not refs:
            continue
        mine = torch.tensor([i for i, r in enumerate(row_ids) if r == ident])
        d = rdf_distance_matrix(rdfs(crystals_from_rows(data, rows[mine]), data['std_orientation']),
                                rdfs([references[j] for j in refs], reference_std_orientation))
        b, j = d.min(1)
        best[mine], idx[mine] = b, torch.tensor(refs)[j]
    return torch.where(best < cut, idx, torch.full_like(idx, -1)), best


def count_weights(references, n_molecules: int) -> torch.Tensor:
    """[n] float64: each Z' = 1 reference crystal's weight n = a(k) / (k |Rot|) in an n_molecules box (MXtalTools
    p1_expansion.count_weight of its own operators); NaN for a crystal whose primitive cell does not divide N."""
    from mxtaltools.crystal_building.p1_expansion import count_weight
    out = []
    for c in references:
        ops = torch.as_tensor(c.symmetry_operators, dtype=torch.float64).reshape(-1, 4, 4)
        try:
            out.append(count_weight(ops, n_molecules))
        except ValueError:
            out.append(float('nan'))
    return torch.tensor(out, dtype=torch.float64)


def count_corrected_gap(p, n, n_molecules: int, kT: float) -> torch.Tensor:
    """[m] float64 g_A^box,count - g_0^box,count: per-molecule free-energy differences (units of kT's) between m
    polymorphs from their box probabilities p [m] (draw fractions, importance-weighted for a learned sampler) and
    count weights n [m], relative to polymorph 0:

        N (g_A - g_0) / kT = -ln(p_A / p_0) + ln(n_A / n_0)

    The finite-size remainder (docs/wiki/p1-boxes.md) is NOT removed: this is the box estimate with the exact counting
    term taken out, not the infinite-crystal difference. Leaving the count in would make the crystal with more box
    copies look too stable."""
    p = torch.as_tensor(p, dtype=torch.float64)
    n = torch.as_tensor(n, dtype=torch.float64)
    return -(kT / n_molecules) * (torch.log(p / p[0]) - torch.log(n / n[0]))


def save(data, path):
    if not is_p1_file(data):
        raise ValueError('not a P1 rows dict')
    torch.save(data, path)


def load(path):
    """A P1 file, memory-mapped; None for any other file."""
    try:
        data = torch.load(path, weights_only=False, mmap=True, map_location='cpu')
    except RuntimeError:
        return None
    return data if is_p1_file(data) else None


def describe(data) -> str:
    n, N = int(data['cell'].shape[0]), int(data['n_molecules'])
    return (f"{n:,} P1 rows of {N} molecules over {len(data['keys'])} conditions of {len(data['molecules'])} molecules; "
            f"{bytes_per_row(N)} bytes per row ({n * bytes_per_row(N) / 2 ** 30:.2f} GiB of row columns)")
