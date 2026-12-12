"""Store-file frame repair: rewrite the rows of a store file (store_file.py) whose chart points belong to another frame
of the condition's molecule than the stored MolData, so that each row is the same crystal on the stored molecule.

    python -m data_processing.store_frame_repair STORE.pt --config CFG.yaml --out OUT.pt [--sample 16]
        [--classify_rows 3] [--screen_rows 8] [--seed 0] [--device cuda] [--gpu_fraction 0.6] [--batch 512]

A search that orients its starts with MXtalTools' standard frame (geometry_utils.correct_Ip_directions: its
vanishing-overlap fallback can return a left-handed frame on a near-mirror-symmetric molecule, and a symmetric top's
degenerate axes are arbitrary) scores a mirrored or turned copy of the molecule a store file records.

1. classify: each condition's lowest-E finite row (store_file.finite_rows) and --classify_rows other finite rows (seeded
   draw) are re-scored as the trainer's load check scores them (train.py::Modeller._load_store_file: store_file.pack,
   the condition template on the stored molecule at the cell of the condition's first row,
   MolecularCrystal.analyze_crystal_batch); a mol_energy further than the bar E_TOL + E_REL |E| (x
   noised_prior.UMA_TOL_SCALE on uma; no looser than the load check's Modeller.STORE_FILE_E_TOL + STORE_FILE_E_REL |E|)
   from the stored E makes the condition a candidate.
   Mirror screen: on a near-mirror-symmetric molecule only a few rows of a mirrored condition miss the bar, so a sample
   can pass. Every other condition of a frame-ambiguous molecule (frame_ambiguous: the standard frame's smallest
   overlap below OVERLAP_GATE, or degenerate moments, the two cases where correct_Ip_directions' sign rule can fail) is
   scored on --screen_rows rows (the lowest and a seeded sample) on the stored molecule and on its three
   principal-plane mirrors (screen_rule). It is a candidate when the stored molecule's median |live - stored E|
   exceeds SCREEN_FLOOR x the lowest row's bar (below it any frame's median is float noise) and either a mirror's
   median is at most 1 / FIT_GAIN of it or the molecule is a symmetric top (its degenerate axes are arbitrary: store_dec04's
   search frames of FBVSCTWKZASGDT are turned by 0.02-0.03 deg about the unique axis, with or without a mirror, which
   no principal-plane mirror reproduces), or when a screened row misses the bar on the
   stored molecule. Every other condition of a candidate's molecule is then re-scored on its check rows (the lowest row and a seeded sample
   of --sample others, all of them when it holds fewer) and is a candidate when one misses.
2. frame search: a candidate transform T in O(3) says the search scored T (M - c) + c for the stored molecule M (any
   centre c: the builder recentres the molecule). The candidates, in M's principal frame (unit-mass inertia of the heavy
   atoms; all atoms below 3 heavy atoms):
     a. transforms accepted for another condition of the same molecule;
     b. the seven sign changes of the principal axes (three reflections through a principal plane, three half-turns,
        the inversion);
     c. only when none of a, b is accepted and two principal moments lie within DEGENERATE_REL x the largest moment of
        each other (their axes are then arbitrary): rotations by theta about the remaining (unique) axis u composed
        with each of I, sigma_h, sigma_v, sigma_h sigma_v (sigma_h reflects through the plane normal to u, sigma_v
        through a plane containing u), theta scanned at SCAN_STEP_DEG on the first SCAN_ROWS check rows (objective:
        the largest |live - stored E|), then refined around the SCAN_KEEP best angles by REFINE_ROUNDS rounds of
        21-point grids, each a tenth of the last.
   Each candidate is screened by scoring the condition's check rows on T M; candidates are taken in ascending order of
   their largest gap, and one that reproduces every check row within the bar is tested as step 3 writes it, on the
   same rows, and accepted when every one is written and reproduces its stored E within the bar (on a near-symmetric
   molecule several T can pass; each gives crystals that reproduce the stored energies). A candidate condition with no
   accepted T is left untouched and listed as unrepaired, with whether the stored frame reproduces its check rows other
   than the lowest (a lone float miss) or not.
3. rewrite: the builder places the molecule's recentred coordinates m, rotated by the orientation R, at the centroid t
   (handedness +1), so a stored row is the crystal with asymmetric-unit atoms R T m + t (L, A the cell). Proper T: the
   same crystal is (M; L, A, t, R T). Improper T: R T is improper; the crystal's inversion image, atoms -R T m - t, is
   (M; L, A, -t, -R T) with -R T proper. It is the same crystal in a centrosymmetric group, and in a Sohncke group whose
   symmetry translations are 0 or 1/2 (P2_12_12_1) its enantiomorph, with the same cell and the same exp-6 energy (a
   function of interatomic distances). The new chart point is FDCoordinates.from_params at handedness +1 (canonicalised
   onto the +1 sheet) at the condition's space group and rounded molecule radius; its log_ref is the chart's log
   reference at the float32 point clamped into the open box [-1 + FD_OPEN_EPS, 1 - FD_OPEN_EPS], as
   MolecularCrystal.fd_rows_to_params and store_file.open_box_log_ref read it. Every finite row of an accepted condition
   is rewritten and re-scored. The condition is kept as stored (listed as unrepaired) unless the rewrite's median
   |live - stored E| over its rows is at most 1 / FIT_GAIN of the stored frame's: on a near-mirror-symmetric molecule a
   lone float miss can make a candidate of a condition that both frames fit. A row is refused when its stored point is
   not at handedness +1, from_params refuses its image, the new point does not map back at handedness +1, or its live
   score misses the stored E (bar) or the stored-terms log R (LOG_R_TOL nats). A refused row keeps
   its point and gets E = NaN, so store_file.finite_rows drops it at load. E, packing, group, condition, keys,
   molecules, split and E_min are kept.
4. write: OUT (a new file; never an existing one) in the input's format, record = the input's record plus
   'frame_repair' (inputs, counts, commit, the repaired conditions), and OUT with suffix .json: per condition key,
   space group, the transform (kind, mirror axis or rotation angle, matrix), rows rewritten and refused, the largest
   |live - stored E| and |live - stored-terms log R| after the repair; the unrepaired candidates with their gaps."""
import argparse
import contextlib
import datetime
import hashlib
import json
import math
import os
import subprocess
import sys
import time

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import store_file as SF  # noqa: E402

F64 = torch.float64
#: rows per pass over the file's row columns
CHUNK = 4_000_000
#: two principal moments within this share of the largest moment count as degenerate (their axes are arbitrary)
DEGENERATE_REL = 1e-2
SCAN_STEP_DEG, SCAN_ROWS, SCAN_KEEP, REFINE_ROUNDS = 1.0, 4, 4, 6
#: a condition is rewritten only when the rewrite's median |live - stored E| over its rows is at most 1 / FIT_GAIN of
#: the stored frame's
FIT_GAIN = 2.0
#: this tool's bars (kJ/mol, share of |E|, nats): no looser than the trainer's load check (train.py::Modeller
#: STORE_FILE_E_TOL, STORE_FILE_E_REL, STORE_CURRENCY_TOL), held at 0.01 to catch the few-row misses of a mirrored
#: condition on a near-symmetric molecule; copied so this module does not import the trainer
E_TOL, E_REL, LOG_R_TOL = 1e-2, 1e-5, 1e-2
#: a molecule is frame-ambiguous when its standard frame's smallest |overlap| lies below this (correct_Ip_directions'
#: own threshold is 1e-5) or two of its principal moments are degenerate (degenerate_axes)
OVERLAP_GATE = 1e-4
#: the mirror screen's median rules need the stored molecule's median |live - stored E| above this share of the bar
#: (float noise of a right frame: median 0.006 of the bar, 99.9% below 0.03, on store_dec04's 49,764 screened
#: conditions)
SCREEN_FLOOR = 2e-2


def _say(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- geometry
def principal_frame(mol):
    """(V [3, 3] float64 principal axes as columns, ascending moment; moments [3]; centre [3]) of a MolData: the
    unit-mass inertia of its heavy atoms about their centroid (all atoms when fewer than 3 are heavy)."""
    pos, z = mol.pos.double(), torch.as_tensor(mol.z).reshape(-1)
    pts = pos[z > 1] if int((z > 1).sum()) >= 3 else pos
    c = pts.mean(0)
    p = pts - c
    inertia = torch.eye(3, dtype=F64) * (p * p).sum() - p.T @ p
    w, V = torch.linalg.eigh(inertia)
    return V, w, c


def transform_molecule(mol, T, centre):
    """A copy of the MolData with positions T (pos - centre) + centre."""
    m = mol.clone()
    m.pos = ((mol.pos.double() - centre) @ T.T + centre).to(mol.pos.dtype)
    return m


def axis_rotation(u, theta):
    """[3, 3] float64 rotation by theta (radians) about the unit vector u (Rodrigues)."""
    u = u / u.norm()
    K = torch.tensor([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]], dtype=F64)
    return torch.eye(3, dtype=F64) + math.sin(theta) * K + (1 - math.cos(theta)) * K @ K


def reflection(n):
    n = n / n.norm()
    return torch.eye(3, dtype=F64) - 2 * torch.outer(n, n)


def sign_changes(V):
    """[(label, T)] the seven non-identity sign changes of the principal axes (columns of V), as matrices."""
    out = []
    for e in ((-1, 1, 1), (1, -1, 1), (1, 1, -1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1), (-1, -1, -1)):
        flips = [i for i in range(3) if e[i] < 0]
        kind = {1: 'mirror', 2: 'half_turn', 3: 'inversion'}[len(flips)]
        axis = [i for i in range(3) if e[i] > 0][0] if kind == 'half_turn' else flips[0]
        label = dict(kind=kind, axis=axis) if kind != 'inversion' else dict(kind=kind)
        out.append((label, V @ torch.diag(torch.tensor(e, dtype=F64)) @ V.T))
    return out


def degenerate_axes(moments):
    """Indices of the principal axes whose two complementary moments lie within DEGENERATE_REL x the largest moment."""
    m = moments.double()
    top = float(m.abs().max())
    out = []
    for i in range(3):
        j, k = [x for x in range(3) if x != i]
        if top > 0 and abs(float(m[j] - m[k])) <= DEGENERATE_REL * top:
            out.append(i)
    return out


def frame_ambiguous(mols, chunk=4096):
    """(ambiguous [len(mols)] bool, degenerate [len(mols)] bool) per MolData. degenerate: principal_frame's moments
    have a degenerate pair (degenerate_axes), or it has fewer than 3 heavy atoms; its standard frame's in-plane axes
    are then arbitrary up to float error. ambiguous: degenerate, or the smallest |overlap| of its principal axes with
    the reference direction, as geometry_utils.batch_molecule_principal_axes_torch computes them (float32, heavy
    atoms), is below OVERLAP_GATE."""
    from mxtaltools.common.geometry_utils import (batch_get_furthest_node_vector, center_batch, get_overlaps,
                                                  scatter_compute_Ip)
    from mxtaltools.dataset_utils.utils import collate_data_list
    out = torch.zeros(len(mols), dtype=torch.bool)
    deg = torch.zeros(len(mols), dtype=torch.bool)
    for a in range(0, len(mols), chunk):
        idx = list(range(a, min(len(mols), a + chunk)))
        heavy = torch.tensor([int((torch.as_tensor(mols[i].z).reshape(-1) > 1).sum()) for i in idx])
        few = heavy < 3
        for j in torch.nonzero(few).flatten().tolist():
            out[idx[j]] = deg[idx[j]] = True
        keep = [i for j, i in enumerate(idx) if not bool(few[j])]
        if not keep:
            continue
        b = collate_data_list([mols[i].clone() for i in keep])
        n = b.num_graphs
        coords = center_batch(b.pos.float(), b.batch, n, b.num_atoms, center_on_heavy_atoms=True, atom_types=b.z)
        mask = b.z > 1
        Ip, _, _ = scatter_compute_Ip(coords[mask], b.batch[mask])
        direction = batch_get_furthest_node_vector(coords[mask], b.batch[mask], n)
        ov, _ = get_overlaps(Ip, direction / torch.linalg.norm(direction, dim=1)[:, None])
        low = ov.abs().min(1).values < OVERLAP_GATE
        for j, i in enumerate(keep):
            deg[i] = bool(degenerate_axes(principal_frame(mols[i])[1]))
            out[i] = bool(low[j]) or bool(deg[i])
    return out, deg


def screen_rule(median, worst, floor, degenerate):
    """(by_mirror, by_turn, by_row) [m] bool candidate masks of the mirror screen (module docstring 1) from its median
    [m, 4] (stored molecule, three mirrors), worst [m] (largest gap / bar on the stored molecule), floor [m] (kJ/mol)
    and degenerate [m] (the condition's molecule is a symmetric top)."""
    above = median[:, 0] > floor
    by_mirror = (median[:, 1:].min(1).values * FIT_GAIN <= median[:, 0]) & above
    by_turn = above & degenerate & ~by_mirror
    by_row = ~(worst <= 1) & ~by_mirror & ~by_turn
    return by_mirror, by_turn, by_row


def scan_families(V, i):
    """[(name, F)] the four transforms composed with rotations about principal axis i (module docstring 2c)."""
    u, w = V[:, i], V[:, [x for x in range(3) if x != i][0]]
    sh, sv = reflection(u), reflection(w)
    return [('rotation', torch.eye(3, dtype=F64)), ('rotation_sigma_h', sh), ('rotation_sigma_v', sv),
            ('rotation_sigma_h_sigma_v', sh @ sv)]


def rewrite_params(params, T):
    """[n, 12] float64 cell parameters, on the stored molecule, of the crystals that stored rows `params` [n, 12]
    (handedness +1) describe on the molecule T M: proper T -> orientation R T; improper T -> the inversion image,
    centroid -t and orientation -R T (module docstring 3)."""
    from mxtaltools.common.geometry_utils import rotmat2rotvec_stable, rotvec2rotmat
    p = torch.as_tensor(params, dtype=F64).clone()
    RT = rotvec2rotmat(p[:, 9:12]) @ torch.as_tensor(T, dtype=F64)
    if float(torch.linalg.det(torch.as_tensor(T, dtype=F64))) > 0:
        p[:, 9:12] = rotmat2rotvec_stable(RT)
    else:
        p[:, 6:9] = -p[:, 6:9]
        p[:, 9:12] = rotmat2rotvec_stable(-RT)
    return p


def rewrite_rows(s, sg, radius, T, device=None):
    """(s_new [n, CHART_WIDTH] float32, log_ref [n] float32, ok [n] bool, status [n] str) of stored chart points s
    [n, CHART_WIDTH] of one space group sg at molecule radius `radius` [n] rewritten for transform T (module docstring
    3). Rows not ok keep s and log_ref 0; status names why."""
    from energies.fd_coordinates import FDCoordinates
    from energies.molecular_crystal import FD_OPEN_EPS
    s = torch.as_tensor(s).float()
    n = s.shape[0]
    radius = torch.as_tensor(radius, dtype=F64).reshape(-1)
    sgs = torch.full((n,), int(sg), dtype=torch.long)
    s_new, log_ref = s.clone(), torch.zeros(n)
    ok, status = torch.zeros(n, dtype=torch.bool), ['stored_off_sheet'] * n
    params, hand, _ = SF.chart_params(s, sgs, radius)
    on = torch.nonzero(hand == 1).flatten()
    if on.numel():
        fc = FDCoordinates(int(sg), SF.rounded_radius(radius[on]))
        fr = fc.from_params(rewrite_params(params[on], T), torch.ones(on.numel()), device=device)
        for a, j in enumerate(on.tolist()):
            status[j] = fr.status[a]
        good = on[fr.ok]
        if good.numel():
            pts = torch.zeros(good.numel(), SF.CHART_WIDTH)
            pts[:, :fc.dim] = fr.s[fr.ok].float()
            _, h_back, _ = SF.chart_params(pts, sgs[good], radius[good])
            _, _, lr = SF.chart_params(pts.double().clamp(-1 + FD_OPEN_EPS, 1 - FD_OPEN_EPS), sgs[good], radius[good])
            back = h_back == 1
            for a, j in enumerate(good.tolist()):
                if not bool(back[a]):
                    status[j] = 'off_sheet_after_rewrite'
            g2 = good[back]
            s_new[g2], log_ref[g2], ok[g2] = pts[back], lr[back].float(), True
    return s_new, log_ref, ok, status


# ---------------------------------------------------------------- scoring
def screened(ef, E):
    E = torch.as_tensor(E).float()
    if getattr(ef, 'implausible_energy_below', None) is not None:
        from energies.molecular_crystal import screen_implausible_energy
        E, _ = screen_implausible_energy(E, ef.implausible_energy_below)
    return E


def score(ef, temperature, s, sg, tmpl, tidx, device, batch=512):
    """(live mol_energy [n] float64, live log R [n] float64) of chart points s [n, CHART_WIDTH] of space groups sg [n]
    on templates tmpl.subsample_new_batch(tidx), as Modeller._load_store_file scores them. Halves the batch on a CUDA
    out-of-memory error."""
    s, sg, tidx = torch.as_tensor(s), torch.as_tensor(sg).long().reshape(-1), torch.as_tensor(tidx).long().reshape(-1)
    n = s.shape[0]
    out_e, out_lr = [], []
    i, B = 0, int(batch)
    ctx = ef.allow_unreferenced if hasattr(ef, 'allow_unreferenced') else contextlib.nullcontext
    while i < n:
        j = min(n, i + B)
        try:
            x = SF.pack(ef.fd_layout, s[i:j], sg[i:j]).to(device)
            mol = tmpl.subsample_new_batch(tidx[i:j]).to(device)
            with torch.no_grad(), ctx():
                en, b = ef.analyze_crystal_batch(x, mol, temperature * torch.ones(j - i, device=device),
                                                 return_batch=True)
        except torch.OutOfMemoryError:
            if B == 1:
                raise
            torch.cuda.empty_cache()
            B = max(1, B // 2)
            continue
        out_e.append(torch.as_tensor(b.mol_energy).double().flatten().cpu())
        out_lr.append((-en.detach() / temperature).double().flatten().cpu())
        i = j
    if not out_e:
        return torch.zeros(0, dtype=F64), torch.zeros(0, dtype=F64)
    return torch.cat(out_e), torch.cat(out_lr)


def stored_log_r(ef, temperature, E, packing, log_ref, mol_volume):
    """[n] float64 log R the trainer rebuilds from a row's stored terms (store_file.row_terms, log_r_from_terms)."""
    E = screened(ef, E)
    terms = SF.row_terms(ef, E, packing, log_ref, mol_volume)
    return ef.log_r_from_terms(E, terms, math.log10(temperature)).double()


# ---------------------------------------------------------------- the file
def scan_file(data):
    """(lowest [K] long: each condition's lowest-E finite row, n where none; first [K] long: its first row; finite
    [n] bool) in two passes over the row columns."""
    cond = torch.as_tensor(data['condition'])
    n, K = cond.numel(), len(data['keys'])
    minE = torch.full((K,), float('inf'))
    first = torch.full((K,), n, dtype=torch.long)
    finite = torch.zeros(n, dtype=torch.bool)
    for a in range(0, n, CHUNK):
        b = min(n, a + CHUNK)
        c = cond[a:b].long()
        fin = SF.finite_rows({k: data[k][a:b] for k in ('s', 'E', 'log_ref', 'packing')})
        finite[a:b] = fin
        E = data['E'][a:b].float()
        minE.scatter_reduce_(0, c, torch.where(fin, E, torch.full_like(E, float('inf'))), reduce='amin')
        first.scatter_reduce_(0, c, torch.arange(a, b), reduce='amin', include_self=True)
    lowest = torch.full((K,), n, dtype=torch.long)
    for a in range(0, n, CHUNK):
        b = min(n, a + CHUNK)
        c = cond[a:b].long()
        hit = finite[a:b] & (data['E'][a:b].float() == minE[c])
        lowest.scatter_reduce_(0, c[hit], torch.arange(a, b)[hit], reduce='amin', include_self=True)
    return lowest, first, finite


def rows_of(data, keys, finite):
    """{key: [m] long finite row indices of that condition, ascending} for the key indices `keys`."""
    cond = torch.as_tensor(data['condition'])
    keys = torch.as_tensor(keys).long()
    found = []
    for a in range(0, cond.numel(), CHUNK):
        b = min(cond.numel(), a + CHUNK)
        c = cond[a:b].long()
        hit = torch.nonzero(torch.isin(c, keys) & finite[a:b]).flatten()
        found.append(torch.stack([c[hit], hit + a], 1))
    found = torch.cat(found) if found else torch.zeros(0, 2, dtype=torch.long)
    return {int(k): found[found[:, 0] == k, 1] for k in keys.tolist()}


def sample_rows(data, finite, lowest, m, seed):
    """[K, m] long: per condition, m finite rows drawn uniformly by rank among its finite rows (seeded, with
    replacement), n (the row count) where none is drawn or the draw is the lowest row (`lowest` [K])."""
    cond = torch.as_tensor(data['condition'])
    n, K = cond.numel(), len(data['keys'])
    out = torch.full((K, int(m)), n, dtype=torch.long)
    if int(m) <= 0:
        return out
    nfin = torch.zeros(K, dtype=torch.long)
    for a in range(0, n, CHUNK):
        nfin.scatter_add_(0, cond[a:a + CHUNK].long(), finite[a:a + CHUNK].long())
    g = torch.Generator().manual_seed(int(seed))
    ranks = (torch.rand(K, int(m), generator=g, dtype=F64) * nfin[:, None]).floor().long()
    running = torch.zeros(K, dtype=torch.long)
    for a in range(0, n, CHUNK):
        b = min(n, a + CHUNK)
        idx = torch.nonzero(finite[a:b]).flatten()
        c = cond[a:b].long()[idx]
        order = torch.argsort(c, stable=True)
        cs, rs = c[order], idx[order] + a
        rank = running[cs] + torch.arange(cs.numel()) - torch.searchsorted(cs, cs)
        for j in range(int(m)):
            hit = rank == ranks[cs, j]
            out[cs[hit], j] = rs[hit]
        running += torch.bincount(c, minlength=K)
    out[out == lowest[:, None]] = n
    return out


def templates(data, keys, first, mols=None):
    """Collated condition templates of the key indices `keys` (store_file.condition_templates' construction from the
    precomputed first rows), on `mols` [len(keys)] MolData when given, else the stored molecules."""
    keys = torch.as_tensor(keys).long()
    sg, radius = SF.key_space_groups(data)[keys], SF.key_radius(data)[keys]
    params, _, _ = SF.chart_params(data['s'][first[keys]], sg, radius)
    if mols is None:
        mols = [data['molecules'][int(data['mol_of_key'][int(k)])] for k in keys.tolist()]
    return SF.crystal_rows(mols, sg.tolist(), params, [str(data['keys'][int(k)][0]) for k in keys.tolist()])


# ---------------------------------------------------------------- repair
class _Ctx:
    def __init__(self, data, ef, temperature, device, batch, e_scale):
        self.data, self.ef, self.T = data, ef, temperature
        self.device, self.batch, self.e_scale = device, batch, e_scale
        self.sg, self.radius = SF.key_space_groups(data), SF.key_radius(data)
        self.mol_volume = SF.key_mol_volume(data)

    def bar(self, E):
        return self.e_scale * (E_TOL + E_REL * torch.as_tensor(E).double().abs())

    def screen(self, k, first, mol, centre, Ts, rows):
        """[len(Ts), len(rows)] float64 |live - stored E| of stored rows `rows` of condition k scored on T mol."""
        data = self.data
        mols = [transform_molecule(mol, T, centre) for T in Ts]
        tm = templates(data, torch.full((len(Ts),), k, dtype=torch.long), first, mols)
        s = data['s'][rows]
        nT, nr = len(Ts), rows.numel()
        live, _ = score(self.ef, self.T, s.repeat(nT, 1), self.sg[k].repeat(nT * nr), tm,
                        torch.arange(nT).repeat_interleave(nr), self.device, self.batch)
        E = screened(self.ef, data['E'][rows]).double()
        return (live.reshape(nT, nr) - E[None, :]).abs()

    def written(self, k, tmpl_k, rows, T):
        """(s_new, log_ref, ok, status, E gap, log R gap) of rows `rows` of condition k rewritten for T and scored on
        the stored molecule (tmpl_k: its template, one graph); gaps inf where not ok."""
        data = self.data
        n = rows.numel()
        s_new, lr_new, ok, status = rewrite_rows(data['s'][rows], int(self.sg[k]), self.radius[k].repeat(n), T,
                                                 self.device)
        e_gap = torch.full((n,), float('inf'), dtype=F64)
        lr_gap = torch.full((n,), float('inf'), dtype=F64)
        idx = torch.nonzero(ok).flatten()
        if idx.numel():
            live, live_lr = score(self.ef, self.T, s_new[idx], self.sg[k].repeat(idx.numel()), tmpl_k,
                                  torch.zeros(idx.numel(), dtype=torch.long), self.device, self.batch)
            E = screened(self.ef, data['E'][rows[idx]]).double()
            ref_lr = stored_log_r(self.ef, self.T, data['E'][rows[idx]], data['packing'][rows[idx]], lr_new[idx],
                                  self.mol_volume[k].repeat(idx.numel()))
            e_gap[idx], lr_gap[idx] = (live - E).abs(), (live_lr - ref_lr).abs()
        return s_new, lr_new, ok, status, e_gap, lr_gap

    def mirror_screen(self, keys, rows, first):
        """(median [len(keys), 4] float64 |live - stored E| over each condition's rows on the stored molecule (column
        0) and on its three principal-plane mirrors (columns 1-3); worst [len(keys)] float64 largest |live - stored
        E| / bar on the stored molecule) of conditions `keys` [m] on their rows `rows` [m, r] (n = the row count where
        absent)."""
        data = self.data
        n = int(torch.as_tensor(data['condition']).numel())
        mols, frames = [], {}
        for k in keys.tolist():
            mi = int(data['mol_of_key'][k])
            if mi not in frames:
                M = data['molecules'][mi]
                V, _, c = principal_frame(M)
                frames[mi] = [M] + [transform_molecule(M, reflection(V[:, i]), c) for i in range(3)]
            mols += frames[mi]
        kk = keys.repeat_interleave(4)
        sg, radius = self.sg[kk], self.radius[kk]
        params, _, _ = SF.chart_params(data['s'][first[kk]], sg, radius)
        tmpl = SF.crystal_rows(mols, sg.tolist(), params, [str(data['keys'][int(k)][0]) for k in kk.tolist()])
        valid = rows < n
        ci = torch.arange(keys.numel())[:, None].expand_as(rows)[valid]
        r = rows[valid]
        tidx = (4 * ci[None, :] + torch.arange(4)[:, None]).flatten()
        live, _ = score(self.ef, self.T, data['s'][r].repeat(4, 1), self.sg[keys][ci].repeat(4), tmpl, tidx,
                        self.device, self.batch)
        E = screened(self.ef, data['E'][r]).double()
        gap = torch.nan_to_num((live.reshape(4, -1) - E[None, :]).abs(), nan=math.inf)
        median = torch.full((keys.numel(), 4), math.inf, dtype=F64)
        worst = torch.zeros(keys.numel(), dtype=F64)
        bar = self.bar(data['E'][r])
        order = torch.argsort(ci, stable=True)
        counts = torch.bincount(ci, minlength=keys.numel()).tolist()
        for i, part in enumerate(torch.split(order, counts)):
            if part.numel():
                median[i] = gap[:, part].median(1).values
                worst[i] = float((gap[0, part] / bar[part]).max())
        return median, worst

    def passes(self, k, rows, e_gap, lr_gap):
        return (e_gap <= self.bar(self.data['E'][rows])) & (lr_gap <= LOG_R_TOL)


def _matrix(T):
    return [[round(float(v), 10) for v in r] for r in T]


def check_rows(finite_rows, lowest_row, sample, seed, k):
    """[1 + m] long: a condition's lowest row, then a seeded sample of m = min(sample, others) of its other finite rows
    (seed + key index), ascending."""
    others = finite_rows[finite_rows != lowest_row]
    g = torch.Generator().manual_seed(int(seed) + int(k))
    pick = others[torch.randperm(others.numel(), generator=g)[:int(sample)]].sort().values
    return torch.cat([torch.tensor([int(lowest_row)]), pick])


def find_transform(cx, k, first, check, cache):
    """(accepted (label, T) or None, diagnostics dict) of candidate condition k on its check rows `check` (lowest row
    first; module docstring 2)."""
    data = cx.data
    mi = int(data['mol_of_key'][k])
    mol = data['molecules'][mi]
    V, moments, centre = principal_frame(mol)
    tmpl_k = templates(data, torch.tensor([k]), first)
    bar = cx.bar(data['E'][check])
    diag = dict(moments=[float(m) for m in moments], check_rows=int(check.numel()), tried=0)

    def accept(cands):
        """The first candidate, in ascending order of its largest screen gap over the check rows, whose screen
        reproduces every check row and whose written rows do too."""
        if not cands:
            return None
        gaps = cx.screen(k, first, mol, centre, [T for _, T in cands], check)
        diag['tried'] += len(cands)
        worst = gaps.max(1).values
        diag['best_screen_gap'] = min(diag.get('best_screen_gap', math.inf), float(worst.min()))
        fits = (gaps <= bar[None, :]).all(1)
        for j in torch.argsort(worst).tolist():
            if not bool(fits[j]):
                continue
            label, T = cands[j]
            _, _, ok, _, e_gap, lr_gap = cx.written(k, tmpl_k, check, T)
            if bool(ok.all()) and bool(cx.passes(k, check, e_gap, lr_gap).all()):
                return dict(label, check_max_E_gap=float(e_gap.max()), check_max_logR_gap=float(lr_gap.max())), T
        return None

    found = accept(list(cache.get(mi, [])) + sign_changes(V))
    if found is None:
        for i in degenerate_axes(moments):
            fams = scan_families(V, i)
            rows = check[:SCAN_ROWS]
            thetas = torch.arange(0.0, 360.0, SCAN_STEP_DEG, dtype=F64)
            Ts, tags = [], []
            for fi, (_, F) in enumerate(fams):
                for th in thetas.tolist():
                    Ts.append(axis_rotation(V[:, i], math.radians(th)) @ F)
                    tags.append((fi, th))
            obj = cx.screen(k, first, mol, centre, Ts, rows).max(1).values
            seeds = []
            for j in torch.argsort(obj).tolist():
                fi, th = tags[j]
                if all(f != fi or abs((th - t + 180) % 360 - 180) > 3 * SCAN_STEP_DEG for f, t in seeds):
                    seeds.append((fi, th))
                if len(seeds) >= SCAN_KEEP:
                    break
            refined = []
            for fi, th in seeds:
                step = SCAN_STEP_DEG
                for _ in range(REFINE_ROUNDS):
                    grid = torch.linspace(th - step, th + step, 21, dtype=F64)
                    Tg = [axis_rotation(V[:, i], math.radians(float(x))) @ fams[fi][1] for x in grid]
                    o = cx.screen(k, first, mol, centre, Tg, rows).max(1).values
                    th, step = float(grid[int(o.argmin())]), step / 10
                refined.append((dict(kind=fams[fi][0], axis=i, angle_deg=th % 360),
                                axis_rotation(V[:, i], math.radians(th)) @ fams[fi][1]))
            found = accept(refined)
            if found is not None:
                break
    if found is None:
        e_id = cx.screen(k, first, mol, centre, [torch.eye(3, dtype=F64)], check)[0]
        diag['stored_frame_reproduces_sample'] = bool((e_id[1:] <= bar[1:]).all())
        diag['stored_frame_lowest_gap'] = float(e_id[0])
        return None, diag
    label, T = found
    cache.setdefault(mi, [])
    if not any(torch.allclose(T, T2, atol=1e-9) for _, T2 in cache[mi]):
        cache[mi].append(({kk: v for kk, v in label.items() if kk in ('kind', 'axis', 'angle_deg')}, T))
    return (label, T), diag


def repair(data, ef, temperature, device='cpu', sample=16, classify_rows=3, screen_rows=8, seed=0, batch=512,
           e_scale=1.0, log=_say):
    """(the repaired store-file dict, report dict) of a store file `data` (module docstring). The input's tensors are
    not modified; the output shares every column it does not change."""
    t0 = time.time()
    cx = _Ctx(data, ef, float(temperature), device, batch, float(e_scale))
    K = len(data['keys'])
    lowest, first, finite = scan_file(data)
    n = int(finite.numel())
    has = torch.nonzero(lowest < n).flatten()
    extra = sample_rows(data, finite, lowest, classify_rows, seed)
    log(f'frame repair: {SF.describe(data)}; {has.numel()} conditions with a finite row; scan {time.time() - t0:.0f} s')

    # 1. classify: the lowest row and classify_rows others of every condition, then the expansion over molecules
    low_gap = torch.full((K,), float('nan'), dtype=F64)
    worst = torch.zeros(K, dtype=F64)          # largest |live - stored E| / bar over the checked rows
    CB = 1024
    for a in range(0, has.numel(), CB):
        kc = has[a:a + CB]
        rows = torch.cat([lowest[kc][:, None], extra[kc]], 1)
        valid = rows < n
        tidx = torch.arange(kc.numel())[:, None].expand_as(rows)[valid]
        r = rows[valid]
        live, _ = score(ef, cx.T, data['s'][r], cx.sg[kc][tidx], templates(data, kc, first), tidx, device, batch)
        E = screened(ef, data['E'][r]).double()
        ratio = (live - E).abs() / cx.bar(data['E'][r])
        worst[kc] = torch.zeros(kc.numel(), dtype=F64).scatter_reduce(0, tidx, torch.nan_to_num(ratio, nan=math.inf),
                                                                       reduce='amax')
        per_key = valid.sum(1)                  # the lowest row (always valid) opens each condition's run in r
        low_gap[kc] = (live - E).abs()[torch.cumsum(per_key, 0) - per_key]
        if (a // CB) % 50 == 0:
            log(f'  classify {a + kc.numel()} of {has.numel()} ({time.time() - t0:.0f} s)')
    low_miss = has[~(low_gap[has] <= cx.bar(data['E'][lowest[has]]))]
    miss = row_miss = has[~(worst[has] <= 1)]
    mok = torch.as_tensor(data['mol_of_key']).long()

    # 1b. mirror screen: every other condition of a frame-ambiguous molecule, screen_rows rows on the stored molecule
    # and on its three principal-plane mirrors
    gate, degenerate = frame_ambiguous(data['molecules'])
    gk = has[gate[mok[has]] & ~torch.isin(has, miss)]
    srows = sample_rows(data, finite, lowest, max(0, int(screen_rows) - 1), int(seed) + 1)
    screen_med = torch.zeros(gk.numel(), 4, dtype=F64)
    screen_worst = torch.zeros(gk.numel(), dtype=F64)
    SB = 256
    for a in range(0, gk.numel(), SB):
        kc = gk[a:a + SB]
        screen_med[a:a + SB], screen_worst[a:a + SB] = cx.mirror_screen(
            kc, torch.cat([lowest[kc][:, None], srows[kc]], 1), first)
        if (a // SB) % 40 == 0:
            log(f'  mirror screen {a + kc.numel()} of {gk.numel()} ({time.time() - t0:.0f} s)')
    floor = SCREEN_FLOOR * cx.bar(data['E'][lowest[gk]])
    by_mirror, by_turn, by_row = screen_rule(screen_med, screen_worst, floor, degenerate[mok[gk]])
    screen_cand = gk[by_mirror | by_turn | by_row]
    log(f'mirror screen: {int(gate.sum())} of {gate.numel()} molecules frame-ambiguous, {gk.numel()} of their '
        f'conditions screened on {screen_rows} rows; {int(by_mirror.sum())} fit a mirror {FIT_GAIN:g}x better, '
        f'{int(by_turn.sum())} of a symmetric top fit above the floor, {int(by_row.sum())} miss a row; {screen_cand.numel()} candidates ({time.time() - t0:.0f} s)')
    miss = torch.cat([miss, screen_cand]).sort().values
    mols = {int(data['mol_of_key'][k]) for k in miss.tolist()}
    sib = has[torch.isin(mok[has], torch.tensor(sorted(mols), dtype=torch.long)) & ~torch.isin(has, miss)]
    log(f'classify: {low_miss.numel()} of {has.numel()} conditions miss on their lowest row, {row_miss.numel()} on it '
        f'or one of {classify_rows} other rows; with the mirror screen {miss.numel()}; {sib.numel()} other conditions '
        f'of those {len(mols)} molecules checked on {sample} rows')
    rows_by = rows_of(data, torch.cat([miss, sib]), finite)
    checks = {k: check_rows(rows_by[k], int(lowest[k]), sample, seed, k) for k in torch.cat([miss, sib]).tolist()}
    sib_miss = []
    for k in sib.tolist():
        c = checks[k]
        live, _ = score(ef, cx.T, data['s'][c], cx.sg[k].repeat(c.numel()), templates(data, torch.tensor([k]), first),
                        torch.zeros(c.numel(), dtype=torch.long), device, batch)
        if not bool(((live - screened(ef, data['E'][c]).double()).abs() <= cx.bar(data['E'][c])).all()):
            sib_miss.append(k)
    cand = sorted(miss.tolist() + sib_miss)
    log(f'classify: {len(sib_miss)} of them miss; {len(cand)} candidate conditions ({time.time() - t0:.0f} s)')

    # 2. frame search
    cache, accepted, unrepaired = {}, {}, []
    for k in cand:
        found, diag = find_transform(cx, k, first, checks[k], cache)
        key = data['keys'][k]
        if found is None:
            unrepaired.append(dict(identifier=str(key[0]), sg=int(key[1]), z_prime=int(key[2]), key_index=k,
                                   lowest_row=int(lowest[k]), lowest_gap=float(low_gap[k]), **diag))
            log(f'  unrepaired {key}: lowest-row gap {float(low_gap[k]):.3g} kJ/mol; {diag}')
        else:
            accepted[k] = (found, diag)

    # 3. rewrite
    s_out = torch.as_tensor(data['s']).clone()
    lr_out = torch.as_tensor(data['log_ref']).clone()
    E_out = None
    per, n_written, n_refused = [], 0, 0
    for k, ((label, T), diag) in accepted.items():
        rows = rows_by[k]
        tmpl_k = templates(data, torch.tensor([k]), first)
        mol = data['molecules'][int(data['mol_of_key'][k])]
        before = torch.nan_to_num(cx.screen(k, first, mol, principal_frame(mol)[2], [torch.eye(3, dtype=F64)], rows)[0],
                                  nan=math.inf)
        miss_before = int((~(before <= cx.bar(data['E'][rows]))).sum())
        s_new, lr_new, ok, status, e_gap, lr_gap = cx.written(k, tmpl_k, rows, T)
        good = ok & cx.passes(k, rows, e_gap, lr_gap)
        med_before, med_after = float(before.median()), float(torch.nan_to_num(e_gap, nan=math.inf).median())
        key = data['keys'][k]
        if not med_after * FIT_GAIN <= med_before:   # the stored frame fits as well: its misses are not a frame's
            unrepaired.append(dict(identifier=str(key[0]), sg=int(key[1]), z_prime=int(key[2]), key_index=k,
                                   lowest_row=int(lowest[k]), lowest_gap=float(low_gap[k]), **diag,
                                   reason='the stored frame fits as well', rows=int(rows.numel()),
                                   rows_missing_stored_frame=miss_before, median_E_gap_stored_frame=med_before,
                                   transform_found=dict(label, matrix=_matrix(T)), median_E_gap_transform=med_after))
            log(f'  kept {key}: stored frame median gap {med_before:.3g}, {label.get("kind")} {med_after:.3g} kJ/mol; '
                f'{miss_before} of {rows.numel()} rows miss in the stored frame')
            continue
        s_out[rows[good]] = s_new[good]
        lr_out[rows[good]] = lr_new[good]
        bad = rows[~good]
        if bad.numel():
            if E_out is None:
                E_out = torch.as_tensor(data['E']).clone()
            E_out[bad] = float('nan')
        n_written += int(good.sum())
        n_refused += int(bad.numel())
        why = {}
        for j in torch.nonzero(~good).flatten().tolist():
            w = status[j] if not bool(ok[j]) else 'score_miss'
            why[w] = why.get(w, 0) + 1
        per.append(dict(identifier=str(key[0]), sg=int(key[1]), z_prime=int(key[2]), key_index=k,
                        transform=dict(label, det=round(float(torch.linalg.det(T))), matrix=_matrix(T)),
                        rows=int(rows.numel()), rows_missing_stored_frame=miss_before,
                        median_E_gap_stored_frame=med_before, median_E_gap_after=med_after,
                        rows_rewritten=int(good.sum()), rows_refused=int(bad.numel()),
                        refused_by=why, lowest_gap_before=float(low_gap[k]),
                        max_E_gap_after=float(e_gap[good].max()) if bool(good.any()) else None,
                        max_logR_gap_after=float(lr_gap[good].max()) if bool(good.any()) else None,
                        moments=diag['moments']))
        where = {kk: v for kk, v in label.items() if kk in ('axis', 'angle_deg')}
        log(f'  repaired {key}: {label.get("kind")} {where}'
            f'; {int(good.sum())} of {rows.numel()} rows rewritten, worst E gap '
            f'{per[-1]["max_E_gap_after"]}, log R gap {per[-1]["max_logR_gap_after"]}')

    out = dict(data)
    out['s'], out['log_ref'] = s_out, lr_out
    if E_out is not None:
        out['E'] = E_out
    counts = dict(conditions=K, conditions_scored=int(has.numel()), lowest_row_misses=int(low_miss.numel()),
                  classify_row_misses=int(row_miss.numel()), frame_ambiguous_molecules=int(gate.sum()),
                  degenerate_molecules=int(degenerate.sum()), screened_conditions=int(gk.numel()),
                  screen_mirror_fits=int(by_mirror.sum()), screen_symmetric_top_fits=int(by_turn.sum()),
                  screen_row_misses=int(by_row.sum()), sibling_conditions_checked=int(sib.numel()),
                  sibling_misses=len(sib_miss), candidates=len(cand),
                  repaired=len(per), unrepaired=len(unrepaired), rows_rewritten=n_written, rows_refused=n_refused,
                  molecules_repaired=len({p['identifier'] for p in per}))
    report = dict(counts=counts, bars=dict(E_tol=E_TOL * cx.e_scale, E_rel=E_REL * cx.e_scale, log_R_tol=LOG_R_TOL),
                  sample=int(sample), classify_rows=int(classify_rows), screen_rows=int(screen_rows), seed=int(seed),
                  fit_gain=FIT_GAIN, overlap_gate=OVERLAP_GATE, screen_floor=SCREEN_FLOOR,
                  repaired=per, unrepaired=unrepaired,
                  seconds=round(time.time() - t0, 1))
    log(f'frame repair: {counts} ({time.time() - t0:.0f} s)')
    return out, report


# ---------------------------------------------------------------- CLI
def _git(args):
    try:
        return subprocess.check_output(['git', '-C', HERE] + args, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('store')
    ap.add_argument('--config', required=True, help='the training config whose energy scores the file')
    ap.add_argument('--out', required=True, help='the repaired store file (must not exist)')
    ap.add_argument('--sample', type=int, default=16)
    ap.add_argument('--classify_rows', type=int, default=3)
    ap.add_argument('--screen_rows', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--gpu_fraction', type=float, default=0.6)
    ap.add_argument('--batch', type=int, default=512)
    a = ap.parse_args(argv)
    out_path, report_path = os.path.abspath(a.out), os.path.splitext(os.path.abspath(a.out))[0] + '.json'
    if os.path.abspath(a.store) == out_path or os.path.exists(out_path) or os.path.exists(report_path):
        raise SystemExit(f'{out_path} or {report_path} exists (or is the input): this tool writes new files only')
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', torch.get_num_threads())))
    if str(a.device).startswith('cuda'):
        torch.cuda.set_per_process_memory_fraction(a.gpu_fraction, device=torch.device(a.device).index or 0)
    import noised_prior
    from energies.molecular_crystal import MolecularCrystal
    from train import Modeller, energy_function_kwargs
    from utils import get_train_args
    if (Modeller.STORE_FILE_E_TOL < E_TOL or Modeller.STORE_FILE_E_REL < E_REL
            or Modeller.STORE_CURRENCY_TOL < LOG_R_TOL):
        raise SystemExit('the trainer load check is stricter than E_TOL, E_REL, LOG_R_TOL: tighten them to match')
    args = get_train_args(['--config', a.config])
    ef = MolecularCrystal(**energy_function_kwargs(args, a.device))
    data = SF.load(a.store)
    if data is None:
        raise SystemExit(f'{a.store} is not a store file')
    e_scale = noised_prior.UMA_TOL_SCALE if args.energy_function == 'uma' else 1.0
    out, report = repair(data, ef, float(args.energy_config.temperature), device=a.device, sample=a.sample,
                         classify_rows=a.classify_rows, screen_rows=a.screen_rows,
                         seed=a.seed, batch=a.batch, e_scale=e_scale)
    here = os.path.abspath(__file__)
    prov = dict(created=datetime.datetime.now().isoformat(timespec='seconds'), source=os.path.abspath(a.store),
                source_bytes=os.path.getsize(a.store), config=os.path.abspath(a.config),
                energy_function=args.energy_function, temperature=float(args.energy_config.temperature),
                gfn_commit=_git(['rev-parse', '--short=12', 'HEAD']),
                gfn_script_status=_git(['status', '--porcelain', '--', here]), script_sha256=_sha256(here),
                mxt_commit=_git_mxt(), argv=list(sys.argv if argv is None else argv))
    report = dict(provenance=prov, **report)
    out['record'] = dict(data.get('record') or {}, frame_repair=dict(
        prov, counts=report['counts'], report=os.path.basename(report_path),
        conditions=[(p['identifier'], p['sg'], p['transform']['kind']) for p in report['repaired']]))
    if not SF.is_store_file(out):
        raise RuntimeError('the repaired dict is not a store file')
    torch.save(out, out_path + '.tmp')
    os.replace(out_path + '.tmp', out_path)
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=1, default=str)
    _say(f'wrote {out_path} and {report_path}')
    return 0


def _git_mxt():
    try:
        import mxtaltools
        root = os.path.dirname(os.path.dirname(os.path.abspath(mxtaltools.__file__)))
        return subprocess.check_output(['git', '-C', root, 'rev-parse', '--short=12', 'HEAD'], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


if __name__ == '__main__':
    sys.exit(main())
