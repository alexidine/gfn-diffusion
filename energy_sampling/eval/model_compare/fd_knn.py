"""k nearest neighbours in the glued FD identity distance (MXtalTools crystal_fd.metric.GluedFDMetric, Angstrom) for
large sets of Z' = 1 crystals of one molecule in one space group, without all-to-all distances.

THE SKETCH. Each crystal gets short Euclidean vectors whose distance tracks d(A, B) for nearby pairs, term by term:

    cell      rho / sqrt(12) * logm(G), the Gram matrix's matrix log (off-diagonals x sqrt 2): to first order
              ||logm G_A - logm G_B||_F^2 = tr[(G^-1 dG)^2], so the distance is D_cell
    centroid  per fractional axis k, (L_k / 2 pi) (cos 2 pi t_k, sin 2 pi t_k), L_k the cell length: a short step
              along an axis keeps its length L_k |dt_k| and the periodic wrap is closed (the cell angles' cross terms
              are dropped)
    rotation  2 r_g * the orientation's unit quaternion: |q_A - q_B| = 2 sin(theta / 4) ~ theta / 2, so the distance is
              r_g theta = D_rot to first order

A query crystal is sketched as itself. A database crystal is sketched once per (glued alternative basis, element g of
Gamma+, quaternion sign): the centroid as W t + w and the orientation as Q_W R, the forms d minimises over. The k-d tree
on the database sketches gives candidates; the exact d re-ranks them (GluedFDMetric.distance, on the GPU when given).
The frame rotation P that d applies between two cells is taken as the identity in the sketch, as it is for nearby
cells. A candidate the sketch misses is a true neighbour lost: knn() reports recall against a brute-force check when
asked (check_recall)."""
import math

import numpy as np
import torch

from mxtaltools.crystal_fd.metric import GluedFDMetric, canonical
from mxtaltools.crystal_fd.ops import cell_matrices

F64 = torch.float64


def _quat(R):
    from scipy.spatial.transform import Rotation
    return torch.as_tensor(Rotation.from_matrix(R.reshape(-1, 3, 3).cpu().numpy()).as_quat()).reshape(*R.shape[:-2], 4)


def _cell_sketch(cell, z):
    T = cell_matrices(cell)
    G = T.transpose(1, 2) @ T
    w, V = torch.linalg.eigh(G)
    L = V @ torch.diag_embed(torch.log(w)) @ V.transpose(1, 2)
    rho = (torch.sqrt(torch.linalg.det(G)) / z) ** (1.0 / 3.0)
    s2 = math.sqrt(2.0)
    v = torch.stack([L[:, 0, 0], L[:, 1, 1], L[:, 2, 2], s2 * L[:, 0, 1], s2 * L[:, 0, 2], s2 * L[:, 1, 2]], 1)
    return rho[:, None] / math.sqrt(12.0) * v, T.norm(dim=1)   # lengths: column norms of T


def _cent_sketch(t, lengths):
    a = 2 * math.pi * t
    return torch.cat([lengths / (2 * math.pi) * torch.cos(a), lengths / (2 * math.pi) * torch.sin(a)], 1)


def sketch_query(gm, can):
    """[n, 16] sketches of crystals as themselves"""
    cv, lengths = _cell_sketch(can['cell'].to(F64), gm.z)
    q = _quat(can['R'].to(F64))
    return torch.cat([cv, _cent_sketch(can['t'].to(F64), lengths), 2 * gm.rg * q], 1)


def sketch_db(gm, can):
    """([K, 16] sketches, [K] owner): every crystal once per glued alternative basis, element of Gamma+ and quaternion
    sign"""
    alt = gm.alternatives(can)
    cv, lengths = _cell_sketch(alt['cell'], gm.z)
    T = cell_matrices(alt['cell'])
    from mxtaltools.crystal_fd.ops import cartesian_rotation
    out, owner = [], []
    for g in range(gm.m):
        W, w = gm.W[g].cpu().to(F64), gm.w[g].cpu().to(F64)
        tg = alt['t'] @ W.T + w
        Q = cartesian_rotation(T, W[None].expand(len(T), 3, 3))
        q = _quat(Q @ alt['R'])
        for sign in (1.0, -1.0):
            out.append(torch.cat([cv, _cent_sketch(tg, lengths), 2 * gm.rg * sign * q], 1))
            owner.append(alt['owner'])
    return torch.cat(out), torch.cat(owner)


def distinct_first(owners, n):
    """[q, C] owner ids in sketch order -> [q, n] the first n distinct ids of each row (padded with the row's first id
    when a row has fewer)"""
    q, C = owners.shape
    order = np.argsort(owners, axis=1, kind='stable')
    srt = np.take_along_axis(owners, order, 1)
    first = np.ones_like(srt, dtype=bool)
    first[:, 1:] = srt[:, 1:] != srt[:, :-1]
    pos = np.where(first, order, C)                     # original position of each distinct id's first copy
    pos.sort(1)
    pos = pos[:, :n]
    short = pos >= C
    pos[short] = 0
    return np.take_along_axis(owners, pos, 1)


def knn(params_q, hand_q, params_db, hand_db, sg, rg, k=15, candidates=64, copies_per=8, device='cpu',
        exclude_self=False, cut=None, workers=4):
    """([n_q, k] database indices, [n_q, k] glued FD distances in A) of each query's k nearest database crystals.
    candidates: distinct database crystals per query, the first reached in the sketch (copies_per x candidates nearest
    sketch copies searched), re-ranked by the exact symmetric distance. exclude_self: the query set is the database
    (same order); a crystal is not its own neighbour. cut: pairs farther than cut A come back inf."""
    from scipy.spatial import cKDTree
    gm = GluedFDMetric(int(sg), float(rg), device=device)
    can_q = canonical(int(sg), torch.as_tensor(params_q), torch.as_tensor(hand_q))
    can_db = canonical(int(sg), torch.as_tensor(params_db), torch.as_tensor(hand_db))
    sq = sketch_query(gm, can_q).numpy()
    sd, owner = sketch_db(gm, can_db)
    tree = cKDTree(sd.numpy())
    _, near = tree.query(sq, k=min(candidates * copies_per, len(sd)), workers=workers)
    cand = distinct_first(owner.numpy()[near], candidates + int(exclude_self))
    nq, nc = cand.shape
    Aq, Bq = gm.prepare_glued(can_q)
    Ad, Bd = gm.prepare_glued(can_db)
    ia = torch.repeat_interleave(torch.arange(nq), nc).to(gm.device)
    ib = torch.as_tensor(cand.reshape(-1)).to(gm.device)
    # the symmetric distance (GluedFDMetric.distance): the smaller of the two one-sided minima
    d = torch.minimum(gm.pairs(Aq, ia, Bd, ib, cut=cut), gm.pairs(Ad, ib, Bq, ia, cut=cut))
    d = d.cpu().double().reshape(nq, nc)
    cand = torch.as_tensor(cand)
    dup = torch.zeros_like(cand, dtype=torch.bool)      # padding repeats the row's first id
    srt, order = torch.sort(cand, 1)
    dd = torch.zeros_like(srt, dtype=torch.bool)
    dd[:, 1:] = srt[:, 1:] == srt[:, :-1]
    dup.scatter_(1, order, dd)
    d[dup] = float('inf')
    if exclude_self:
        d[cand == torch.arange(nq)[:, None]] = float('inf')
    v, i = d.topk(k, dim=1, largest=False)
    return torch.gather(cand, 1, i).numpy(), v.numpy()


def brute(params_q, hand_q, params_db, hand_db, sg, rg, k=15, device='cpu'):
    """the exact k nearest by all distances from each query (for checking knn's recall on a small set)"""
    gm = GluedFDMetric(int(sg), float(rg), device=device)
    can_q = canonical(int(sg), torch.as_tensor(params_q), torch.as_tensor(hand_q))
    can_db = canonical(int(sg), torch.as_tensor(params_db), torch.as_tensor(hand_db))
    Aq, Bq = gm.prepare_glued(can_q)
    Ad, Bd = gm.prepare_glued(can_db)
    n = len(params_db)
    out_i, out_d = [], []
    for i in range(len(params_q)):
        d1 = gm.pairs(Aq, torch.full((n,), i, device=gm.device), Bd, torch.arange(n, device=gm.device))
        d2 = gm.pairs(Ad, torch.arange(n, device=gm.device), Bq, torch.full((n,), i, device=gm.device))
        d = torch.minimum(d1, d2).cpu()
        v, j = d.topk(k, largest=False)
        out_i.append(j.numpy()), out_d.append(v.numpy())
    return np.stack(out_i), np.stack(out_d)


def knn_graph(params, hand, sg, rg, k=15, candidates=64, copies_per=8, device='cpu', cut=None, workers=4,
              chunk=1_000_000):
    """The k-nearest-neighbour graph of one set in the glued FD distance: ([n, k] indices, [n, k] distances in A).
    Candidate edges come from the sketch (knn's search, each crystal against the whole set) and are taken in BOTH
    directions, so a pair whose smaller one-sided minimum expands the query's bases (which the database-side sketch does
    not see) is still found from the other end; each distinct pair is scored once with the exact symmetric distance."""
    from scipy.spatial import cKDTree
    gm = GluedFDMetric(int(sg), float(rg), device=device)
    can = canonical(int(sg), torch.as_tensor(params), torch.as_tensor(hand))
    sq = sketch_query(gm, can).numpy()
    sd, owner = sketch_db(gm, can)
    _, near = cKDTree(sd.numpy()).query(sq, k=min((candidates + 1) * copies_per, len(sd)), workers=workers)
    cand = distinct_first(owner.numpy()[near], candidates + 1)
    n = len(sq)
    i = np.repeat(np.arange(n), cand.shape[1])
    j = cand.reshape(-1)
    keep = i != j
    a, b = np.minimum(i[keep], j[keep]), np.maximum(i[keep], j[keep])
    pairs = np.unique(a.astype(np.int64) * n + b)
    a, b = pairs // n, pairs % n
    A, B = gm.prepare_glued(can)
    d = np.empty(len(a))
    for lo in range(0, len(a), chunk):
        ia = torch.as_tensor(a[lo:lo + chunk]).to(gm.device)
        ib = torch.as_tensor(b[lo:lo + chunk]).to(gm.device)
        d[lo:lo + chunk] = torch.minimum(gm.pairs(A, ia, B, ib, cut=cut), gm.pairs(A, ib, B, ia, cut=cut)).cpu().numpy()
    # per node, its k nearest over the edges touching it
    src = np.concatenate([a, b])
    dst = np.concatenate([b, a])
    dd = np.concatenate([d, d])
    order = np.lexsort((dd, src))
    src, dst, dd = src[order], dst[order], dd[order]
    start = np.searchsorted(src, np.arange(n))
    rank = np.arange(len(src)) - start[src]
    sel = rank < k
    idx = np.full((n, k), -1, dtype=np.int64)
    dist = np.full((n, k), np.inf)
    idx[src[sel], rank[sel]] = dst[sel]
    dist[src[sel], rank[sel]] = dd[sel]
    return idx, dist, len(a)


#: acridine's C2, the turn about the middle principal axis of the molecule's standard frame (atoms matched to 1e-3 A)
C2_ACRIDINE = np.diag([-1.0, 1.0, -1.0])
#: every description of one acridine crystal: (R0, hand sign) with the orientation R -> R R0^T and the handedness
#: h -> sign h. Acridine is planar, so its mirror image is itself: the mirror through the molecular plane (the standard
#: frame's third axis) leaves every atom in place, and the description with h flipped at the same R is the same crystal
#: (equal, by the minimum over these four, to MXtalTools metric.twin_canonical with sigma = diag(1, 1, -1)). COMPACK
#: matched 20 of 20 molecules at 0.19-0.45 A RMSD in pairs that the C2-only fold put 2.7-4.9 A apart (acr_nov29,
#: 2026-12-01).
FOLD_ACRIDINE = ((np.eye(3), 1.0), (C2_ACRIDINE, 1.0), (np.eye(3), -1.0), (C2_ACRIDINE, -1.0))


def images(params, hand, R0, flip=1.0):
    """cell parameters of each crystal with its molecule presented as R0 [3, 3] (a proper rotation that maps the molecule
    onto itself): the orientation R becomes R R0^T, cell and centroid unchanged (FDCoordinates.reframe's operation;
    R0 is diagonal, so it is unchanged by the handedness mirror); the handedness times flip (-1: the mirror twin of a
    planar molecule, FOLD_ACRIDINE)"""
    from mxtaltools.common.geometry_utils import rotmat2rotvec_stable, rotvec2rotmat
    p = torch.as_tensor(params, dtype=F64).clone()
    R = rotvec2rotmat(p[:, 9:12])
    p[:, 9:12] = rotmat2rotvec_stable(R @ torch.as_tensor(R0, dtype=F64).T)
    return p.numpy(), float(flip) * np.asarray(hand)


def _fold_ops(fold):
    """a fold as a tuple of (R0, hand sign): a bare [3, 3] R0 is the old two-description fold (identity, R0)"""
    if isinstance(fold, np.ndarray) and fold.shape == (3, 3):
        return ((np.eye(3), 1.0), (fold, 1.0))
    return tuple(fold)


def brute_folded(params_q, hand_q, params_db, hand_db, sg, rg, fold=FOLD_ACRIDINE, k=15, device='cpu'):
    """brute's exact k nearest in the folded distance: min over the database crystal's descriptions in fold"""
    ii, dd = [], []
    for R0, fl in _fold_ops(fold):
        pb, hb = images(params_db, hand_db, R0, fl)
        i, d = brute(params_q, hand_q, pb, hb, sg, rg, k=min(k, len(pb)), device=device)
        ii.append(i), dd.append(d)
    ii, dd = np.concatenate(ii, 1), np.concatenate(dd, 1)
    out_i, out_d = np.full((len(ii), k), -1, dtype=np.int64), np.full((len(ii), k), np.inf)
    for r in range(len(ii)):
        best = {}
        for j, d in zip(ii[r], dd[r]):
            best[j] = min(best.get(j, np.inf), d)
        jj = sorted(best, key=best.get)[:k]
        out_i[r, :len(jj)], out_d[r, :len(jj)] = jj, [best[j] for j in jj]
    return out_i, out_d


def knn_folded(params_q, hand_q, params_db, hand_db, sg, rg, fold=FOLD_ACRIDINE, k=1, exclude_self=False, **kw):
    """knn's k nearest in the folded distance: each query presented in every description of fold (the fold is a group,
    so d(g A, B) = d(A, g^-1 B)), the smallest distance per database crystal kept. exclude_self: the query set is the
    database (same order); a crystal's own descriptions are not its neighbours."""
    ii, dd = [], []
    for R0, fl in _fold_ops(fold):
        pq, hq = images(params_q, hand_q, R0, fl)
        i, d = knn(pq, hq, params_db, hand_db, sg, rg, k=k + int(exclude_self), **kw)
        ii.append(i), dd.append(d)
    ii, dd = np.concatenate(ii, 1), np.concatenate(dd, 1)
    out_i, out_d = np.full((len(ii), k), -1, dtype=np.int64), np.full((len(ii), k), np.inf)
    for r in range(len(ii)):
        best = {}
        for j, d in zip(ii[r], dd[r]):
            if j < 0 or (exclude_self and j == r):
                continue
            best[j] = min(best.get(j, np.inf), d)
        jj = sorted(best, key=best.get)[:k]
        out_i[r, :len(jj)], out_d[r, :len(jj)] = jj, [best[j] for j in jj]
    return out_i, out_d


def knn_graph_folded(params, hand, sg, rg, fold=FOLD_ACRIDINE, k=15, **kw):
    """knn_graph in the distance folded by the molecular symmetry: d(A, B) minimised over B's descriptions in fold
    (FOLD_ACRIDINE, or a bare R0 [3, 3] for the identity and R0 alone), each crystal's own descriptions at 0 (not
    neighbours). The graph is built on every description of every crystal together (the fold is a group, so the cross
    pairs hold each value several times) and each edge is mapped to its two owners, keeping the smaller distance per
    pair. Returns ([n, k] indices, [n, k] distances, exact pairs)."""
    n = len(params)
    ops = _fold_ops(fold)
    m = len(ops)
    parts = [images(params, hand, R0, fl) for R0, fl in ops]
    P2 = np.concatenate([p for p, _ in parts])
    H2 = np.concatenate([h for _, h in parts])
    idx, dist, npairs = knn_graph(P2, H2, sg, rg, k=m * (k + 1), **kw)
    src = np.repeat(np.arange(m * n) % n, idx.shape[1])
    dst = idx.reshape(-1) % n
    dd = dist.reshape(-1)
    keep = (idx.reshape(-1) >= 0) & (src != dst) & np.isfinite(dd)
    src, dst, dd = src[keep], dst[keep], dd[keep]
    key = src.astype(np.int64) * n + dst
    order = np.lexsort((dd, key))
    key, src, dst, dd = key[order], src[order], dst[order], dd[order]
    first = np.ones(len(key), dtype=bool)
    first[1:] = key[1:] != key[:-1]
    src, dst, dd = src[first], dst[first], dd[first]
    order = np.lexsort((dd, src))
    src, dst, dd = src[order], dst[order], dd[order]
    start = np.searchsorted(src, np.arange(n))
    rank = np.arange(len(src)) - start[src]
    sel = rank < k
    out_i = np.full((n, k), -1, dtype=np.int64)
    out_d = np.full((n, k), np.inf)
    out_i[src[sel], rank[sel]] = dst[sel]
    out_d[src[sel], rank[sel]] = dd[sel]
    return out_i, out_d, npairs
