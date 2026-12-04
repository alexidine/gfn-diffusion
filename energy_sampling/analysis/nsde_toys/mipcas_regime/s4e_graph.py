"""Step 4e: hop barriers, disconnectivity-graph connectivity, escape barriers and basins, from the labelled hops of
s4d_hops.py (no energy calls; scratch, 2026-12-03).

    python s4e_graph.py

Nodes are crystals (mirror classes merged, owner rule); a crystal's bottom is its lowest class. Every edge is a
continuous path between two minima, so its level S (the path maximum of f = E_phys / kT) bounds their minimax saddle
level from above:
  - band-route hop: one elementary hop of an NEB band, between the two band minima adjacent to it (interior minima
    polished and matched by s4d; endpoints are the census copies the band joins);
  - descent hop: the same hop maximum, between the two minima its steepest descents reach (s4d), when they differ;
  - straight line (all-51 view only): the s3_straight.pt section B lines between the 3 nearest classes of each class.
A single-hop climb from a node is S minus the energy of the minimum the edge attaches to.

Connectivity is read from the disconnectivity graph (Becker and Karplus 1997; Wales): edges are added in order of S
(Kruskal) and each merge of two superbasins records its barrier above both superbasins' bottoms. Groups at threshold
t (kT) under two rules:
  - escape rule: a merge counts when S minus the LOWER bottom is <= t (each superbasin can climb into the other
    within t, measured from where a walker settles). Once a merge fails every merge above it fails too (S rises, the
    bottom can only fall), so groups are subtrees.
  - relaxation rule: a merge counts when S minus the HIGHER bottom is <= t. In a two-state picture the relaxation
    rate is k_AB + k_BA, set by the faster exit, which is the one out of the less-weighted superbasin; when that is
    also the shallower one this rule gives the relaxation barrier (metastability theory, Bovier et al. 2004). Here
    the weights and the bottoms do not always order the same way (X01 is lowest in E, third by free energy), so the
    two rules bracket the relaxation barrier.
  - per-edge rules (reference only, the earlier report's method): an edge counts by its own two endpoint climbs. This
    misses funnels: from X04 the single hop to X20 is 2.2 kT, but X20 sits 1.9 kT above X04, so the route on to the
    network climbs 3.0 kT above X04.
Basins: crystals joined by a hop whose lip (S minus the higher attached minimum) is below LIP are merged (a minimum
whose lip is far below kT holds no population of its own).
Also: retention of the stored Metropolis runs (phys_coverage.pt, 2026-10-17) by start crystal, and the trainer-reward
facts the verdict depends on.
Writes OUT/s4e_graph.json and OUT/s4e_graph.pt.
"""
import json
import os

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from mlib import ART, OUT, min_image
from neb_core import band_minima

THRESH = (1, 2, 3, 4, 5, 6)
LIPS = (0.25, 0.5, 1.0)

d = torch.load(os.path.join(OUT, 's4d_hops.pt'), weights_only=False)
ce = torch.load(os.path.join(OUT, 's2c_census.pt'), weights_only=False)
s4 = torch.load(os.path.join(OUT, 's4_neb.pt'), weights_only=False)
st3 = torch.load(os.path.join(OUT, 's3_straight.pt'), weights_only=False)
s4j = json.load(open(os.path.join(OUT, 's4_neb.json')))
s4b = json.load(open(os.path.join(OUT, 's4b_neb_trainer.json')))
VTB = torch.load(os.path.join(OUT, 's4b_neb_trainer.pt'), weights_only=False)['out']['V'].numpy()
ph = torch.load(os.path.join(ART, 'phys_coverage.pt'), weights_only=False)
xE = ce['xE']
ncry = len(xE)
f0 = xE.min()
rank = np.argsort(np.argsort(xE))
name = lambda c: f'X{rank[c] + 1:02d}'
num = lambda s_: int(s_[1:])
low20 = [int(c) for c in np.argsort(xE)[:20]]
in2 = [int(c) for c in np.nonzero(xE - f0 <= 2)[0]]
FHJ = ce['xF']['HJ']
wF = np.exp(-(FHJ - FHJ.min())); wF /= wF.sum()
wE = np.exp(-(xE - f0)); wE /= wE.sum()
pairs = [(int(a), int(b)) for a, b in s4['pairs']]
bl = d['band_min_labels']
assert d['res']['new_minima'] == 0, 'new minima need nodes of their own'
q = lambda v, p: float(np.quantile(np.asarray(v, dtype=float), p))
dist = lambda v: dict(n=len(v), p10=q(v, .1), p50=q(v, .5), p90=q(v, .9), max=float(np.max(v)),
                      share_lt1=float(np.mean(np.asarray(v) < 1)), share_lt3=float(np.mean(np.asarray(v) < 3)),
                      share_gt6=float(np.mean(np.asarray(v) > 6)))

# ---------------------------------------------------------------- edges from the hops
edges, hops_out = [], []
for hi, h in enumerate(d['hops']):
    k = h['band']
    lo, up = bl[(k, h['q_lo'])], bl[(k, h['q_hi'])]
    na, nb = lo['node'][1], up['node'][1]
    e0, e1 = h['ends']
    da, db = e0['node'][1], e1['node'][1]
    hops_out.append(dict(band=f'{name(pairs[k][0])}-{name(pairs[k][1])}', S_kT=h['S'] - f0, ci=h['ci'],
                         adjacent=[name(na), name(nb)], adjacent_f_kT=[lo['f'] - f0, up['f'] - f0],
                         descent=[name(da), name(db)], descent_f_kT=[e0['f'] - f0, e1['f'] - f0],
                         descent_matches_adjacent=bool(all(h['ends_match_adjacent']))))
    if na != nb:
        edges.append(dict(a=na, b=nb, S=h['S'], fa=lo['f'], fb=up['f'], kind='band', band=k, hop=hi))
    if da != db and {da, db} != {na, nb}:
        edges.append(dict(a=da, b=db, S=h['S'], fa=e0['f'], fb=e1['f'], kind='descent', band=k, hop=hi))
nodes = sorted({e['a'] for e in edges} | {e['b'] for e in edges})
band_e = [e for e in edges if e['kind'] == 'band']
ci_e = [e for e in band_e if d['hops'][e['hop']]['ci']]
climb = lambda e: (e['S'] - max(e['fa'], e['fb']), e['S'] - min(e['fa'], e['fb']))
line_edges = []
for (a, b), prof in zip(st3['candB'], st3['profB'].numpy().astype(float)):
    ca, cb = int(ce['cry_of_cls'][a]), int(ce['cry_of_cls'][b])
    if ca != cb:
        line_edges.append(dict(a=ca, b=cb, S=float(prof.max()), fa=float(prof[0]), fb=float(prof[-1]), kind='line'))

# per band: the crystals it passes and where its maximum drains
band_rows = []
for k, (a, b) in enumerate(pairs):
    hk = [h for h in d['hops'] if h['band'] == k]
    via = [name(bl[(k, h['q_hi'])]['node'][1]) for h in hk[:-1]]
    top = max(hk, key=lambda h: h['S'])
    ends = sorted((name(e['node'][1]) for e in top['ends']), key=num)
    band_rows.append(dict(pair=[name(a), name(b)], via=via, max_drains_to=ends,
                          max_drains_to_pair=set(ends) == {name(a), name(b)}))


# ---------------------------------------------------------------- disconnectivity graph
def kruskal(E_):
    """merge sequence over edges E_ in order of S, with both superbasins' bottoms at each merge."""
    par = list(range(ncry))
    bot = {c: xE[c] for c in range(ncry)}
    botc = list(range(ncry))          # the crystal at each superbasin's bottom (names the superbasin)

    def fnd(c):
        while par[c] != c:
            par[c] = par[par[c]]
            c = par[c]
        return c

    seq = []
    for e in sorted(E_, key=lambda e: e['S']):
        ra, rb = fnd(e['a']), fnd(e['b'])
        if ra == rb:
            continue
        seq.append(dict(S=e['S'], ra=botc[ra], rb=botc[rb], ba=bot[ra], bb=bot[rb], a=e['a'], b=e['b'],
                        kind=e['kind']))
        par[rb] = ra
        if bot[rb] < bot[ra]:
            bot[ra], botc[ra] = bot[rb], botc[rb]
    return seq


def groups_at(seq, rule, t):
    mix = list(range(ncry))

    def fnd(c):
        while mix[c] != c:
            mix[c] = mix[mix[c]]
            c = mix[c]
        return c

    for m in seq:
        bar = m['S'] - (min(m['ba'], m['bb']) if rule == 'escape' else max(m['ba'], m['bb']))
        if bar <= t:
            mix[fnd(m['a'])] = fnd(m['b'])
    return np.array([fnd(c) for c in range(ncry)])


def summarise(lab, keep):
    g = lab[keep]
    big = np.bincount(g).argmax()
    return dict(groups=int(len(set(g))), largest=int(np.bincount(g).max()),
                largest_w_FHJ=float(wF[lab == big].sum()), largest_w_E=float(wE[lab == big].sum()),
                outside=sorted((name(c) for c in keep if lab[c] != big), key=num))


def per_edge(E_, rule, t, keep):
    A = np.eye(ncry, dtype=bool)
    for e in E_:
        hi_, lo_ = climb(e)
        if (lo_ if rule == 'escape' else hi_) <= t:
            A[e['a'], e['b']] = A[e['b'], e['a']] = True
    _, lab = connected_components(csr_matrix(A), directed=False)
    g = lab[keep]
    return [int(len(set(g))), int(np.bincount(g).max())]


seq_hops = kruskal(edges)
seq_all = kruskal(edges + line_edges)
all51 = list(range(ncry))
conn = {str(t): dict(escape=summarise(groups_at(seq_hops, 'escape', t), low20),
                     relaxation=summarise(groups_at(seq_hops, 'relaxation', t), low20),
                     all51_escape=summarise(groups_at(seq_all, 'escape', t), all51),
                     all51_relaxation=summarise(groups_at(seq_all, 'relaxation', t), all51),
                     per_edge_escape=per_edge(edges, 'escape', t, low20),
                     per_edge_downhill=per_edge(edges, 'downhill', t, low20)) for t in THRESH}
merges = [dict(S_kT=float(m['S'] - f0), joins=[name(m['ra']), name(m['rb'])], via=[name(m['a']), name(m['b'])],
               kind=m['kind'], bottoms_kT=[float(m['ba'] - f0), float(m['bb'] - f0)],
               above_higher_bottom=float(m['S'] - max(m['ba'], m['bb'])),
               above_lower_bottom=float(m['S'] - min(m['ba'], m['bb']))) for m in seq_hops]
# superbasins at relaxation threshold 3 kT (the metastable states at this kT), with weights and lowest exits
lab3 = groups_at(seq_hops, 'relaxation', 3)
sb3 = []
for g in sorted(set(lab3[low20]), key=lambda g: xE[lab3 == g].min()):
    mem = {int(c) for c in np.nonzero(lab3 == g)[0]}
    bottom = min(xE[c] for c in mem)
    exits = [e['S'] for e in edges if (e['a'] in mem) != (e['b'] in mem)]
    sb3.append(dict(members=sorted((name(c) for c in mem), key=num), bottom_E_kT=float(bottom - f0),
                    w_FHJ=float(sum(wF[c] for c in mem)), w_E=float(sum(wE[c] for c in mem)),
                    exit_above_bottom_kT=float(min(exits) - bottom) if exits else None))

# ---------------------------------------------------------------- per-crystal single-hop escape (reference)
esc = {}
for e in edges:
    for c, fc, o in ((e['a'], e['fa'], e['b']), (e['b'], e['fb'], e['a'])):
        v = e['S'] - fc
        if c not in esc or v < esc[c][0]:
            esc[c] = (v, o)
tgrid = np.round(np.arange(0, 6.01, 0.05), 2)
labs_esc = [groups_at(seq_hops, 'escape', t) for t in tgrid]
labs_rel = [groups_at(seq_hops, 'relaxation', t) for t in tgrid]
x03 = int(np.argsort(xE)[2])
esc_rows = []
for c in sorted(esc, key=lambda c: xE[c]):
    esc_rows.append(dict(crystal=name(c), E_kT=float(xE[c] - f0), F_HJ_kT=float(FHJ[c] - FHJ.min()),
                         w_FHJ=float(wF[c]), w_E=float(wE[c]), single_hop_escape_kT=float(esc[c][0]), via=name(esc[c][1]),
                         n_edges=sum(1 for e in edges if c in (e['a'], e['b'])),
                         joins_X03_t_escape=next((float(t) for t, lb in zip(tgrid, labs_esc) if lb[c] == lb[x03]), None),
                         joins_X03_t_relaxation=next((float(t) for t, lb in zip(tgrid, labs_rel) if lb[c] == lb[x03]),
                                                     None)))

# ---------------------------------------------------------------- basins: merge across lips below LIP
basins = {}
for lip in LIPS:
    A = np.eye(ncry, dtype=bool)
    for e in edges:
        if climb(e)[0] < lip:
            A[e['a'], e['b']] = A[e['b'], e['a']] = True
    _, lab = connected_components(csr_matrix(A), directed=False)
    WF, WE = np.bincount(lab, weights=wF), np.bincount(lab, weights=wE)
    basins[str(lip)] = dict(n_basins_all51=int(len(np.unique(lab))), n_basins_low20=int(len(set(lab[low20]))),
                            n_minima_within2=len(in2), n_basins_within2=int(len(set(lab[in2]))),
                            participation_FHJ=float(1 / np.sum(WF ** 2)), participation_E=float(1 / np.sum(WE ** 2)),
                            merged_groups=[sorted((name(c) for c in np.nonzero(lab == g)[0]), key=num)
                                           for g in np.unique(lab) if (lab == g).sum() > 1])

# ---------------------------------------------------------------- stored Metropolis retention by start crystal
X, H = ph['x_minima'].double(), ph['H_minima'].double()
cry_copy = ce['cry_of_cls'][ce['cls']]
met = {}
for i, Mi in enumerate(ph['M'].double()):
    dx = min_image(X - Mi)
    j = int(torch.einsum('ni,nij,nj->n', dx, H, dx).argmin())
    met.setdefault(name(int(cry_copy[j])), []).append(float(ph['rows'][i]['member']))
met_sb = []
for s_ in sb3:
    vals = [v for c in s_['members'] for v in met.get(c, [])]
    if vals:
        met_sb.append(dict(superbasin=s_['members'], starts=len(vals), min=min(vals), max=max(vals),
                           median=float(np.median(vals)),
                           by_crystal={c: met[c] for c in s_['members'] if c in met}))
rest = [v for c, vs in met.items() if not any(c in s_['members'] for s_ in sb3) for v in vs]
met_sb.append(dict(superbasin='outside the lowest 20', starts=len(rest), min=min(rest), max=max(rest),
                   median=float(np.median(rest))))

# ---------------------------------------------------------------- trainer-reward facts (from s4 / s4b, no new calls)
tb = s4b['per_pair']
tconv = np.array([p['converged_it'] >= 0 for p in tb])
td2 = np.array([p['d2'] for p in tb])
th_along = np.array([p['trainer_band_hi'] for p in s4j['per_pair']])
trainer = dict(converged=int(tconv.sum()), n=len(tb), d2_converged_p50=float(np.median(td2[tconv])),
               d2_unconverged_p50=float(np.median(td2[~tconv])),
               along_ephys_band_gt6=int((th_along > 6).sum()),
               along_ephys_band_wall_max_p50=s4j['band_wall_max_nats']['p50'],
               along_ephys_band_hi_p90=s4j['trainer_band_hi']['p90'],
               trainer_bands_with_interior_minima=int(sum(len(m_) > 0 for m_ in band_minima(VTB))))
# converged trainer bands cut at their interior minima (images with both endpoints in the chart, s4c; band-image
# energies at the minima, not polished or identified)
VTc = torch.load(os.path.join(OUT, 's4c_path_bound.pt'), weights_only=False)['trainer']['V'].numpy()[:, ::8]
mt = band_minima(VTc)
t_hi, t_lo = [], []
for k in np.nonzero(tconv)[0]:
    v = VTc[k]
    nd_ = [0] + [int(i) for i in mt[k]] + [len(v) - 1]
    for a_, b_ in zip(nd_[:-1], nd_[1:]):
        t_hi.append(float(v[a_:b_ + 1].max() - max(v[a_], v[b_])))
        t_lo.append(float(v[a_:b_ + 1].max() - min(v[a_], v[b_])))
trainer.update(converged_with_interior_minima=int(sum(len(mt[k]) > 0 for k in np.nonzero(tconv)[0])),
               converged_below_both_ends=int(sum(len(mt[k]) > 0 and VTc[k][mt[k]].min() < min(VTc[k][0], VTc[k][-1])
                                                 for k in np.nonzero(tconv)[0])),
               converged_hops_above_higher=dist(t_hi), converged_hops_above_lower=dist(t_lo))

hh = [climb(e) for e in band_e]
res = dict(edges=dict(n=len(edges), band=len(band_e), descent=len(edges) - len(band_e), line=len(line_edges),
                      nodes=sorted((name(c) for c in nodes), key=num)),
           hop_above_higher=dist([v[0] for v in hh]), hop_above_lower=dist([v[1] for v in hh]),
           ci_hop_above_higher=dist([climb(e)[0] for e in ci_e]), ci_hop_above_lower=dist([climb(e)[1] for e in ci_e]),
           pair_band_max_above_higher=dist(s4['b_hi'].numpy()), pair_band_max_above_lower=dist(s4['b_lo'].numpy()),
           bands=band_rows, bands_max_drains_to_pair=int(sum(r['max_drains_to_pair'] for r in band_rows)),
           connectivity=conn, merges=merges, superbasins_relaxation_3kT=sb3, escape_per_crystal=esc_rows,
           basins=basins, metropolis_retention_by_crystal=met, metropolis_retention_by_superbasin=met_sb,
           trainer=trainer, hops=hops_out, s4d=d['res'])
json.dump(res, open(os.path.join(OUT, 's4e_graph.json'), 'w'), indent=1)
torch.save(dict(res=res, edges=edges, line_edges=line_edges), os.path.join(OUT, 's4e_graph.pt'))
for k in ('edges', 'hop_above_higher', 'hop_above_lower', 'ci_hop_above_higher', 'ci_hop_above_lower',
          'pair_band_max_above_higher', 'pair_band_max_above_lower', 'bands_max_drains_to_pair',
          'superbasins_relaxation_3kT', 'metropolis_retention_by_superbasin', 'trainer'):
    print(k, json.dumps(res[k]))
for t, c in conn.items():
    print('t', t, {k: (v if isinstance(v, list) else (v['groups'], v['largest'], round(v['largest_w_FHJ'], 3),
                                                       round(v['largest_w_E'], 3), v['outside'])) for k, v in c.items()})
for lip, b in basins.items():
    print('lip', lip, json.dumps(b))
for m in merges:
    print(m)
for r in esc_rows:
    print(r)
for r in band_rows:
    print(r)
