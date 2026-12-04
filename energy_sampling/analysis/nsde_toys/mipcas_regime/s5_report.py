"""Step 5: assemble the MIPCAS landscape-regime read into one json and one markdown (scratch, 2026-12-03).

    python s5_report.py

Reads OUT/s1_reproduce.json, s2c_census.{json,pt}, s3_straight.{json,pt}, s4_neb.{json,pt}, s4b_neb_trainer.json,
s4c_path_bound.json, s4d_hops.json, s4e_graph.json, and the stored Metropolis runs of
artifacts/hessian_search_2026-10-16/out/phys_coverage.pt. Crystals are named by energy rank: X01 = the lowest E_phys.
Writes OUT/mipcas_regime.json and OUT/mipcas_regime.md.
"""
import json
import os

import numpy as np
import torch

from mlib import ART, OUT

J = lambda n: json.load(open(os.path.join(OUT, n)))
s1, s2, s3, s4 = J('s1_reproduce.json'), J('s2c_census.json'), J('s3_straight.json'), J('s4_neb.json')
ce = torch.load(os.path.join(OUT, 's2c_census.pt'), weights_only=False)
st3 = torch.load(os.path.join(OUT, 's3_straight.pt'), weights_only=False)
s3_calls = st3['calls']
s4b = J('s4b_neb_trainer.json')
s4c = J('s4c_path_bound.json')
s4d = J('s4d_hops.json')
g = J('s4e_graph.json')
br = torch.load(os.path.join(ART, 'barriers.pt'), weights_only=False)
n_nn_stored = int((br['kind'] == 'nn').sum())
ph = torch.load(os.path.join(ART, 'phys_coverage.pt'), weights_only=False)
kT = s2['kT_kJ_per_mol']
xE = ce['xE']                      # crystal min E / kT (nats)
ncry = len(xE)
rank = np.argsort(np.argsort(xE))  # 0 = lowest
name = lambda c: f'X{rank[c] + 1:02d}'

# ---------------------------------------------------------------- weights
FHJ = ce['xF']['HJ']
w = np.exp(-(FHJ - FHJ.min())); w /= w.sum()
wE = np.exp(-(xE - xE.min())); wE /= wE.sum()
eff = lambda v: dict(participation=float(1 / np.sum(v ** 2)), exp_entropy=float(np.exp(-np.sum(v * np.log(v)))))

# ---------------------------------------------------------------- stored Metropolis membership (phys_coverage, kT)
mem = np.array([r['member'] for r in ph['rows']])

neb = {k: v for k, v in s4.items() if k != 'per_pair'}
neb['pairs_with_interior_minima'] = s4d['bands_with_interior_minima_fine']     # s4_neb.json holds the old detector's 1
neb['interior_minima_note'] = 'prominence >= 0.05 kT (s4d_hops.py); s4_neb.json pairs_with_interior_minima is stale'
nebt = {k: v for k, v in s4b.items() if k != 'per_pair'}
nebt['pairs_with_interior_minima'] = g['trainer']['trainer_bands_with_interior_minima']
res = dict(s1=s1, census=s2, straight=s3, neb=neb, neb_trainer=nebt,
           path_bound={k: ({kk: vv for kk, vv in v.items() if not kk.startswith('per_pair')} if isinstance(v, dict) else v)
                       for k, v in s4c.items()},
           hops={k: v for k, v in s4d.items() if k not in ('hops', 'band_minima')},
           graph={k: v for k, v in g.items() if k not in ('hops', 's4d')},
           weights_HJ_effective=eff(w), weights_E_effective=eff(wE),
           metropolis_start_basin_share=dict(p10=float(np.quantile(mem, .1)), p50=float(np.median(mem)),
                                             p90=float(np.quantile(mem, .9)), n_basins=len(mem)))

# Hessian spectrum at the class representatives (nats per latent unit^2)
ev = torch.linalg.eigvalsh(ph['H_minima'].double())[ce['cls_rep']]
res['hessian_spectrum'] = dict(eig_median_sorted=[float(v) for v in ev.median(0).values],
                               condition_p50=float((ev[:, -1] / ev[:, 0]).median()))
# trainer reward: best upper bound per pair = min(straight line, path through the final band)
tb_best = np.minimum([p['line_hi'] for p in s4b['per_pair']], s4c['trainer']['per_pair_hi'])
tconv_ = np.array([p['converged_it'] >= 0 for p in s4b['per_pair']])
res['trainer_best_bound'] = dict(all_p50=float(np.median(tb_best)), all_p90=float(np.quantile(tb_best, .9)),
                                 unconverged_p50=float(np.median(tb_best[~tconv_])),
                                 unconverged_min=float(tb_best[~tconv_].min()),
                                 n_unconverged=int((~tconv_).sum()),
                                 band_above_own_line=int(sum(1 for k, p in enumerate(s4b['per_pair'])
                                                             if s4c['trainer']['per_pair_band_hi'][k] > p['line_hi'] + 1e-6)))
# eLJ rows by step (from the step outputs; s2b and the LM Hessian rows of s3 / s4b counted as Hessian rows)
res['elj_rows'] = dict(
    s1=2 * 256 + 2 * 632, s3=dict(forward=s3_calls['n_f'], hessian=s3_calls['n_h']),
    s4_ephys_neb=dict(gradient=s4['gradient_rows'], forward=s4['forward_rows']),
    s4b_trainer_neb=s4b['rows_total'], s4c=s4c['rows'], s4d_hops=s4d['rows'],
    note='plus s2b (77-row LM), s2 legs (632 rows), and two discarded runs: an s4 run whose endpoint energies were '
         'evaluated off-chart (155,232 gradient rows) and smoke tests (about 30k rows)')
json.dump(res, open(os.path.join(OUT, 'mipcas_regime.json'), 'w'), indent=1)

# ---------------------------------------------------------------- markdown
L = []
A = L.append
A('# MIPCAS low-energy landscape at the trainer kT: barrier-like or mixing network?')
A('')
A('*Observation, not a decision. Scratch analysis 2026-12-03, CPU only, from stored minima '
  '(`artifacts/hessian_search_2026-10-16/out/`). Scripts: `analysis/nsde_toys/mipcas_regime/`.*')
A('')
A(f'Energy: E_phys = eLJ x thermal_scaling_factor ({s1["tsf"]:.5f}), kJ/mol per molecule (Z\'=1), on the current '
  f'trainer route with the 1 A cutoff envelope (`energy_config.analyze_kwargs`). kT = `energy_config.temperature` '
  f'= {kT} kJ/mol; all barriers and free energies below are in kT (= nats of f = E/kT). Chart = the trainer\'s '
  f'12-row latent (sg 2, Z\'=1).')
A('')
A('## 1. Stored energies reproduce')
A('')
A(f'- Criterion: max |E_now - E_stored| / |E_stored| <= 1e-4 on the 632 stored minima (hard cutoff, as stored). '
  f'Shown: max {s1["hard_rel_max"]:.1e}, p50 {s1["hard_rel_p50"]:.1e} (abs max {s1["hard_abs_max"]:.1e} kJ/mol). Pass.')
A(f'- The stored points are still minima of the current enveloped energy: Newton decrement 0.5 g H^-1 g p50 '
  f'{s1["newton_dec_p50"]:.1e}, max {s1["newton_dec_max"]:.1e} nats (criterion < 1e-3). The envelope raises E by '
  f'{s1["env_minus_hard_min"]:.2f}..{s1["env_minus_hard_max"]:.2f} kJ/mol; enveloped values are used below.')
A(f'- eLJ call rate at 3 threads: {s1["rate_forward_rows_per_s"]:.0f} rows/s forward, '
  f'{s1["rate_fg_rows_per_s"]:.0f} rows/s with gradient.')
A('')
A('## 2. Distinct crystals')
A('')
idn = s2['identity']
A(f'Identity test, two levels. **Class** = exact chart copies: fingerprint distance D < 1, D = max(|dE| / 0.1 kJ/mol, '
  f'max |d centroid shell| / 0.05 A, max |d contact list| / 0.05 A), the shell being the 24 nearest '
  f'centroid-centroid distances and the contact list the 48 shortest intermolecular atom-atom distances of '
  f'molecule 0 (invariant to cell basis, origin, asymmetric-unit choice and mirror). Gap: within-class D <= '
  f'{idn["D_within_max"]:.2f} (|dE| <= {idn["dE_within_max_kJ"]:.0e} kJ/mol), between-class D >= '
  f'{idn["D_between_min"]:.2f}. **Crystal** = classes merged with their mirror near-copy (MIPCAS is near-planar, '
  f'out-of-plane rms 0.03 A; in P-1 the inversion partner gives a second chart description that relaxes to a '
  f'separate minimum 0-0.7 kT away): merged when the partner description of each relaxes into the other '
  f'({idn["mirror_mutual_pairs"]} mutual pairs; {idn["mirror_self"]} relax into their own class; '
  f'{idn["mirror_unpaired"]} have no stored partner).')
A('')
A(f'Result: {s2["n_copies"]} stored chart minima -> {s2["n_classes"]} classes -> **{s2["n_crystals"]} crystals**. '
  f'The census spans only {s2["census_E_range_kT"]:.1f} kT: it was relaxed from prior anchors selected inside a '
  f'~7-nat window, so counts above ~5 kT are not measurable from stored data.')
A('')
A('Table 1. Distinct crystals within a window of the global minimum. Counts over the 51 crystals (77 classes for '
  'the class row); E = enveloped E_phys at the minimum, F = harmonic free energy with the chart Jacobian (definition '
  'in Table 2). Windows above 4.9 kT are truncated by the census (marked *).')
A('')
A('| quantity | <= 1 kT | <= 2 kT | <= 5 kT | <= 10 kT | <= 20 kT |')
A('|---|---|---|---|---|---|')
for lab_, key in [('crystals by E', 'counts_E_crystals'), ('classes by E', 'counts_E_classes'),
                  ('crystals by F', 'counts_FHJ_crystals')]:
    c = s2[key]
    A(f'| {lab_} | {c["1"]} | {c["2"]} | {c["5"]} | {c["10"]}* | {c["20"]}* |')
A('')
ro = s2['reorder_crystals']
A('Table 2. How the harmonic term reorders the energy ranking (51 crystals). F_H = E/kT + 0.5 log det H - 6 log 2pi, '
  'H = Hessian of E/kT in the chart (stored); F_HJ = F_H + the trainer\'s chart Jacobian at the minimum. Each class is '
  'represented by its copy with the smallest reduction-wall violation (all but one at exactly 0); a crystal sums its '
  'two mirror classes (a lone class counts twice). Resolution: the same structure\'s F_HJ differs between its chart '
  f'copies by p50 {s2["class_FHJ_copy_spread_nats"]["p50"]:.2f}, p90 {s2["class_FHJ_copy_spread_nats"]["p90"]:.2f} '
  'nats, and the stored Laplace masses were off by ~1 nat per minimum against importance sampling (2026-10-16 archive).')
A('')
A('| comparison | Spearman (E vs F) | median rank shift | sd of F - E (kT) | top-1 same | top-5 overlap | top-20 overlap | E rank of the lowest-F crystal |')
A('|---|---|---|---|---|---|---|---|')
for k, lab_ in [('H', 'F_H vs E'), ('HJ', 'F_HJ vs E')]:
    r = ro[k]
    A(f'| {lab_} | {r["spearman"]:.2f} | {r["rank_shift_p50"]:.0f} | {r["shift_sd_nats"]:.2f} | '
      f'{"yes" if r["top1_overlap"] else "no"} | {r["top5_overlap"]}/5 | {r["top20_overlap"]}/20 | '
      f'{r["lowest_by_b_rank_in_a"] + 1} |')
A('')
sh = s2['shares_crystals']
A('Table 3. Boltzmann weight (harmonic, at kT 2.5 kJ/mol) carried by the top-weighted crystals, of the 51 in the '
  'census. Effective number of crystals = 1 / sum w^2 (participation) and exp(entropy).')
A('')
A('| weight model | top 1 | top 5 | top 20 | participation | exp(entropy) |')
A('|---|---|---|---|---|---|')
for k, lab_, ee in [('E', 'exp(-E/kT) only', res['weights_E_effective']), ('HJ', 'harmonic F_HJ', res['weights_HJ_effective'])]:
    A(f'| {lab_} | {sh[k]["1"]:.2f} | {sh[k]["5"]:.2f} | {sh[k]["20"]:.2f} | {ee["participation"]:.1f} | '
      f'{ee["exp_entropy"]:.1f} |')
A('')
bs = g['basins']
A('Table 3b. Distinct minima versus basins that hold population at kT. Crystals joined by a tested NEB hop whose lip '
  '(hop maximum minus the higher of its two minima) is below the threshold are merged into one basin; weights are '
  'summed per basin (all 51 crystals; untested crystals stay single, so these are upper bounds on the basin count). '
  'Participation = 1 / sum w^2 over basins; at the crystal level (no merging) it is '
  f'{res["weights_HJ_effective"]["participation"]:.1f} (F_HJ) and {res["weights_E_effective"]["participation"]:.1f} (E).')
A('')
A('| lip threshold (kT) | basins among the lowest 20 | basins among the 9 crystals within 2 kT | basins, all 51 | '
  'participation, F_HJ weights | participation, E weights | merged groups |')
A('|---|---|---|---|---|---|---|')
for lip, b in bs.items():
    A(f'| < {lip} | {b["n_basins_low20"]} | {b["n_basins_within2"]} | {b["n_basins_all51"]} | '
      f'{b["participation_FHJ"]:.1f} | {b["participation_E"]:.1f} | '
      f'{"; ".join("{" + ", ".join(m) + "}" for m in b["merged_groups"])} |')
A('')
A('## 3. Barriers between neighbouring crystals')
A('')
sa, sb, nb = s3['A'], s3['B'], res['neb']
A('Table 4. Barrier bounds and estimates, in kT. Straight line = max of the energy on the minimal-image chart line '
  'between the closest copies, above the higher endpoint (an upper bound). NEB band maximum = the highest image of '
  'the climbing-image band between the same endpoints: an upper bound on the pair\'s minimax level, but not a single '
  f'barrier when the band passes a third crystal\'s basin ({s4d["bands_with_interior_minima_fine"]} of 28 bands). '
  'Elementary hop = one piece of a band '
  'between two adjacent band minima (interior minima of prominence >= 0.05 kT, polished and matched to the census); '
  'its maximum is measured above the higher and the lower of its own two minima.')
A('')
A('| set | energy | n | p10 | p50 | p90 | share < 1 kT | share < 3 kT | share > 6 kT |')
A('|---|---|---|---|---|---|---|---|---|')
A(f'| stored, all archive nearest-neighbour pairs (incl. copies) | trainer reward | {n_nn_stored} | - | '
  f'{sa["nn_pairs_p50"]:.2f} | {sa["nn_pairs_p90"]:.2f} | - | - | - |')
A(f'| stored, min per distinct-crystal pair | trainer reward | {sa["crystal_pairs"]} | {sa["crystal_pair_min_bound_p10"]:.2f} | '
  f'{sa["p50"]:.2f} | {sa["p90"]:.2f} | {sa["share_lt1"]:.2f} | {sa["share_lt3"]:.2f} | {sa["share_gt6"]:.2f} |')
A(f'| straight line, 3 nearest classes each, different crystals | E_phys | {sb["n_pairs"] - sb["n_mirror"]} | {sb["hi_p10"]:.2f} | '
  f'{sb["hi_p50"]:.2f} | {sb["hi_p90"]:.2f} | {sb["share_hi_lt1"]:.2f} | {sb["share_hi_lt3"]:.2f} | {sb["share_hi_gt6"]:.2f} |')
pp = s4['per_pair']
sl = np.array([p['line_hi'] for p in pp])
th = np.array([p['trainer_band_hi'] for p in pp])
fr = lambda v, t: float((np.asarray(v) < t).mean())
row = lambda lab_, en, v: A(f'| {lab_} | {en} | {len(v)} | {np.quantile(v, .1):.2f} | {np.median(v):.2f} | '
                            f'{np.quantile(v, .9):.2f} | {fr(v, 1):.2f} | {fr(v, 3):.2f} | '
                            f'{float((np.asarray(v) > 6).mean()):.2f} |')
row('NEB sample: straight line', 'E_phys', sl)
dd = lambda k: g[k]
for lab_, k in [('NEB sample: band maximum per pair, above the higher endpoint', 'pair_band_max_above_higher'),
                ('NEB sample: band maximum per pair, above the lower endpoint', 'pair_band_max_above_lower'),
                ('NEB bands cut into elementary hops: above the higher adjacent minimum', 'hop_above_higher'),
                ('elementary hops: above the lower adjacent minimum', 'hop_above_lower')]:
    v = dd(k)
    A(f'| {lab_} | E_phys | {v["n"]} | {v["p10"]:.2f} | {v["p50"]:.2f} | {v["p90"]:.2f} | {v["share_lt1"]:.2f} | '
      f'{v["share_lt3"]:.2f} | {v["share_gt6"]:.2f} |')
row('NEB sample: trainer reward along the E_phys band, above the higher endpoint', 'trainer reward', th)
ph_e, ph_t = np.array(s4c['ephys']['per_pair_hi']), np.array(s4c['trainer']['per_pair_hi'])
row('NEB sample: path bound through the final band (8 points per segment)', 'E_phys', ph_e)
qb = s4b['per_pair']
tl = np.array([p['line_hi'] for p in qb])
tb, tbl = np.array(s4c['trainer']['per_pair_band_hi']), np.array(s4c['trainer']['per_pair_band_lo'])
tconv = np.array([p['converged_it'] >= 0 for p in qb])
pl_t = np.array(s4c['trainer']['per_pair_lo'])
for lab_, v in [('trainer NEB sample (in-domain endpoints): straight line', tl),
                (f'trainer NEB sample: band, converged pairs only ({int(tconv.sum())})', tb[tconv]),
                ('trainer NEB sample: band, converged pairs, above lower endpoint', tbl[tconv]),
                ('trainer NEB sample: band, all pairs (most unconverged)', tb),
                ('trainer NEB sample: path bound through the final band', ph_t),
                ('trainer NEB sample: path bound, above lower endpoint', pl_t)]:
    row(lab_, 'trainer reward', v)
A('')
A(f'NEB run: {nb["n_pairs"]} pairs x {nb["n_img"]} images, {nb["iterations"]} iterations, {nb["converged"]} converged '
  f'(largest image force < 0.05 nats per thermal width; final p50 {nb["force_final_p50"]:.3f}, max '
  f'{nb["force_final_max"]:.3f}), {nb["gradient_rows"]} gradient + {nb["forward_rows"]} forward eLJ rows. '
  f'Straight line over band maximum (E_phys, above higher endpoint): p50 difference {nb["overestimate_hi_diff"]["p50"]:.2f} kT '
  f'(p10 {nb["overestimate_hi_diff"]["p10"]:.2f}, p90 {nb["overestimate_hi_diff"]["p90"]:.2f}). '
  f'{nb["pairs_touching_clamp"]} bands touch a chart clamp.')
A('')
off = [r for r in g['bands'] if not r['max_drains_to_pair']]
A(f'Band shapes (s4d_hops.py, {s4d["rows"]["gradient"]} gradient + {s4d["rows"]["hessian"]} Hessian rows): '
  f'{s4d["bands_with_interior_minima_fine"]} of 28 bands pass an interior minimum of prominence >= 0.05 kT '
  f'({s4d["interior_minima_fine"]} minima; {s4d["bands_with_minimum_below_both_ends"]} bands dip below both endpoints), '
  f'giving {s4d["n_hops"]} elementary hops. (An earlier test, which required an image to lie 0.05 kT below both '
  f'neighbouring images, found 1 and is replaced.) From each hop maximum two steepest descents were run in the band\'s '
  f'thermal metric, one on each side of the peak, then polished (LM) and matched to the census: '
  f'{s4d["matched"]}/{s4d["lm_total"]} ends (and band minima) matched a census crystal, so no new minima; '
  f'{s4d["hops_ends_match_adjacent"]}/{s4d["n_hops"]} hops drain to the band minima beside them. For the band '
  f'maximum, {g["bands_max_drains_to_pair"]}/28 drain to the pair\'s own two crystals; the other {len(off)} reach a third '
  f'crystal on at least one side ({"; ".join(r["pair"][0] + "-" + r["pair"][1] + " to " + "/".join(r["max_drains_to"]) for r in off)}). '
  f'A hop maximum is the top of a continuous route both between the band minima beside it and between its two descent '
  f'ends, so both pairs enter the connectivity graph below with that level ({g["edges"]["band"]} band-route and '
  f'{g["edges"]["descent"]} extra descent edges over {len(g["edges"]["nodes"])} crystals). Each band maximum stays an '
  f'upper bound on its pair\'s minimax level.')
A('')
tb_ = res['neb_trainer']
A(f'Trainer-reward NEB (s4b): the E_phys bands join the closest copies, and '
  f'{g["trainer"]["along_ephys_band_gt6"]}/{len(pp)} of them cross a reduced-cell wall that costs the '
  f'trainer reward more than 6 nats (wall peak along a band p50 {g["trainer"]["along_ephys_band_wall_max_p50"]:.1f} nats). '
  f'So the same {tb_["n_pairs"]} crystal pairs were rerun on f_T = -log R between '
  f'copies inside the reduced-cell domain of the trainer reward (stored reduction_en <= 1e-3, relaxed on f_T: '
  f'{tb_["endpoints"]["usable"]}/{tb_["endpoints"]["candidates"]} usable, max reduction_en after '
  f'{tb_["endpoints"]["reduction_en_after_max"]:.4f}). In-domain copies are far apart: endpoint d2 p50 '
  f'{tb_["endpoints"]["pair_d2_p50"]:.0f}, max {tb_["endpoints"]["pair_d2_max"]:.0f} (E_phys sample: p50 '
  f'{np.median([p["d2"] for p in pp]):.0f}). {tb_["n_img"]} images, {tb_["iterations"]} iterations, '
  f'{tb_["converged"]}/{tb_["n_pairs"]} converged (final force p50 {tb_["force_final_p50"]:.3f}, max '
  f'{tb_["force_final_max"]:.3f}), {tb_["gradient_rows_neb"]} gradient rows. The converged pairs are the short ones: '
  f'in-domain d2 p50 {g["trainer"]["d2_converged_p50"]:.0f} against {g["trainer"]["d2_unconverged_p50"]:.0f} for the '
  f'{tb_["n_pairs"] - tb_["converged"]} that did not converge. {tb_["pairs_with_interior_minima"]} trainer bands pass '
  f'an interior minimum (prominence >= 0.05 nats), {g["trainer"]["converged_with_interior_minima"]} of the '
  f'{tb_["converged"]} converged ones among them ({g["trainer"]["converged_below_both_ends"]} dip below both '
  f'endpoints), so the trainer reward between in-domain copies is itself bumpy; cut at those minima, the converged '
  f'bands give {g["trainer"]["converged_hops_above_higher"]["n"]} hops of p50 '
  f'{g["trainer"]["converged_hops_above_higher"]["p50"]:.2f} / max {g["trainer"]["converged_hops_above_higher"]["max"]:.2f} '
  f'nats above the higher and p50 {g["trainer"]["converged_hops_above_lower"]["p50"]:.2f} / max '
  f'{g["trainer"]["converged_hops_above_lower"]["max"]:.2f} above the lower adjacent band minimum (band-image energies; '
  f'these minima were not identified). Wall along the band p50 '
  f'{tb_["wall_max_along_band"]["p50"]:.2f}, p90 {tb_["wall_max_along_band"]["p90"]:.2f} nats. That run evaluated '
  f'endpoint B outside the chart box for 12 pairs (fixed in the code afterwards, not rerun: budget); its band barriers '
  f'here are recomputed with both endpoints in the chart (s4c_path_bound.py), and the wrong endpoint value also entered '
  f'the tangent of the last image for those pairs.')
A('')
A('Table 5a. The E_phys NEB sample, one row per crystal pair (crystals named by E rank, X01 lowest). E in kT above X01 '
  '(the endpoint is the census copy nearest the partner, which can be the crystal\'s higher mirror class); d2 = '
  'squared thermal distance between the endpoints; band max = the band maximum above the higher / lower endpoint '
  '(upper bounds on the pair\'s minimax level); passes = crystals whose basins the band passes on the way (interior '
  'minima); max drains to = the two crystals reached by steepest descent from the band maximum; trainer along band = '
  'the trainer reward (adds reduction wall, chart Jacobian, density) along the E_phys band, above the higher endpoint.')
A('')
A('| pair | E_a (kT) | E_b (kT) | d2 | straight line (kT) | band max above higher (kT) | band max above lower (kT) | '
  'passes | max drains to | trainer along band (nats) |')
A('|---|---|---|---|---|---|---|---|---|---|')
bands = {tuple(r['pair']): r for r in g['bands']}
key = lambda p: (rank[p['crystals'][0]], rank[p['crystals'][1]])
for p in sorted(pp, key=key):
    a, b = p['crystals']
    r = bands[(name(a), name(b))]
    A(f'| {name(a)}-{name(b)} | {p["E_kT"][0]:.2f} | {p["E_kT"][1]:.2f} | {p["d2"]:.0f} | {p["line_hi"]:.2f} | '
      f'{p["band_hi"]:.2f} | {p["band_lo"]:.2f} | {", ".join(r["via"]) or "-"} | '
      f'{"/".join(r["max_drains_to"])}{"" if r["max_drains_to_pair"] else " *"} | {p["trainer_band_hi"]:.2f} |')
A('')
A('* = the band maximum drains to a crystal other than the pair on at least one side.')
A('')
A('Table 5b. The trainer-reward NEB between in-domain copies of the same pairs (f_T = -log R, nats). In-domain d2 = '
  'squared thermal distance between the closest in-domain copies; band = band maximum above the higher / lower '
  'endpoint, recomputed with both endpoints in the chart; path bound = maximum along the final band at 8 points per '
  'segment (an upper bound whether or not the band converged).')
A('')
A('| pair | in-domain d2 | trainer straight line | trainer band above higher | trainer band above lower | '
  'trainer path bound | converged |')
A('|---|---|---|---|---|---|---|')
qbd = {tuple(p['crystals']): dict(p, band_hi=s4c['trainer']['per_pair_band_hi'][k],
                                  band_lo=s4c['trainer']['per_pair_band_lo'][k], pb=s4c['trainer']['per_pair_hi'][k])
       for k, p in enumerate(s4b['per_pair'])}
for p in sorted(pp, key=key):
    a, b = p['crystals']
    t_ = qbd[(a, b)]
    A(f'| {name(a)}-{name(b)} | {t_["d2"]:.0f} | {t_["line_hi"]:.2f} | {t_["band_hi"]:.2f} | {t_["band_lo"]:.2f} | '
      f'{t_["pb"]:.2f} | {"yes" if t_["converged_it"] >= 0 else "no"} |')
A('')
A('### Connectivity')
A('')
A('Connectivity is read from the disconnectivity graph (Becker and Karplus 1997; Wales): the tested edges are added in '
  'order of their level (hop maximum), and each merge of two superbasins is scored by its barrier above each '
  'superbasin\'s bottom, where a walker settles. Two rules at threshold t: **escape** = the merge counts when the '
  'barrier above the LOWER bottom is <= t (both sides can climb into each other); **relaxation** = when the barrier '
  'above the HIGHER bottom is <= t. In a two-state picture the relaxation time is set by the faster exit, the one out '
  'of the less-weighted superbasin; that is the higher-bottom barrier when the shallower superbasin also carries less '
  'weight, which fails for X01 (lowest in E, third by free energy), so the two rules bracket the relaxation barrier. '
  'The earlier version of this report scored each edge by its own endpoints (per-edge rule); that misses funnels: from '
  'X04 the single hop to X20 is 2.2 kT, but X20 sits 1.9 kT above X04, so the route on to the network climbs 3.0 kT '
  'above X04.')
A('')
cn = g['connectivity']
A('Table 6. Number of groups among the 20 lowest crystals (in brackets: the largest group\'s size, and its F_HJ / E '
  f'weight over all 51 crystals) at each threshold. Edges: the {g["edges"]["band"]} NEB hops plus '
  f'{g["edges"]["descent"]} descent edges (s4e_graph.py); the last column adds the {g["edges"]["line"]} straight-line '
  'bounds over all 51 crystals. Every edge is an upper bound on its minimax '
  'level and each crystal was tested against only its 2 nearest neighbours, so untested routes can only lower the '
  'group counts.')
A('')
A('| threshold (kT) | escape rule | relaxation rule | per-edge rule, higher endpoint (earlier report) | '
  'all 51 with straight lines, relaxation rule |')
A('|---|---|---|---|---|')
fmt = lambda v: f'{v["groups"]} ({v["largest"]}; {v["largest_w_FHJ"]:.2f} / {v["largest_w_E"]:.2f})'
for t, c in cn.items():
    A(f'| {t} | {fmt(c["escape"])} | {fmt(c["relaxation"])} | {c["per_edge_downhill"][0]} ({c["per_edge_downhill"][1]}) | '
      f'{c["all51_relaxation"]["groups"]} ({c["all51_relaxation"]["largest"]}) |')
A('')
mg = [m for m in g['merges'] if m['above_higher_bottom'] >= 1.0]
A(f'Table 7. The disconnectivity merges whose barrier above the higher bottom is at least 1 kT ({len(mg)} of '
  f'{len(g["merges"])}; the other merges are all below 1 kT above the higher bottom). Superbasins are named by their '
  'lowest crystal; level and bottoms in kT above X01.')
A('')
A('| level (kT above X01) | joins | through the edge | bottoms (kT above X01) | barrier above higher bottom (kT) | '
  'barrier above lower bottom (kT) |')
A('|---|---|---|---|---|---|')
for m in mg:
    A(f'| {m["S_kT"]:.2f} | {m["joins"][0]} + {m["joins"][1]} | {m["via"][0]}-{m["via"][1]} ({m["kind"]}) | '
      f'{m["bottoms_kT"][0]:.2f}, {m["bottoms_kT"][1]:.2f} | {m["above_higher_bottom"]:.2f} | '
      f'{m["above_lower_bottom"]:.2f} |')
A('')
sb3 = g['superbasins_relaxation_3kT']
mret = {tuple(r['superbasin']) if isinstance(r['superbasin'], list) else r['superbasin']: r
        for r in g['metropolis_retention_by_superbasin']}
A('Table 8. The superbasins at relaxation threshold 3 kT (the metastable states at the trainer kT), with their weight '
  '(F_HJ harmonic / exp(-E/kT), over all 51 crystals), the lowest tested exit above their bottom, and the stored '
  'Metropolis runs started inside them (phys_coverage, 2026-10-17: 1500 steps at kT; retention = share of quenched '
  'states still in the start chart copy, so moving to another copy of the same crystal counts as leaving).')
A('')
A('| superbasin | crystals | bottom (kT above X01) | weight F_HJ | weight E | lowest exit above bottom (kT) | '
  'Metropolis starts | retention range |')
A('|---|---|---|---|---|---|---|---|')
for s_ in sb3:
    r = mret.get(tuple(s_['members']))
    nmem = len(s_['members'])
    lab_ = s_['members'][0] if nmem == 1 else f'{s_["members"][0]} group'
    memtxt = ', '.join(s_['members']) if nmem <= 4 else f'{nmem}: {", ".join(s_["members"][:6])}, ...'
    rng = f'{r["min"]:.2f}-{r["max"]:.2f}' if r else '-'
    A(f'| {lab_} | {memtxt} | {s_["bottom_E_kT"]:.2f} | {s_["w_FHJ"]:.3f} | {s_["w_E"]:.3f} | '
      f'{s_["exit_above_bottom_kT"]:.2f} | {r["starts"] if r else 0} | {rng} |')
rr = mret['outside the lowest 20']
A(f'| (crystals untested or above the lowest 20) | {ncry - sum(len(s_["members"]) for s_ in sb3)} | - | '
  f'{1 - sum(s_["w_FHJ"] for s_ in sb3):.3f} | {1 - sum(s_["w_E"] for s_ in sb3):.3f} | - | {rr["starts"]} | '
  f'{rr["min"]:.2f}-{rr["max"]:.2f} |')
A('')
met = g['metropolis_retention_by_crystal']
A(f'Inside the main group the Metropolis retention is low (median '
  f'{next(r for r in g["metropolis_retention_by_superbasin"] if "X03" in r["superbasin"])["median"]:.2f}) '
  f'except for starts in X11 ({", ".join(f"{v:.2f}" for v in met["X11"])}), X13 ({", ".join(f"{v:.2f}" for v in met["X13"])}) '
  f'and X17 ({", ".join(f"{v:.2f}" for v in met["X17"])}), which the tested hops do not explain (X11 joins the group at '
  f'1.5 kT on the relaxation rule); the Metropolis start copies need not be the NEB endpoint copies.')
A('')
A('Table 9. Per crystal (lowest 20): energy and harmonic free energy above their minima over the 51 crystals, '
  'weights, the lowest single-hop climb out of it over any tested edge (from the minimum the edge attaches to), and the '
  'threshold at which it joins the X03 group under each rule (0.05 kT grid).')
A('')
A('| crystal | E (kT above X01) | F_HJ (kT above min) | weight F_HJ | weight E | lowest single-hop exit (kT, to) | '
  'joins X03 group, escape rule (kT) | joins X03 group, relaxation rule (kT) |')
A('|---|---|---|---|---|---|---|---|')
for r in g['escape_per_crystal']:
    if int(r['crystal'][1:]) > 20:
        continue
    A(f'| {r["crystal"]} | {r["E_kT"]:.2f} | {r["F_HJ_kT"]:.2f} | {r["w_FHJ"]:.3f} | {r["w_E"]:.3f} | '
      f'{r["single_hop_escape_kT"]:.2f} ({r["via"]}) | {r["joins_X03_t_escape"]:.2f} | {r["joins_X03_t_relaxation"]:.2f} |')
A('')
m = res['metropolis_start_basin_share']
tbb = res['trainer_best_bound']
wH = res['weights_HJ_effective']
b05 = bs['0.5']
c2, c3, c4 = cn['2'], cn['3'], cn['4']
mx = {tuple(sorted(m_['joins'])): m_ for m_ in g['merges']}
sbn = lambda c: next(s_ for s_ in sb3 if c in s_['members'])
S01, S02, S03, S04 = sbn('X01'), sbn('X02'), sbn('X03'), sbn('X04')
m04, m01, m02 = mx[('X03', 'X04')], mx[('X01', 'X03')], mx[('X01', 'X02')]
main = set(S03['members'])
inner = [m_ for m_ in g['merges'] if set(m_['joins']) <= main]
core = [r['crystal'] for r in g['escape_per_crystal'] if r['crystal'] in main and r['joins_X03_t_relaxation'] <= 0.65]
retr = lambda S_: mret.get(tuple(S_['members']))
r01, r02, r04, r03 = retr(S01), retr(S02), retr(S04), retr(S03)
d2_ratio = tb_['endpoints']['pair_d2_p50'] / np.median([p['d2'] for p in pp])
A('## 4. Verdict (observation, not a decision)')
A('')
A(f'On the physical energy at the trainer kT ({kT} kJ/mol) the MIPCAS low-energy landscape is **neither a shallow '
  f'mixing network nor isolated deep wells: it is four metastable superbasins behind barriers of about '
  f'{m04["above_higher_bottom"]:.0f}-{m02["above_lower_bottom"]:.0f} kT, and '
  f'the largest of them is itself a shallow network of minima**. The numbers that decide it:')
A('')
A(f'1. Distinct minima are many, basins fewer: {s2["counts_E_crystals"]["2"]} crystals within 2 kT by energy '
  f'({s2["counts_FHJ_crystals"]["2"]} by harmonic free energy) and {s2["n_crystals"]} within '
  f'{s2["census_E_range_kT"]:.1f} kT (census-limited); merging minima whose lip is below 0.5 kT leaves '
  f'{b05["n_basins_within2"]} basins within 2 kT and {b05["n_basins_low20"]} among the lowest 20, and the effective '
  f'number of populated states falls from {wH["participation"]:.0f} (crystals) to {b05["participation_FHJ"]:.1f} '
  f'(F_HJ weights; {b05["participation_E"]:.1f} with energy-only weights).')
A(f'2. Single hops are low: the {g["hop_above_higher"]["n"]} elementary hops along the NEB bands rise '
  f'{g["hop_above_higher"]["p50"]:.2f} kT above their higher minimum at p50 ({g["hop_above_higher"]["p90"]:.2f} at p90) '
  f'and {g["hop_above_lower"]["p50"]:.2f} kT above their lower minimum ({g["hop_above_lower"]["p90"]:.2f} at p90).')
A(f'3. But the deep wells sit behind higher superbasin barriers. At the relaxation threshold 3 kT the lowest 20 '
  f'form {c3["relaxation"]["groups"]} groups (Table 8): the main group ({len(S03["members"])} crystals, bottom X03, '
  f'weight {S03["w_FHJ"]:.2f} F_HJ / {S03["w_E"]:.2f} E), the X04 funnel ({", ".join(S04["members"])}; '
  f'{S04["w_FHJ"]:.2f} / {S04["w_E"]:.2f}), X01 ({S01["w_FHJ"]:.2f} / {S01["w_E"]:.2f}) and X02 '
  f'({S02["w_FHJ"]:.3f} / {S02["w_E"]:.2f}). The superbasin barriers above the higher / lower bottom are '
  f'{m04["above_higher_bottom"]:.1f} / {m04["above_lower_bottom"]:.1f} kT (X04 funnel with the main group), '
  f'{m01["above_higher_bottom"]:.1f} / {m01["above_lower_bottom"]:.1f} kT (X01 with the rest) and '
  f'{m02["above_higher_bottom"]:.1f} / {m02["above_lower_bottom"]:.1f} kT (X02 with the rest). Under the escape rule '
  f'the lowest 20 form {c2["escape"]["groups"]} groups at 2 kT, '
  f'{c3["escape"]["groups"]} at 3 kT, {c4["escape"]["groups"]} at 4 kT and 1 only at 5 kT. The earlier read (2 groups '
  f'at 2 kT, 1 at 3 kT) scored each edge by its own endpoints and so overstated mixing.')
A(f'4. Inside the main group mixing is fast: its merges sit at most '
  f'{max(m_["above_higher_bottom"] for m_ in inner):.1f} kT above the higher bottom (Table 7), and its '
  f'{len(core)}-crystal core ({", ".join(core)}) joins X03 below 0.65 kT on the relaxation rule.')
A(f'5. The stored dynamics agree in direction: Metropolis starts in X01 and X02 kept '
  f'{min(r01["min"], r02["min"]):.2f}-{max(r01["max"], r02["max"]):.2f} of their states in the start copy after 1500 '
  f'steps, X04 {r04["min"]:.2f}-{r04["max"]:.2f}, and the main group a median {r03["median"]:.2f} (with three '
  f'unexplained exceptions, X11, X13, X17).')
A(f'6. Straight-line bounds overstate the barrier by p50 {nb["overestimate_hi_diff"]["p50"]:.1f} kT on the same pairs '
  f'(straight line p50 {nb["line_hi"]["p50"]:.2f} vs band maximum {nb["band_hi"]["p50"]:.2f} kT), so the stored bounds '
  f'(p50 {sa["p50"]:.1f}, p90 {sa["p90"]:.1f} on the trainer reward) are not barrier estimates.')
A('')
A(f'Unresolved, and it decides between the two toys below: the sampler samples the trainer reward, which adds the '
  f'reduced-cell wall. Inside that domain the copies of physically neighbouring crystals are much farther apart (d2 '
  f'p50 {tb_["endpoints"]["pair_d2_p50"]:.0f} vs {np.median([p["d2"] for p in pp]):.0f}), and '
  f'{g["trainer"]["along_ephys_band_gt6"]}/28 of the physical bands cross more than 6 nats of wall. The trainer-reward '
  f'NEB converged only for {tb_["converged"]} pairs, the short ones (d2 p50 {g["trainer"]["d2_converged_p50"]:.0f} vs '
  f'{g["trainer"]["d2_unconverged_p50"]:.0f}); there the barriers look like the physical ones (p50 '
  f'{np.median(tb[tconv]):.2f} nats above the higher endpoint, <= {tbl[tconv].max():.1f} above the lower). For the '
  f'other {tbb["n_unconverged"]} only loose upper bounds exist (min of straight line and final path: p50 '
  f'{tbb["unconverged_p50"]:.0f}, min {tbb["unconverged_min"]:.0f} nats), so the converged subset says nothing about '
  f'the long pairs.')
A('')
A("What it implies for the toy after O2 (observation for the owner's choice), as two variants:")
A(f'- **Physics-like** (holds if the trainer reward adds no barriers of its own): about 4 metastable basins with '
  f'weights near {S03["w_FHJ"]:.2f}, {S04["w_FHJ"]:.2f}, {S01["w_FHJ"]:.2f}-{S01["w_E"]:.2f} and '
  f'{S02["w_FHJ"]:.2f}-{S02["w_E"]:.2f} (F_HJ-E), behind barriers of about '
  f'{m04["above_higher_bottom"]:.1f}-{m02["above_lower_bottom"]:.1f} kT above their bottoms (X04 funnel '
  f'{m04["above_higher_bottom"]:.1f}-{m04["above_lower_bottom"]:.1f}, X01 {m01["above_higher_bottom"]:.1f}-'
  f'{m01["above_lower_bottom"]:.1f}, X02 {m02["above_higher_bottom"]:.1f}-{m02["above_lower_bottom"]:.1f}; the '
  f'range is the two rules); the heaviest basin '
  f'internally rough ({len(core)}-{len(S03["members"])} minima, lips mostly below 0.5 kT, internal barriers <= '
  f'{max(m_["above_higher_bottom"] for m_ in inner):.1f} kT); the deepest well by '
  f'energy (X01) narrow, so it ranks third by free energy (E and F rankings differ by about 1 kT); wells far apart '
  f'relative to their width (thermal d2 between neighbours 15-470) and strongly anisotropic (Hessian eigenvalues '
  f'{res["hessian_spectrum"]["eig_median_sorted"][0]:.0f} to {res["hessian_spectrum"]["eig_median_sorted"][-1]:.0f} '
  f'nats per latent unit^2, median condition number {res["hessian_spectrum"]["condition_p50"]:.0f}); 12 dimensions. '
  f'The current 1D toy\'s single 6 kT barrier is higher than every measured superbasin barrier (largest '
  f'{m02["above_lower_bottom"]:.1f} kT, X02 with the rest, above X01).')
A(f'- **Chart with walls** (holds if the reduced-cell wall matters): the same basins, but each crystal reachable only '
  f'through its in-domain copies, about {d2_ratio:.0f} times farther apart in thermal d2, with barriers between '
  f'distant copies that are not measured here (upper bounds p50 {tbb["unconverged_p50"]:.0f} nats).')
A('Choosing between them needs the trainer-reward barriers between in-domain copies of the long pairs: a string-method '
  'or smaller-step NEB rerun, roughly 0.3-0.7M trainer-reward rows (15-30 min at 3 CPU threads).')
A('')
A('## 5. Limits')
A('')
A('- The census holds only minima relaxed from prior anchors inside a ~7-nat window: nothing is known here above '
  '4.9 kT, and missing low minima would add wells, not remove them.')
A('- Harmonic weights carry about 1 nat of error per crystal (stored importance-sampling check of the Laplace '
  'masses), so superbasin weights and which bottom sets the relaxation barrier are indicative.')
A('- Each crystal of the lowest 20 was tested against only its 2 nearest neighbours (28 bands). Every edge is an upper '
  'bound on its minimax level, so untested routes can only lower the superbasin barriers and merge groups.')
A('- Only the climbing image of each band is a converged saddle; the other hop maxima are maxima of the path through '
  'the final images (sampled at 8 points per segment), upper bounds on the minimax level along that route.')
A('- Crystals are single nodes with their lowest mirror class as bottom (owner rule: mirror images are the same '
  'crystal). A hop that attaches to the higher mirror class (up to 0.68 kT above the other) is measured from that '
  'class in Table 9 and from the crystal bottom in Tables 6-8.')
A('- The mirror merge uses one relaxation per partner description and keeps only mutual links; 16 classes have no '
  'stored mirror partner.')
A('- Metropolis retention counts the start chart copy, not the crystal, so it understates retention in a crystal.')
A('')
open(os.path.join(OUT, 'mipcas_regime.md'), 'w').write('\n'.join(L))
print('\n'.join(L))
