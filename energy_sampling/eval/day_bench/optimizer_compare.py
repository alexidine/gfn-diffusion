"""The benchmark relaxer (``converge.fire``) against MXtalTools' built-in optimiser on the same raw draws.

Question: does the benchmark's FIRE end the same draws in the same basins, at the same energies, as MXtalTools'
``MolCrystalOps.optimize_crystal_parameters`` (``crystal_opt_utils.gradient_descent_optimization``, torch Rprop on
the full cell parameters, rigid molecules, P1 at Z' = Z), and at what cost in energy-and-gradient calls?

Inputs (read only):
- MOL_DIR: one molecule's benchmark folder (``small_dec17/<mol>``): ``<key>_refined/refine_<energy>.csv`` and its
  ``depth_0`` (raw, substituted) and ``depth_<max>`` (FIRE endpoint) extxyz files, ``ref_all/conformer.txt``.
- TOL: the molecule's identity tolerance (RDF distance, COMPACK-calibrated) to express distances in.

What it does, for N rebuilt draws of KEY with Z molecules per cell (evenly spaced over the csv):
1. rebuilds each draw's raw cell and its FIRE endpoint as ``protocol_score.rebuild`` does;
2. relaxes the raw cells with the built-in optimiser, one Rprop stage: exp-6 set ENERGY, step size ``--lr``, no
   compression, wrap centroids, at most ``--steps`` steps, rows stopping by ``convergence='grad'`` at ``--grad_tol``
   (largest absolute gradient component per block, loss per A or per rad, for ``--patience`` steps); the optimiser
   returns each row's lowest-energy recorded step;
3. evaluates both endpoints with ``converge.energy_grad`` and ``converge.measures`` (energy per molecule, kJ/mol;
   largest generalised force as FIRE measures it, kJ/mol per A or per rad);
4. RDF distance (``rdf_embed.rdfs``, ``crystal_rdf.compute_rdf_distance``) between the two endpoints of each draw,
   divided by TOL: below 1 means the two optimisers ended the draw in one identity class.
5. with ``--polish F``: both endpoint sets relaxed on by ``converge.fire`` (step cap 0.1) to largest force F (at most
   ``--polish_steps`` steps), so a disagreement left by the loose stopping rule is told apart from a different basin:
   rdf/tol between the two polished endpoints, and between each endpoint and its own polished state.

Outputs: a per-draw table and a summary on stdout; with ``--out``, the per-draw table as CSV.

usage (licensed CSD Python API; CPU):
    python -m eval.day_bench.optimizer_compare MOL_DIR REFCODE KEY TOL [--z 2] [--n 20] [--energy exp6_tuned]
        [--depth 500] [--steps 500] [--lr 0.05] [--grad_tol 1.93] [--patience 5] [--out CSV]
        [--polish 0.01] [--polish_steps 2000]
"""
import argparse
import csv
import os
import time

import numpy as np
import torch

from eval.day_bench.converge import energy_grad, fire, measures, prepare
from eval.day_bench.p1_relax import EXP6, target_of
from eval.day_bench.protocol_score import rebuild
from mxtaltools.dataset_utils.utils import collate_data_list


def evaluate(crystals, energy):
    """(energy per molecule [n], largest generalised force [n]) of ``crystals`` under the named exp-6 set."""
    b, x = prepare(collate_data_list(crystals))
    e, g, T = energy_grad(b, x, energy, dict(EXP6[energy]))
    return e.numpy(), measures(g, T, b.z_prime.reshape(-1))['max'].numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mol_dir')
    ap.add_argument('refcode')
    ap.add_argument('key')
    ap.add_argument('tol', type=float)
    ap.add_argument('--z', type=int, default=2)
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--energy', default='exp6_tuned')
    ap.add_argument('--depth', type=int, default=500)
    ap.add_argument('--steps', type=int, default=500)
    ap.add_argument('--lr', type=float, default=0.05)
    ap.add_argument('--grad_tol', type=float, default=1.93)
    ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--out', default='')
    ap.add_argument('--polish', type=float, default=0.0)
    ap.add_argument('--polish_steps', type=int, default=2000)
    a = ap.parse_args()
    from ccdc import io as ccdc_io
    from eval.day_bench.day_landscape import load_reference
    from eval.day_bench.rdf_embed import rdfs
    from mxtaltools.analysis.crystal_rdf import compute_rdf_distance
    torch.set_num_threads(1)
    conformer = open(os.path.join(a.mol_dir, 'ref_all', 'conformer.txt')).read().strip()
    ref = load_reference(a.refcode, conformer, ccdc_io.EntryReader('CSD'))
    folder = os.path.join(a.mol_dir, f'{a.key}_refined')
    rows = [r for r in csv.DictReader(open(os.path.join(folder, f'refine_{a.energy}.csv')))
            if r['rebuilt'] == 'True' and r['z'] and int(r['z']) == a.z]
    rows = [rows[i] for i in np.unique(np.linspace(0, len(rows) - 1, a.n).round().astype(int))]
    raw, fire_end, kept = [], [], []
    for r in rows:
        c0, _, _ = rebuild(os.path.join(folder, 'depth_0', r['file']), ref, r['file'])
        c1, _, _ = rebuild(os.path.join(folder, f'depth_{a.depth}', r['file']), ref, r['file'])
        if c0 is not None and c1 is not None:
            raw.append(c0), fire_end.append(c1), kept.append(r)
    print(f'{len(kept)} of {len(rows)} draws rebuilt at depth 0 and {a.depth}', flush=True)

    stage = dict(optim_target=target_of(a.energy), exp6_kwargs=dict(EXP6[a.energy]), enforce_reduced=False,
                 compression_factor=0.0, cutoff=10, init_lr=a.lr, convergence_eps=1.0, convergence='grad',
                 grad_tol=a.grad_tol, grad_patience=a.patience, optimizer_func='rprop', anneal_lr=False,
                 grad_norm_clip=0.1, show_tqdm=False, max_num_steps=a.steps + 1, target_packing_coeff=None,
                 centroid_boundary='wrap')
    batch = collate_data_list(raw)
    t0 = time.time()
    out, rec = batch.optimize_crystal_parameters(return_record=True, intermediates_path=os.devnull, **stage)
    wall = time.time() - t0
    assert len(out) == len(raw), 'the optimiser dropped rows'
    conv = np.array([int(getattr(c, 'converged_step', torch.tensor([-1]))[0]) for c in out])
    best = torch.argmin(rec['loss'], dim=0).flatten().numpy()

    e_raw, f_raw = evaluate(raw, a.energy)
    e_fire, f_fire = evaluate(fire_end, a.energy)
    e_bi, f_bi = evaluate(out, a.energy)
    rdf, bins = rdfs(fire_end + list(out), device='cpu')
    n = len(kept)
    d = np.array([float(compute_rdf_distance(rdf[i][None, None], rdf[n + i][None, None], bins)) for i in range(n)])
    d_tol = d / a.tol

    pol = {}
    if a.polish:
        def dist(x, y):
            r_, b_ = rdfs(list(x) + list(y), device='cpu')
            return np.array([float(compute_rdf_distance(r_[i][None, None], r_[len(x) + i][None, None], b_))
                             for i in range(len(x))]) / a.tol
        t1 = time.time()
        pf, _, af, sf = fire(collate_data_list(fire_end), 'cpu', a.energy, dict(EXP6[a.energy]), a.polish,
                             a.polish_steps, max_step=0.1)
        pb, _, ab, sb = fire(collate_data_list(list(out)), 'cpu', a.energy, dict(EXP6[a.energy]), a.polish,
                             a.polish_steps, max_step=0.1)
        print(f'polish to {a.polish}: {time.time() - t1:.0f} s', flush=True)
        pol = dict(pe_fire=af['energy'].numpy(), pf_fire=af['max'].numpy(), ps_fire=sf,
                   pe_builtin=ab['energy'].numpy(), pf_builtin=ab['max'].numpy(), ps_builtin=sb,
                   p_rdf_over_tol=dist(pf, pb), fire_to_own_polish=dist(fire_end, pf),
                   builtin_to_own_polish=dist(list(out), pb))
    table = []
    for i, r in enumerate(kept):
        table.append(dict(file=r['file'], e_raw=e_raw[i], e_fire=e_fire[i], e_fire_csv=float(r[f'e_{a.depth}']),
                          fire_steps=int(r['steps']), f_fire=f_fire[i], e_builtin=e_bi[i],
                          builtin_stop_step=conv[i], builtin_best_step=int(best[i]), f_builtin=f_bi[i],
                          rdf_over_tol=d_tol[i], **{k: v[i] for k, v in pol.items()}))
    print(f'built-in optimiser: {wall:.0f} s for {n} rows x at most {a.steps} steps (one CPU thread)')
    print('caption: one row per draw (key %s, Z = %d, %s); energies kJ/mol per molecule under %s; forces = largest '
          'generalised force, kJ/mol per A or per rad; rdf/tol = RDF distance between the two endpoints over the '
          'identity tolerance %.4g (< 1: same identity class); builtin stop = step its grad rule stopped the row '
          '(-1: ran to the cap), best = step returned' % (a.key, a.z, os.path.basename(a.mol_dir), a.energy, a.tol))
    print(f'{"draw":<22}{"E raw":>9}{"E FIRE":>9}{"steps":>6}{"F FIRE":>8}{"E built":>9}{"stop":>6}{"best":>6}'
          f'{"F built":>9}{"rdf/tol":>9}')
    for t in table:
        print(f'{t["file"]:<22}{t["e_raw"]:9.1f}{t["e_fire"]:9.2f}{t["fire_steps"]:6d}{t["f_fire"]:8.2f}'
              f'{t["e_builtin"]:9.2f}{t["builtin_stop_step"]:6d}{t["builtin_best_step"]:6d}{t["f_builtin"]:9.2f}'
              f'{t["rdf_over_tol"]:9.2f}')
    de = e_bi - e_fire
    print(f'summary over {n} draws: E built-in - E FIRE median {np.median(de):+.2f} kJ/mol per molecule '
          f'(range {de.min():+.2f} to {de.max():+.2f}); same identity class (rdf/tol < 1) {int((d_tol < 1).sum())} '
          f'of {n}; FIRE steps median {int(np.median([t["fire_steps"] for t in table]))}; built-in rows stopped by '
          f'its grad rule {int((conv >= 0).sum())} of {n}, stop step median '
          f'{int(np.median(np.where(conv >= 0, conv, a.steps)))}; largest force median FIRE {np.median(f_fire):.2f}, '
          f'built-in {np.median(f_bi):.2f}; FIRE csv energy check max |diff| '
          f'{np.abs(e_fire - np.array([t["e_fire_csv"] for t in table])).max():.3f}')
    if pol:
        print(f'polished to largest force {a.polish}: {"draw":<22}{"E FIRE":>9}{"steps":>6}{"F":>7}{"E built":>9}'
              f'{"steps":>6}{"F":>7}{"rdf/tol":>9}{"FIRE->pol":>10}{"built->pol":>11}')
        for t in table:
            print(f'{"":<35}{t["file"]:<22}{t["pe_fire"]:9.2f}{t["ps_fire"]:6d}{t["pf_fire"]:7.3f}'
                  f'{t["pe_builtin"]:9.2f}{t["ps_builtin"]:6d}{t["pf_builtin"]:7.3f}{t["p_rdf_over_tol"]:9.2f}'
                  f'{t["fire_to_own_polish"]:10.2f}{t["builtin_to_own_polish"]:11.2f}')
        dp = pol['pe_builtin'] - pol['pe_fire']
        print(f'summary polished: E built-in - E FIRE median {np.median(dp):+.3f} (range {dp.min():+.3f} to '
              f'{dp.max():+.3f}); same identity class {int((pol["p_rdf_over_tol"] < 1).sum())} of {n}; reached '
              f'{a.polish}: FIRE {int((pol["pf_fire"] <= a.polish).sum())}, built-in '
              f'{int((pol["pf_builtin"] <= a.polish).sum())} of {n}; endpoint to own polished state rdf/tol median '
              f'FIRE {np.median(pol["fire_to_own_polish"]):.2f} (max {pol["fire_to_own_polish"].max():.2f}), '
              f'built-in {np.median(pol["builtin_to_own_polish"]):.2f} (max {pol["builtin_to_own_polish"].max():.2f}); '
              f'energy drop on polishing median FIRE {np.median(pol["pe_fire"] - e_fire):+.2f}, built-in '
              f'{np.median(pol["pe_builtin"] - e_bi):+.2f}')
    if a.out:
        with open(a.out, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)


if __name__ == '__main__':
    main()
