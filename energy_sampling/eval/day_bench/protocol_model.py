"""Raw samples from one of our trained crystal samplers for the benchmark protocol. The policy is conditioned on Day's own
conformer (the protocol's constant conformer, so nothing is substituted), its draws are built into crystals with no
energy call, and each is written as protocol_random writes a random start: ``cifs/sample_sg<sg>_<k>.extxyz`` with a
molecule label per atom.

Draws per space group (--weights), over the groups the checkpoint was trained on:
  uniform  equal shares;
  csd      the groups' bare CSD frequencies (csd_statistics.json, --population), renormalised over the model's groups;
  level    p(g | m) = softmax_g [log b_g + L(m, g) - mu_g]: the csd shares b_g moved by how far the molecule's level
           L(m, g) sits from mu_g, the checkpoint's mean level over a reference panel of its training molecules
           (models/group_draw.py::centered_group_logits, docs/wiki/space-group-levels.md). Needs --panel, a file
           eval/day_bench/level_panel.py builds from the same checkpoint. A sampling allocation, not a thermodynamic
           group preference.
Each share is turned into whole draws by largest remainder (protocol_random.allocate). allocation.json records the
weights, the counts and the checkpoint.

The checkpoint is read without its training prior or condition files (eval/cond_panel/sampler.py::load_run needs both):
only the policy and the crystal builder are rebuilt. A policy that reads a trunk (force term or state features) is
refused.

usage (licensed CSD Python API, for the reference conformer's SMILES):
    python -m eval.day_bench.protocol_model OUT_DIR REFCODE CONFORMER CHECKPOINT CONFIG N [SEED]
        [--weights uniform|csd|level] [--panel PANEL_JSON] [--population CHNOF_zp1] [--device cuda] [--chunk 256]
"""
import argparse
import json
import math
import os

import numpy as np
import torch
import yaml
from ase.io import write

from eval.day_bench.p1_relax import to_atoms
from eval.day_bench.protocol_random import allocate, csd_frequencies
from eval.day_bench.protocol_refine import labelled

WEIGHTS = ('uniform', 'csd', 'level')


def group_shares(method, groups, population='CHNOF_zp1', logits=None, panel_mean=None):
    """{group: share} over ``groups``: equal, CSD frequency renormalised over them, or softmax of the level logits
    ([G], one molecule, in the order of ``groups``) centred on the panel's mean levels (panel_mean [G]) and shifted
    to the CSD frequencies."""
    groups = [int(g) for g in groups]
    if method == 'uniform':
        return {g: 1.0 / len(groups) for g in groups}
    if method == 'csd':
        return csd_frequencies(population, groups=groups)
    if method == 'level':
        from models.group_draw import centered_group_logits
        if logits is None or len(logits) != len(groups):
            raise ValueError(f'level weights need one logit per group ({len(groups)})')
        if panel_mean is None:
            raise ValueError('level weights need --panel (eval/day_bench/level_panel.py, same checkpoint)')
        b = csd_frequencies(population, groups=groups)
        log_b = torch.tensor([math.log(b[g]) for g in groups], dtype=torch.float64)
        p = torch.softmax(centered_group_logits(logits, panel_mean, log_b), -1)
        return {g: float(v) for g, v in zip(groups, p)}
    raise ValueError(f'weights {method!r}: one of {WEIGHTS}')


def load_policy(checkpoint, config, device):
    """(policy, crystal builder, config, temperature, rollout length) of an archive: load_run's policy and
    MolecularCrystal construction, without the prior, the condition files or the registry."""
    from energies.molecular_crystal import MolecularCrystal
    from models.nf_policy import build_policy
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
    with open(config, encoding='utf-8') as fh:
        cfg = yaml.safe_load(fh)
    pdef, ec = ck['problem_def'], dict(cfg['energy_config'])
    for key in ('energy_function', 'space_groups', 'z_primes'):
        if pdef.get(key) != cfg[key]:
            raise ValueError(f'checkpoint problem_def {key}={pdef.get(key)!r}, config has {cfg[key]!r}')
    if float(pdef['energy_config']['temperature']) != float(ec['temperature']):
        raise ValueError(f"checkpoint T {pdef['energy_config']['temperature']} != config T {ec['temperature']}")
    gfn = build_policy(dict(ck['gfn_config'], device=device)).to(device)
    gfn.load_state_dict(ck['model_eval'] if 'model_eval' in ck else ck['model_train'], strict=True)
    gfn.eval()
    if ck.get('pb_frozen') is not None:
        gfn.freeze_backward_policy(source_state=ck['pb_frozen'])
    if getattr(gfn, 'force_on', False) or getattr(gfn, 'features_on', False):
        raise NotImplementedError('this policy reads a trunk (force term or state features): not supported here')
    keys = ('energy_function', 'mlip_path', 'space_groups', 'z_primes', 'sg_conditioning', 'temperature_conditioning',
            'zp_conditioning', 'vector_conditioning', 'vector_conditioning_dim', 'embedding_conditioning',
            'embedding_conditioning_dim')
    energy_config = {k: cfg.get(k, False if k.endswith('conditioning') else None) for k in keys}
    energy_config.update(ec, device=device, internal_oom_recovery=False)
    if energy_config.get('exp6_smiles') and not os.path.isfile(energy_config['exp6_smiles']):
        # the run's charge table lives on the cluster; crystals are built here with no energy call, so no charge is
        # read: an empty table stands in for it
        import tempfile
        empty = os.path.join(tempfile.mkdtemp(), 'no_smiles.tsv')
        with open(empty, 'w') as fh:
            fh.write('key\tsmiles\n')
        energy_config['exp6_smiles'] = empty
    ef = MolecularCrystal(**energy_config)
    step = int(ck['modeller_state']['step_ind'])
    return gfn, ef, cfg, float(ec['temperature']), int(ck.get('train_T') or cfg.get('eval_T') or 1), step


def condition_row(z, pos, identifier):
    """One molecule as a condition row (a pool row's layout: x one zero per atom, MolData's own radius and volume); the
    cell is a placeholder that instantiate_crystals overwrites."""
    from mxtaltools.dataset_utils.data_classes import MolCrystalData, MolData
    mol = MolData(z=torch.as_tensor(z, dtype=torch.long), pos=torch.as_tensor(pos, dtype=torch.float32),
                  x=torch.zeros(len(z), 1), identifier=identifier, do_mol_analysis=True)
    return MolCrystalData(molecule=mol, sg_ind=2, cell_lengths=torch.full((3,), 20.0),
                          cell_angles=torch.full((3,), math.pi / 2), aunit_centroid=torch.full((3,), 0.25),
                          aunit_orientation=torch.zeros(3), aunit_handedness=torch.ones(1), identifier=identifier,
                          z_prime=torch.ones(1, dtype=torch.long), max_z_prime=1, do_box_analysis=False)


def conditioned(ef, row, n, g, temperature, device):
    """n copies of ``row`` on the device, in the standard molecule frame, conditioned on group g: (batch, condition)."""
    from mxtaltools.dataset_utils.utils import collate_data_list
    mb = collate_data_list([row]).subsample_new_batch(torch.zeros(n, dtype=torch.long)).to(device)
    mb.orient_molecule(mode='standard')
    mb, _, cond, _ = ef.condition_samples(mb, temperature=torch.full((n,), temperature, device=device),
                                          sg_inds=torch.full((n,), int(g), dtype=torch.long, device=device),
                                          z_primes=torch.ones(n, dtype=torch.long, device=device))
    return mb, cond.to(device)


@torch.no_grad()
def level_logits(gfn, ef, row, groups, temperature, device):
    """[G] L(m, g) of the molecule under each group."""
    from models.group_draw import level_group_logits
    mb, _ = conditioned(ef, row, 1, groups[0], temperature, device)
    return level_group_logits(gfn, lambda g: conditioned(ef, row, 1, g, temperature, device), mb, groups)[0].cpu()


@torch.no_grad()
def draw_crystals(gfn, ef, row, g, n, temperature, eval_T, device, seed, chunk):
    """n crystals of the molecule in group g, one forward draw each, built with no energy call: a list of single CPU
    crystals. Each chunk is split into crystals as soon as it is built: a chunk batch kept while the next one is built
    had its slice bookkeeping overwritten by the next (2026-11-30, imidazole, chunks of 256 and 240: batch_to_list
    raised on the first), so no chunk batch outlives its own iteration."""
    from utils import get_gfn_init_state, uniform_discretizer
    out = []
    for k, lo in enumerate(range(0, n, chunk)):
        m = min(chunk, n - lo)
        torch.manual_seed(seed + 1000 * int(g) + k)
        mb, cond = conditioned(ef, row, m, g, temperature, device)
        states, *_ = gfn.get_traj_fwd(get_gfn_init_state(m, ef.data_ndim, device),
                                      lambda b: uniform_discretizer(b, eval_T), None, cond, mb)
        out.extend(ef.instantiate_crystals(states[:, -1].float(), mb).cpu().detach().batch_to_list())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out_dir')
    ap.add_argument('refcode')
    ap.add_argument('conformer')
    ap.add_argument('checkpoint')
    ap.add_argument('config')
    ap.add_argument('n', type=int)
    ap.add_argument('seed', nargs='?', type=int, default=0)
    ap.add_argument('--weights', default='csd', choices=WEIGHTS)
    ap.add_argument('--panel', default=None,
                    help='level weights: panel file of this checkpoint (eval/day_bench/level_panel.py)')
    ap.add_argument('--population', default='CHNOF_zp1')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--chunk', type=int, default=256)
    ap.add_argument('--vram', type=float, default=0.4, help='share of GPU memory this process may use')
    a = ap.parse_args()
    if a.device.startswith('cuda'):
        torch.cuda.set_per_process_memory_fraction(a.vram)
    from ccdc import io as ccdc_io
    from eval.day_bench.day_landscape import load_reference
    ref = load_reference(a.refcode, a.conformer, ccdc_io.EntryReader('CSD'))
    gfn, ef, cfg, temperature, eval_T, step = load_policy(a.checkpoint, a.config, a.device)
    groups = [int(g) for g in cfg['space_groups']]
    row = condition_row(np.asarray(ref.mol.z), np.asarray(ref.mol.pos), f'day_{a.refcode.lower()}')
    logits = level_logits(gfn, ef, row, groups, temperature, a.device) if a.weights == 'level' else None
    if a.weights == 'level' and a.panel is None:
        raise ValueError('level weights need --panel (eval/day_bench/level_panel.py, same checkpoint)')
    from eval.day_bench.level_panel import read_panel
    panel_mean = read_panel(a.panel, a.checkpoint, groups) if a.weights == 'level' else None
    if logits is not None and float(logits.max() - logits.min()) == 0.0:
        # an MLE-only checkpoint: the level head's output layer is still at its zero init, so its "weights" would be
        # uniform by accident (pool8sg4_nov20 mle4 at step 125,000 is one)
        raise ValueError(f'the level head gives every group the same logit {float(logits[0]):g}: it is untrained here; '
                         f'pass --weights uniform or csd')
    shares = group_shares(a.weights, groups, a.population, logits, panel_mean)
    counts = allocate(shares, a.n)
    print(f'{os.path.basename(a.checkpoint)} (step {step}), {a.refcode}: {a.weights} weights '
          + ', '.join(f'{g}: {shares[g]:.3f} -> {counts.get(g, 0)}' for g in groups), flush=True)
    raw = os.path.join(a.out_dir, 'cifs')
    os.makedirs(raw, exist_ok=True)
    for g, n_g in sorted(counts.items()):
        k = 0
        for c in draw_crystals(gfn, ef, row, g, n_g, temperature, eval_T, a.device, a.seed, a.chunk):
            write(os.path.join(raw, f'sample_sg{g}_{k:05d}.extxyz'), labelled(to_atoms(c), ref), format='extxyz')
            k += 1
        print(f'space group {g}: {k} draws written to {raw}', flush=True)
    with open(os.path.join(a.out_dir, 'allocation.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(checkpoint=a.checkpoint, config=a.config, step=step, refcode=a.refcode, conformer=a.conformer,
                       n=a.n, seed=a.seed, weights=a.weights, population=a.population, groups=groups,
                       level_logits=None if logits is None else [float(v) for v in logits],
                       panel=a.panel, panel_mean=None if panel_mean is None else [float(v) for v in panel_mean],
                       shares={str(g): v for g, v in shares.items()}, counts={str(g): v for g, v in counts.items()},
                       temperature=temperature), fh, indent=1)


if __name__ == '__main__':
    main()
