"""The crystal energy of a latent row as the canonical crystal config scores it (read-only on code and data).

configs/mk_dev.yaml: energy_function 'elj', space group 2, Z' 1, energy_config.temperature kT = 2.5 kJ/mol,
crystal_coordinates 'latent'. The energy object is built exactly as train.py builds it
(train.py::energy_function_kwargs -> energies.molecular_crystal.MolecularCrystal), with lj_coeff taken from the
prior's thermal_scaling_factor when it carries one and the soft energy clip armed from the prior's stored energies
(train.py, the init block after the prior is loaded). A latent row x [n, 12] becomes a crystal by
MolecularCrystal.instantiate_crystals -> MolCrystalData.latent_to_cell_params and is scored by
batched_analyze_crystal_batch -> analyze(['reduction_en', 'elj', ...]) -> generator_energy; the returned total
energy E (kJ/mol, includes the density, reduction and bounding terms and the latent-to-physical Jacobian) gives the
target density over the latent chart, log R = -E / kT (MolecularCrystal.energy divides by the temperature).
"""
import os
import sys

import torch

from common import ES

CONFIG = os.path.join(ES, 'configs', 'mk_dev.yaml')


def build(prior_data=None, device='cpu'):
    cwd = os.getcwd()
    os.chdir(ES)
    try:
        from train import energy_function_kwargs
        from energies.molecular_crystal import MolecularCrystal
        from utils import get_train_args
        args = get_train_args(['--config', CONFIG])
        ef = MolecularCrystal(**energy_function_kwargs(args, device))
    finally:
        os.chdir(cwd)
    T = float(args.energy_config.temperature)
    if prior_data is not None and 'thermal_scaling_factor' in prior_data:
        ef.lj_coeff = float(prior_data['thermal_scaling_factor'])
    return args, ef, T


def arm_clip(ef, energies, T):
    if getattr(ef, 'reward_range', None) is not None:
        e = energies[torch.isfinite(energies)].float()
        ef.set_reward_clip((-e / T).tolist())


@torch.no_grad()
def score(ef, x, crystals, T, chunk=256):
    """Total energy E [n] (kJ/mol, the trainer's gfn_energy) of latent rows x [n, 12] built on `crystals` (a batch of
    n crystal rows that supply the molecule)."""
    out = []
    for lo in range(0, x.shape[0], chunk):
        idx = torch.arange(lo, min(lo + chunk, x.shape[0]))
        c = crystals.subsample_new_batch(idx)
        with ef.allow_unreferenced():
            e = ef.batched_analyze_crystal_batch(x[idx].float(), c, T * torch.ones(len(idx)), return_batch=False,
                                                 internal_oom_recovery=False)
        e = e[0] if isinstance(e, tuple) else e
        out.append(e.detach().double().cpu())
    return torch.cat(out)
