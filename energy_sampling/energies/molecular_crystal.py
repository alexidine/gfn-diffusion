import contextlib
import copy
import gc
import inspect
from argparse import Namespace
from time import sleep
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from energy_sampling.energies.base_set import BaseSet
from energy_sampling.energies.prior_flow import PriorFlow
from energy_sampling.energies.prior_knn import PriorKNN
from mxtaltools.common.geometry_utils import lat2sph_rotvec
from mxtaltools.common.utils import log_rescale_positive, is_cuda_oom
from mxtaltools.constants.space_group_feature_tensor import SG_FEATURE_TENSOR
from mxtaltools.constants.space_group_info import SYM_OPS
from mxtaltools.dataset_utils.data_class_methods.crystal_analysis import (COMPUTES_REQUIRE_CLUSTER, EXP6_DEFAULT_CHARGES,
                                                                          EXP6_DEFAULT_PARAMS, MolCrystalAnalysis)
from mxtaltools.dataset_utils.data_classes import MolCrystalData
from mxtaltools.dataset_utils.utils import collate_data_list
from mxtaltools.mlip_interfaces.AL_mace_utils import load_mace_model, drain_mace_phase_timing
from mxtaltools.mlip_interfaces.uma_utils import (init_uma_crystal_predictor,
                                                  drain_uma_phase_timing)


#: MolecularCrystal(crystal_coordinates=...): the trainer latent, or crystal_fd's fundamental-domain chart
CRYSTAL_COORDINATES = ('latent', 'fd')
#: the ens_dict keys MolecularCrystal.store_terms_from reads, in column order: the density wall and the PV term (energy
#: units, as mol_energy), the bounding plus reduction penalties and the FD chart's log reference (nats)
STORE_TERM_KEYS = ('density_energy', 'pressure_energy', 'penalty_nats', 'log_reference_nats')
#: the STORE_TERM_KEYS an analysed batch carries only for store_terms_from: noised_prior.strip_analysis_helpers drops
#: them before a batch is saved (density_energy and pressure_energy are row data a prior file has always held)
ANALYSIS_ONLY_KEYS = ('penalty_nats', 'log_reference_nats')
# The LJ-family computes are switched off smoothly over the last LJ_ENVELOPE_A Angstrom before the analysis cutoff
# (MXtalTools vdw_analysis.lj_cutoff_envelope) unless energy_config.analyze_kwargs sets lj_envelope itself (null =
# the hard cutoff). Owner 2026-11-19: the searches' value, so the energy is continuous and its gradient is the
# derivative of the energy (a hard cutoff drops every pair crossing it from the gradient).
LJ_FAMILY = ('lj', 'qlj', 'elj')
LJ_ENVELOPE_A = 1.0
#: energy routes whose analyze output is already per molecule (kJ/mol), so generator_energy does not divide it by z_prime
PER_MOLECULE_ENERGY_FUNCTIONS = ('uma', 'mace', 'exp6')
#: energy_config.exp6_kwargs as the exp6 route resolves it when a key is absent: MXtalTools' own 'exp6' compute defaults
EXP6_KWARGS_DEFAULT = {'params': EXP6_DEFAULT_PARAMS, 'charges': EXP6_DEFAULT_CHARGES}
#: the keys energy_config.exp6_kwargs accepts: compute_exp6_energy's exp6_* arguments, without the prefix (the crystal
#: search's exp6_kwargs convention). analyze forwards every keyword to every compute, so a misspelt key would be inert
EXP6_KWARGS_KEYS = tuple(p[len('exp6_'):] for p in
                         inspect.signature(MolCrystalAnalysis.compute_exp6_energy).parameters
                         if p.startswith('exp6_'))
#: exp6_kwargs charge models MXtalTools computes with RDKit from bond orders and formal charges (exp6_ff.rdkit_charges):
#: on the exp6 route these take them from each molecule's SMILES (energy_config.exp6_smiles), never from the geometry
EXP6_SMILES_CHARGES = ('mmff', 'gasteiger')


def read_smiles_table(path) -> dict:
    """{identifier: SMILES} from a tab-separated file whose header names the columns `key` (the molecule's identifier,
    as the condition files carry it) and `smiles`, e.g. a pool's <pool>_mols.tsv. Raises on a missing column, an empty
    SMILES, or one key given two different SMILES."""
    import csv
    table = {}
    with open(path, newline='') as fh:
        reader = csv.DictReader(fh, delimiter='\t')
        missing = [c for c in ('key', 'smiles') if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f'energy_config.exp6_smiles {path}: no column {missing} in the header '
                             f'{reader.fieldnames}; the table needs tab-separated columns key and smiles')
        for row in reader:
            key, smi = str(row['key']).strip(), str(row['smiles'] or '').strip()
            if not smi:
                raise ValueError(f'energy_config.exp6_smiles {path}: key {key!r} has an empty SMILES')
            if table.get(key, smi) != smi:
                raise ValueError(f'energy_config.exp6_smiles {path}: key {key!r} has two SMILES, '
                                 f'{table[key]!r} and {smi!r}')
            table[key] = smi
    return table


def _identifiers(batch):
    """batch.identifier as a list of str, one per row, or None when the batch carries none."""
    ident = getattr(batch, 'identifier', None)
    if ident is None:
        return None
    return [ident] if isinstance(ident, str) else [str(i) for i in ident]


def exp6_settings(value):
    """energy_config.exp6_kwargs resolved: a plain dict (yaml nests dicts as Namespaces) over EXP6_KWARGS_DEFAULT,
    keys sorted. Raises on a key compute_exp6_energy does not take (EXP6_KWARGS_KEYS). An `envelope` of None is
    dropped: it is compute_exp6_energy's own default (a sharp cutoff), so an explicit null and an absent key name one
    energy and one identity."""
    d = {} if value is None else (dict(vars(value)) if hasattr(value, '__dict__') else dict(value))
    bad = sorted(set(d) - set(EXP6_KWARGS_KEYS))
    if bad:
        raise ValueError(f'energy_config.exp6_kwargs: unknown keys {bad}; the exp6 compute takes {list(EXP6_KWARGS_KEYS)}')
    out = dict(EXP6_KWARGS_DEFAULT, **d)
    if out.get('envelope', 0) is None:
        del out['envelope']
    return {k: out[k] for k in sorted(out)}


def exp6_envelope_declared(value):
    """The exp6 route's cutoff switch, which a run must name (owner 2026-12-14: the switch is on unless a run is
    sharp by design): the envelope width in Angstrom, or None for an explicit `envelope: null`. Raises when
    exp6_kwargs does not carry the key."""
    d = {} if value is None else (dict(vars(value)) if hasattr(value, '__dict__') else dict(value))
    if 'envelope' not in d:
        raise ValueError("energy_config.exp6_kwargs.envelope is not set: name the exp-6 cutoff switch, a width in "
                         "Angstrom (1.0 tested), or null for a sharp cutoff by design (its energy steps as every pair "
                         "crosses the cutoff and its gradient omits the steps); it must match the store the run reads")
    return d['envelope']


def mlip_dispersion_settings(value):
    """energy_config.mlip_dispersion as a plain dict with sorted keys (yaml nests dicts as Namespaces), or None."""
    if value is None:
        return None
    d = dict(vars(value)) if hasattr(value, '__dict__') else dict(value)
    return {k: d[k] for k in sorted(d)}


def effective_analyze_kwargs(energy_function, analyze_kwargs):
    """energy_config.analyze_kwargs as the analysis runs it: a copy, with lj_envelope LJ_ENVELOPE_A added for an
    LJ-family energy that does not set it. Read by MolecularCrystal and by every identity of a scored file."""
    if isinstance(analyze_kwargs, Namespace):
        analyze_kwargs = vars(analyze_kwargs)
    out = dict(analyze_kwargs or {})
    if energy_function in LJ_FAMILY:
        out.setdefault('lj_envelope', LJ_ENVELOPE_A)
    return out
#: any radius: the FD chart's width and circle rows do not depend on it (only its length box does)
FD_LAYOUT_RADIUS = 4.0


#: crystal_coordinates 'fd': rows are clamped this far inside [-1, 1] before a crystal is built (fd_rows_to_params)
FD_OPEN_EPS = 1e-6

#: the packing-coefficient range density_penalty leaves unpenalised; also a pre-noised prior's default load window
#: (noised_prior.packing_window)
PACKING_COEFF_WINDOW = (0.55, 0.95)


def density_penalty(packing_coeff, turnover = 1, lo=None):
    """
    draw crystals into the physically reasonable region
    :param packing_coeff:
    :param lo: packing coefficient below which the loose side is penalised; None = PACKING_COEFF_WINDOW's lower end
    :return:
    """
    lo = PACKING_COEFF_WINDOW[0] if lo is None else lo
    hi = PACKING_COEFF_WINDOW[1]
    cp = packing_coeff.clamp_min(1e-6)          # numerical guard only, NOT a gradient cap
    u = F.relu(np.log(lo) - torch.log(cp))      # >0 when too loose; 0 in the physical region
    # quadratic onset, linear tail: C1 at u == turnover
    loose = torch.where(u <= turnover, u ** 2,
                        turnover ** 2 + 2 * turnover * (u - turnover))
    return loose + F.relu(cp - hi) ** 2

def screen_implausible_energy(mol_energy, below: float):
    """(energy, flagged) for cfg:energy_config.implausible_energy_below. A row whose energy is under `below` is
    flagged and carries |below| instead: finite and far above any real structure, so the row is read everywhere as
    a clash is (a reward at the clip, never a record, never admitted to a buffer). A non-finite energy is left as
    it is; the MLIP routes have their own handling of those.

    Why a screen and not trust in the function: an MLIP is fitted on sensible geometries and can return anything
    on a senseless one. The acridine MLE run's step-500 eval scored one draw of the untrained model at -1,327,550
    (the prior's best row is -45); the tracker kept it as the condition's best energy, and every gate measured from
    that record failed for the rest of the run and the run seeded from it."""
    flagged = mol_energy < below
    return torch.where(flagged, torch.full_like(mol_energy, abs(float(below))), mol_energy), flagged


def soften_high(energy, turnover_pot, coeff, clip: Optional[float] = None):
    # soften the repulsion
    softened_energy = energy.clone()
    high_bools = softened_energy > turnover_pot
    delta = softened_energy[high_bools] - turnover_pot
    softened_energy[high_bools] = turnover_pot + delta ** coeff
    if clip is not None:
        softened_energy = softened_energy.clip(max=clip)

    return softened_energy


#: The energies whose batch is only a CONTAINER: no cell is ever built, every
#: latent dim is a real coordinate of the field. Single source for is_crystal --
#: the instance attribute below and name-only callers (eval figure code) must
#: agree, or the toy gauge-fix bug (P1, 2026-08-24) comes back split-brained.
TOY_ENERGY_FUNCTIONS = ('latent_harmonic', 'latent_multiharmonic')
# energy_config.energy_reference: None, or 'seed_min' (each condition's lowest seed energy)
ENERGY_REFERENCE_MODES = (None, 'seed_min')
# how far a resumed run's freshly computed reference may sit from the checkpoint's, as the
# log Z shift it implies: max |change| / T, in nats. The recompute is not bit-reproducible
# (float32 sums, chunk sizes set by memory at init; 0.018 energy units = 0.003 nats at T 6.9
# measured on qm9c100k), so the bar sits above that and far below a tracker's own noise.
ENERGY_REFERENCE_RESUME_TOL_NATS = 0.05


def resolve_energy_reference(mode, resumed, compute_table, temperature: float):
    """The per-condition reference table to install, or None.

    mode: the live energy_config.energy_reference. resumed: the resumed checkpoint's
    stored {'mode', 'table'} on a FULL resume, None otherwise. compute_table: a thunk
    returning this run's freshly computed table (called only when mode is set).
    temperature: the run's configured temperature, which turns a change in the table
    into the shift of log Z it implies.

    A full resume must carry the same mode and the same table: the tracker's levels,
    the per-condition records and stored rewards are in the currency they were written
    in, so a mismatch raises rather than mixing two. The stored table is what gets
    installed, so a resumed run continues bit-for-bit."""
    if resumed is not None and resumed.get('mode') != mode:
        raise ValueError(
            f"energy_config.energy_reference is {mode!r} but the checkpoint being resumed trained "
            f"with {resumed.get('mode')!r}. Its tracker levels, per-condition energy records and "
            f"stored buffer rewards are in that currency. Resume with the checkpoint's setting, or "
            f"start fresh (load_weights_only: true).")
    if mode is None:
        return None
    table = torch.as_tensor(compute_table(), dtype=torch.float32).cpu()
    if resumed is None:
        return table
    stored = resumed.get('table')
    stored = None if stored is None else torch.as_tensor(stored, dtype=torch.float32).cpu()
    if stored is None or stored.shape != table.shape:
        raise ValueError("the resumed checkpoint's energy reference table is missing or sized for a "
                         "different condition library")
    drift = float((stored - table).abs().max())
    drift_nats = drift / float(temperature)
    if drift_nats > ENERGY_REFERENCE_RESUME_TOL_NATS:
        raise ValueError(
            f"the energy reference moved since the checkpoint (max |change| {drift:.4g} energy "
            f"units = {drift_nats:.3g} nats of log Z at T={float(temperature):g}, bar "
            f"{ENERGY_REFERENCE_RESUME_TOL_NATS} nats): the prior, the conditions files or the "
            f"energy function differ, and the checkpoint's Z levels are in the old reference. "
            f"Start fresh.")
    return stored


def is_crystal_energy(name: str) -> bool:
    """Mirrors MolecularCrystal.is_crystal for callers holding only the name."""
    return name not in TOY_ENERGY_FUNCTIONS


#: the per-space-group tables MXtalTools builds lazily on a crystal batch (231 rows each) and rebuilds where absent.
#: append_batch classifies a tensor by its length, so a table beside an operand of exactly 231 rows or atoms is joined
#: as per-row or per-atom data and the next join fails; batched_analyze_crystal_batch drops them from each chunk.
SG_LOOKUP_TABLES = ('asym_unit_lut', 'asym_unit_dict', 'sym_mult_lut', 'free_axis_lut')

#: a value of the per-call internal_oom_recovery: the chunked OOM-recovering pass, without the end-of-call allocator flush
OOM_RECOVERY_KEEP_CACHE = 'keep_cache'


def latent_rows_from_params(params, hand, sg: int, radius, generator=None):
    """The trainer latent of crystals given in any description: ([B, 12] float32 latents, [B] bool ok) of cell
    parameters ``params`` [B, 12] (MolCrystalData's layout) at handedness ``hand`` [B], space group ``sg``, molecule
    radii ``radius`` [B]. Each crystal is canonicalised onto the +1 sheet (crystal_fd ``canon.canonicalize``), one of
    its images inside the trainer's latent box is drawn uniformly (``domains.images(..., within='latent_v1_box')``; the
    owner rule of 2026-09-28: noise first, then the images), and its latent is taken unclipped
    (``charts.LatentV1Chart.latents``). ok is False for a row that does not canonicalise, has no image in the box, or
    whose latent lies outside the live clamp (``LatentV1Chart.clamp_bounds``, e.g. a cell outside the trainer's length
    box); such rows are zeros, never clipped. Z' = 1."""
    from mxtaltools.crystal_fd import canon, domains
    from mxtaltools.crystal_fd.charts import LatentV1Chart
    from mxtaltools.crystal_fd.description import CrystalDescription
    p = torch.as_tensor(params, dtype=torch.float64).reshape(-1, 12).cpu()
    B = p.shape[0]
    out = torch.zeros(B, 12, dtype=torch.float32)
    ok = torch.zeros(B, dtype=torch.bool)
    if B == 0:
        return out, ok
    desc = CrystalDescription.from_crystal_params(int(sg), p[:, :3], p[:, 3:6], p[:, 6:9], p[:, 9:12],
                                                  torch.as_tensor(hand, dtype=torch.float64).reshape(-1, 1).cpu())
    c = canon.canonicalize(desc, sheet=1)
    good = torch.tensor([st in ('canonical', 'special_metric') for st in c.names()], dtype=torch.bool)
    gi = torch.nonzero(good).flatten()
    if gi.numel() == 0:
        return out, ok
    imgs, src, _ = domains.images(c.desc[gi], group='gamma_plus', within='latent_v1_box')
    if src.numel() == 0:
        return out, ok
    # one image per crystal, uniformly: a random key per image, the smallest per source row wins
    key = torch.rand(src.numel(), generator=generator)
    order = torch.argsort(key)
    first = {}
    for j in order.tolist():
        first.setdefault(int(src[j]), j)
    rows_local = torch.tensor(sorted(first), dtype=torch.long)
    picks = torch.tensor([first[int(r)] for r in rows_local], dtype=torch.long)
    rad = torch.as_tensor(radius, dtype=torch.float64).reshape(-1).cpu()
    rows = gi[rows_local]
    chart = LatentV1Chart(int(sg), rad[rows] if rad.numel() > 1 else rad)
    lat = chart.latents(imgs[picks])
    lo, hi = chart.clamp_bounds()
    inside = ((lat >= lo - 1e-6) & (lat <= hi + 1e-6)).all(1) & torch.isfinite(lat).all(1)
    out[rows[inside]] = lat[inside].float()
    ok[rows[inside]] = True
    return out, ok

def merge_batches(batches):
    """One batch from a list, in order, by append_batch on adjacent pairs in a balanced tree: each row is copied about
    log2(len) times, where appending one at a time copies the growing batch once per part (quadratic in the parts).
    Consumes the list: each pair is released from it once joined."""
    while len(batches) > 1:
        joined = []
        for i in range(0, len(batches), 2):
            if i + 1 < len(batches):
                joined.append(batches[i].append_batch(batches[i + 1]))
                batches[i] = batches[i + 1] = None
            else:
                joined.append(batches[i])
                batches[i] = None
        batches[:] = joined
    return batches.pop()


class MolecularCrystal(BaseSet):
    def __init__(self, device,
                 energy_function: str,
                 max_temperature: float = 10,
                 min_temperature: float = 0.01,
                 density_coeff: float = 0,
                 density_reference_temperature: Optional[float] = None,
                 density_wall_start: Optional[float] = None,
                 temperature: float = 1.0,
                 temperature_conditioning: bool = False,
                 lj_coeff: float = 1.0,
                 sg_conditioning: bool = False,
                 zp_conditioning: bool = False,
                 vector_conditioning: bool = False,
                 vector_conditioning_dim: Optional[int] = None,
                 embedding_conditioning: bool = False,
                 embedding_conditioning_dim: Optional[int] = None,
                 space_groups: Optional[list] = [2],
                 bounding_coeff: float = 1.0,
                 reduction_coeff: float = 1.0,
                 max_z_prime: Optional[int] = None,  # defaults to max(z_primes); see below
                 z_primes: Tuple[int] = (1,),
                 mlip_path: Optional[str] = None,
                 reward_range: float = None,
                 physical_energy_clip: float = None,  # soft-clip (cutoff + log1p) the PHYSICAL leg's crystal energy above this ABSOLUTE value. Unlike reward_range it touches only the physical leg, so it is valid under lambda mixing (the flow leg is untouched)
                 lj_rescale: float = None,
                 pressure: float = 1,  # in atm
                 log_temperature_range: list = None,
                 analyze_kwargs: Optional[dict] = None,  # extra kwargs passed through to crystal_batch.analyze()
                 # MLIP execution knobs, uma route only. All three default to the
                 # behaviour every run has had; see init_uma_crystal_predictor and
                 # crystal_inference_settings for when each pays and what it costs.
                 mlip_compile: bool = False,
                 mlip_edge_chunk_size: Optional[int] = None,
                 mlip_activation_checkpointing: bool = True,
                 mlip_merge_mole: bool = False,  # uma only: merge UMA's mixture of experts once, on the first periodic crystal (MXtalTools init_uma_crystal_predictor(merge_mole=True)); a batch it does not route the same runs unmerged. False = unmerged
                 implausible_energy_below: Optional[float] = None,  # a physical energy under this (run energy units, negative) is replaced by its magnitude: see screen_implausible_energy. None = no screen
                 mlip_dispersion: Optional[dict] = None,  # mace only: D3 settings added to every MACE energy (MXtalTools load_mace_model(dispersion=...), torch-dftd), e.g. {'xc': 'pbe', 'damping': 'bj'} for MACE-CSP-25.2 (trained on PBE without dispersion). None = the model's energy alone
                 mlip_max_packing_coeff: Optional[float] = None,  # mace only: a cell denser than this is not handed to the MLIP and is scored as a clash: see analyze_density_guarded. None = every cell goes to the MLIP
                 mlip_min_contact: Optional[float] = None,  # mace/uma: a cell whose closest intermolecular atom pair is nearer than this (A) is not handed to the MLIP and is scored as a clash: see analyze_density_guarded. None = no contact screen
                 internal_oom_recovery: bool = True,  # if False, skip the adaptive sub-batching/OOM catch-and-shrink loop in batched_analyze_crystal_batch and analyze the whole batch in one call, letting any OOM propagate to the caller
                 host_gas_phase_reference: bool = True,  # uma/mace only: compute the isolated-molecule leg ONCE per molecule and carry it, instead of recomputing it every energy call. See attach_gas_phase_reference
                 prior_knn_path: Optional[str] = None,  # latent_knn only: reference draw written by build_prior_knn_reference.py
                 prior_knn_k: Optional[int] = None,  # overrides the k stored in the reference file; a smoothing knob on a fixed draw, so sweeping it needs no rebuild
                 prior_knn_min_radius: Optional[float] = None,  # floor on r_k, in latent units
                 prior_flow_path: Optional[str] = None,  # density proxy for the PRIOR POLICY, written by build_prior_flow.py
                 lambda_mix: float = 1.0,  # 1 = pure physical target; 0 = pure prior-flow target (the null test). Schedulable via balance.anneal_coeffs.
                 energy_reference: Optional[str] = None,  # 'seed_min': score the physical leg against each condition's lowest seed energy (set_energy_reference); None: no reference
                 crystal_coordinates: str = 'latent',  # 'latent': x is the trainer latent; 'fd': x is crystal_fd's fundamental-domain chart in [-1, 1]^d (energies/fd_coordinates.py), Z' = 1 only, its rows in the slots of energies/fd_coordinates.py::FDSlotLayout over space_groups
                 exp6_kwargs: Optional[dict] = None,  # exp6 route only: the 'exp6' compute's options without the exp6_ prefix (the crystal search's exp6_kwargs), e.g. {'params': <parameter set name or exp6_params/1 JSON path>, 'charges': 'mmff'}; absent keys take EXP6_KWARGS_DEFAULT. Not read on any other route
                 exp6_smiles: Optional[str] = None,  # exp6 route with RDKit charges (EXP6_SMILES_CHARGES) only, and required there: a table (read_smiles_table) of each molecule's SMILES by identifier, from which MXtalTools takes bond orders and formal charges (exp6_attach_smiles). Raises when set on any other route
                 ):

        super(MolecularCrystal, self).__init__()
        self.device = device
        # max_z_prime is the STATE-LAYOUT width (6 box params + 6 per z'), so it is not a
        # free knob -- it must cover the largest z' this problem can present. It used to
        # default to 1 while train.py's init_energy_function passed only `z_primes`, which
        # is inert at z'=1 (both are 1) and silently wrong above it: prod0810's two Z'=2
        # arms built a 12-dim energy while _build_gfn_config sized the policy from
        # max(z_primes)=2, and died at startup in GFN.get_periodic_dimensions. Derive it
        # from z_primes so the two can't drift again; an explicit value is still honoured
        # (a zp-conditioned run may want headroom) but may not be SMALLER than the z' it
        # will be asked to represent.
        derived_max_zp = max(int(zp) for zp in z_primes)
        if max_z_prime is None:
            max_z_prime = derived_max_zp
        elif max_z_prime < derived_max_zp:
            raise ValueError(f"max_z_prime={max_z_prime} cannot represent z_primes={list(z_primes)}; "
                             f"the state layout needs at least {derived_max_zp}")
        self.data_ndim = 6 + 6 * max_z_prime
        self.energy_function = energy_function
        self.SG_FEATURE_TENSOR = SG_FEATURE_TENSOR.clone()  # store space group information

        self.density_coeff = density_coeff
        if implausible_energy_below is not None and not float(implausible_energy_below) < 0:
            raise ValueError(f'energy_config.implausible_energy_below must be negative (an energy no real structure '
                             f'reaches), got {implausible_energy_below!r}')
        self.implausible_energy_below = (None if implausible_energy_below is None
                                         else float(implausible_energy_below))
        self.implausible_rows = 0          # rows the screen has replaced since the last drain_energy_timing
        if mlip_max_packing_coeff is not None:
            if energy_function not in ('mace', 'uma'):
                # uma since 2026-11-25: MXtalTools' own uma guard inflates a cell only above packing 2.0, and an early
                # policy's rollout at such a density asked 11 GB for one crystal (acridine, UMA-s 1.1)
                raise ValueError(f'energy_config.mlip_max_packing_coeff is for the MLIP routes (mace, uma), not '
                                 f'{energy_function!r}')
            if not float(mlip_max_packing_coeff) > 0:
                raise ValueError(f'energy_config.mlip_max_packing_coeff must be positive, got {mlip_max_packing_coeff!r}')
            if self.implausible_energy_below is None:
                raise ValueError('energy_config.mlip_max_packing_coeff scores a guarded cell as a clash, at the magnitude '
                                 'of energy_config.implausible_energy_below: set that too')
        self.mlip_max_packing_coeff = None if mlip_max_packing_coeff is None else float(mlip_max_packing_coeff)
        self.mlip_guarded_rows = 0         # cells the density guard kept from the MLIP since the last drain_energy_timing
        if mlip_min_contact is not None:
            if energy_function not in ('mace', 'uma'):
                raise ValueError(f'energy_config.mlip_min_contact is for the MLIP routes (mace, uma), not '
                                 f'{energy_function!r}')
            if not float(mlip_min_contact) > 0:
                raise ValueError(f'energy_config.mlip_min_contact must be positive, got {mlip_min_contact!r}')
            if self.implausible_energy_below is None:
                raise ValueError('energy_config.mlip_min_contact scores a screened cell as a clash, at the magnitude of '
                                 'energy_config.implausible_energy_below: set that too')
        self.mlip_min_contact = None if mlip_min_contact is None else float(mlip_min_contact)
        self.mlip_contact_rows = 0         # cells the contact screen kept from the MLIP since the last drain_energy_timing
        self.max_temperature = max_temperature
        self.min_temperature = min_temperature
        self.temperature_conditioning = temperature_conditioning
        self.lj_coeff = lj_coeff
        self.bounding_coeff = bounding_coeff
        self.reduction_coeff = reduction_coeff
        if crystal_coordinates not in CRYSTAL_COORDINATES:
            raise ValueError(f"crystal_coordinates must be one of {CRYSTAL_COORDINATES}, got {crystal_coordinates!r}")
        self.crystal_coordinates = crystal_coordinates
        self._fd_charts = {}  # (sg, radius) -> FDCoordinates, built on first use
        self.fd_layout = None
        if crystal_coordinates == 'fd':
            # the state is the slot layout of the run's space groups (energies/fd_coordinates.py::FDSlotLayout: one
            # group = its chart rows; several = each group's rows in its blocks' slots, pads at 0); Z' = 1
            if max(z_primes) != 1:
                raise NotImplementedError(f"crystal_coordinates 'fd' needs Z' = 1, got z_primes={list(z_primes)}")
            from energies.fd_coordinates import FDSlotLayout
            self.fd_layout = FDSlotLayout(space_groups, FD_LAYOUT_RADIUS)
            self.data_ndim = self.fd_layout.dim
        self.sg_conditioning = sg_conditioning
        self.space_groups = space_groups
        self.max_z_prime = max_z_prime
        self.z_primes = z_primes
        self.zp_conditioning = zp_conditioning
        self.vector_conditioning = vector_conditioning
        if self.vector_conditioning:
            assert vector_conditioning_dim is not None, \
                "vector_conditioning requires vector_conditioning_dim to be set (the dimensionality of the `c` " \
                "vectors carried by molecules_path/prior_path entries -- e.g. mxtaltools' cond_dim for " \
                "latent_multiharmonic, or data_ndim for latent_harmonic)"
        self.vector_conditioning_dim = vector_conditioning_dim
        # Pre-embedded molecule conditioning: each molecules_path/prior_path entry carries
        # an `embedding` baked by a FROZEN encoder (build_qm9_conditions.py), appended to
        # the condition tensor and read by the same scalarMLP conditioner vector_conditioning
        # uses (conditions_type stays 'vector'). Deliberately separate from
        # vector_conditioning: `c` is a TARGET parameter that also goes into analyze() as the
        # energy's condition, whereas an embedding is only ever an INPUT to the policy -- the
        # energy of a crystal does not depend on how the molecule was encoded. Also distinct
        # from molecule_conditioning, which runs a GNN over the graph inside the training
        # loop; here the encoder ran once, offline, so there is no per-step cost and no
        # gradient into it.
        self.embedding_conditioning = embedding_conditioning
        if self.embedding_conditioning:
            assert embedding_conditioning_dim is not None, \
                "embedding_conditioning requires embedding_conditioning_dim (the FLATTENED " \
                "width of the `embedding` on molecules_path/prior_path entries -- 3 * the " \
                "encoder bottleneck, e.g. 192 for Mo3ENet's 64)"
        self.embedding_conditioning_dim = embedding_conditioning_dim
        self.reward_range = reward_range
        self.lj_rescale = lj_rescale
        self.pressure = pressure
        self.log_temperature_range = log_temperature_range
        # temperature_conditioning: the temperature a condition draw takes when none is passed; None = a log-uniform draw
        # over log_temperature_range (log10 of kT). Set by the trainer (train.py), not the config
        self.untagged_temperature = None
        # the temperature T_ref at which the density wall costs density_coeff * density_energy; at any other T it costs
        # that x T / T_ref, so its share of log R, -density_coeff * density_energy / T_ref, is the same at every T.
        # cfg:energy_config.density_reference_temperature; when that is None the trainer sets it to the run's
        # temperature on the store route with a stage that sets `temperatures` (train.py), and otherwise it stays None:
        # the untempered wall, density_coeff * density_energy at every T
        if density_reference_temperature is not None and not (
                isinstance(density_reference_temperature, (int, float))
                and not isinstance(density_reference_temperature, bool)
                and np.isfinite(density_reference_temperature) and density_reference_temperature > 0):
            raise ValueError(f'energy_config.density_reference_temperature must be a positive kT (kJ/mol) or null, '
                             f'got {density_reference_temperature!r}')
        self.density_reference_temperature = (None if density_reference_temperature is None
                                              else float(density_reference_temperature))
        # packing coefficient below which the density wall acts; None = PACKING_COEFF_WINDOW's lower end
        if density_wall_start is not None and not (
                isinstance(density_wall_start, (int, float)) and not isinstance(density_wall_start, bool)
                and 0 < density_wall_start < PACKING_COEFF_WINDOW[1]):
            raise ValueError(f'energy_config.density_wall_start must be a packing coefficient in '
                             f'(0, {PACKING_COEFF_WINDOW[1]}) or null, got {density_wall_start!r}')
        self.density_wall_start = None if density_wall_start is None else float(density_wall_start)
        self.internal_oom_recovery = internal_oom_recovery
        self.analyze_kwargs = effective_analyze_kwargs(energy_function, analyze_kwargs)   # yaml nests dicts as Namespaces
        # the exp6 route: the typed exp-6 field's options reach analyze as its exp6_* keywords, and so every identity
        # that reads self.analyze_kwargs (noised_prior.identity). One home for them: analyze_kwargs may not carry any
        self.exp6_kwargs = None
        if self.energy_function == 'exp6':
            stray = sorted(k for k in self.analyze_kwargs if k.startswith('exp6_'))
            if stray:
                raise ValueError(f'energy_config.analyze_kwargs carries {stray}: set the exp6 options in '
                                 f'energy_config.exp6_kwargs (without the exp6_ prefix)')
            if abs(float(lj_coeff) - 1.0) > 1e-9:   # read inside compute_eLJ_energy only: inert here
                raise ValueError(f'energy_config.lj_coeff {lj_coeff!r} on the exp6 route, which is in kJ/mol per '
                                 f'molecule with no correction factor: set it to 1.0')
            if exp6_envelope_declared(exp6_kwargs) is None:
                print('WARNING exp6 SHARP CUTOFF: energy_config.exp6_kwargs.envelope is null, so the exp-6 pair '
                      'energies end sharply at the cutoff (energy steps at every pair crossing; gradients omit them). '
                      'Sharp is by design only (owner 2026-12-14): the switch is on otherwise', flush=True)
            self.exp6_kwargs = exp6_settings(exp6_kwargs)
            from mxtaltools.analysis.exp6_ff import parameter_set
            parameter_set(self.exp6_kwargs['params'])   # an unknown name or unreadable file raises here, not mid-run
            self.analyze_kwargs.update({f'exp6_{k}': v for k, v in self.exp6_kwargs.items()})
            print(f'exp6 energy: {self.exp6_kwargs}')
        # RDKit charges on the exp6 route take bond orders and formal charges from each molecule's SMILES: MXtalTools
        # perceives them from the geometry when a crystal carries none, which raises on some molecules and moves the
        # charges of others (an azide by 1.06 e, its crystal by up to 28 kJ/mol), and the fitted parameter sets were
        # fitted with SMILES charges. identifier -> SMILES, and the identifiers whose charges computed (check_exp6_smiles)
        self.exp6_smiles = None
        self._exp6_checked = set()
        self._exp6_smiles_of_mol_id = None   # mol_id -> SMILES, installed by set_exp6_registry
        if self.exp6_kwargs is not None and self.exp6_kwargs['charges'] in EXP6_SMILES_CHARGES:
            if exp6_smiles is None:
                raise ValueError(f"energy_config.exp6_smiles is null, but the exp6 route's "
                                 f"{self.exp6_kwargs['charges']!r} charges need each molecule's SMILES: name a "
                                 f"tab-separated table with columns key (the condition identifier) and smiles")
            self.exp6_smiles = read_smiles_table(exp6_smiles)
            print(f'exp6 charges: bond orders from the SMILES of {exp6_smiles} ({len(self.exp6_smiles)} molecules)')
        elif exp6_smiles is not None:
            raise ValueError(f'energy_config.exp6_smiles is read on the exp6 route with charges in '
                             f'{EXP6_SMILES_CHARGES} only, not {self.energy_function!r}'
                             + (f" with charges {self.exp6_kwargs['charges']!r}" if self.exp6_kwargs else ''))
        self.host_gas_phase_reference = bool(host_gas_phase_reference)
        # mol_id -> isolated-molecule MLIP energy, filled lazily on first sight of
        # each molecule. Deliberately NOT checkpointed: it is a pure function of the
        # molecule set and the MLIP weights, so a resume refills it in one call
        # rather than risking a stale value riding across a model or dataset change.
        self._gas_pot_cache = {}
        if self.energy_function == 'uma':
            self.mlip_path = mlip_path
            self.predictor = init_uma_crystal_predictor(
                mlip_path, device=self.device,
                compile=bool(mlip_compile),
                edge_chunk_size=(int(mlip_edge_chunk_size)
                                 if mlip_edge_chunk_size else None),
                activation_checkpointing=bool(mlip_activation_checkpointing),
                merge_mole=bool(mlip_merge_mole))
            if mlip_merge_mole:
                print('MLIP execution: UMA mixture of experts merged on the first periodic crystal scored; a batch it '
                      'does not route the same (MXtalTools uma_utils.merged_routes) runs on an unmerged copy')
            if mlip_compile or not mlip_activation_checkpointing or mlip_edge_chunk_size:
                # say it once, loudly: all three change how the MLIP executes and two
                # of them can fail QUIETLY (a compile that recompiles past dynamo's
                # cache limit falls back to eager; a chunk size under the batch's edge
                # count does the same). Read energy/uma_edges_max against the chunk.
                print(f"MLIP execution: compile={bool(mlip_compile)} "
                      f"edge_chunk_size={mlip_edge_chunk_size} "
                      f"activation_checkpointing={bool(mlip_activation_checkpointing)} "
                      f"-- non-default; check energy/ms_per_sample and "
                      f"energy/uma_edges_max before believing a null result")
        elif self.energy_function == 'mace':
            self.mlip_path = mlip_path
            self.mlip_dispersion = mlip_dispersion_settings(mlip_dispersion)
            self.predictor = load_mace_model(self.mlip_path, self.device, torch.float32,
                                             dispersion=self.mlip_dispersion)
        else:
            self.predictor = None
        if mlip_merge_mole and self.energy_function != 'uma':
            raise ValueError(f'energy_config.mlip_merge_mole is read by the uma route only, not '
                             f'{self.energy_function!r}')
        if mlip_dispersion is not None and self.energy_function != 'mace':
            raise ValueError(f'energy_config.mlip_dispersion is read by the mace route only, not '
                             f'{self.energy_function!r}')

        self.temperature = temperature  # for static temperature work
        self.energy_clip = None
        self.reward_clip = None
        self.physical_energy_clip = None if physical_energy_clip is None else float(physical_energy_clip)

        # TWO independent facts, previously conflated into one:
        #
        #   is_crystal     -- the state IS a crystal parameterization, so the crystal
        #                     latent layout applies: periodic angle dims, the jacobian
        #                     correction, and (D33) dead-row resolution.
        #   latent_energy  -- the reward is a cheap analytic function OF THE LATENT, so
        #                     there is no packing coefficient, no pressure term and no
        #                     physical mol_energy to read.
        #
        # `latent_gaussian` is the combination that did not previously exist: a real
        # crystal parameterization scored by an analytic gaussian. That is what lets a
        # toy measure the dead-row machinery against a CLOSED-FORM log Z, which no
        # physical energy can provide. latent_harmonic/latent_multiharmonic keep
        # is_crystal False exactly as before, so every existing toy config is untouched.
        #
        # `latent_knn` joins latent_gaussian on the is_crystal / latent_energy diagonal
        # for the same reason: it is a density fitted to the prior's own draws IN the
        # gauge-fixed latent space, so there is no measure to correct and no physical
        # term to read. Fitting in latent space is not incidental -- the prior's samples
        # already carry the jacobian of whatever physical target trained them, so
        # re-applying it here would score the prior against a distribution the prior
        # was never at, and the lambda=0 null test would fail for a reason having
        # nothing to do with the sampler.
        self.latent_energy = self.energy_function in ['latent_harmonic',
                                                      'latent_multiharmonic',
                                                      'latent_gaussian',
                                                      'latent_knn']
        self.is_crystal = is_crystal_energy(self.energy_function)  # not a toy model

        # PER-CONDITION ENERGY REFERENCE (energy_config.energy_reference). Under 'seed_min'
        # the physical leg is scored against a constant per condition, E_ref(c), installed
        # by the trainer once the identifier registry exists (set_energy_reference). A
        # constant per condition leaves every condition's target distribution at T
        # unchanged; only that condition's log Z moves. Until the table is installed,
        # scoring RAISES except inside allow_unreferenced() -- a reward computed without
        # the reference would be in another currency from the one the run trains in.
        if energy_reference not in ENERGY_REFERENCE_MODES:
            raise ValueError(f"energy_config.energy_reference must be one of "
                             f"{ENERGY_REFERENCE_MODES}, got {energy_reference!r}")
        if energy_reference is not None and not (self.is_crystal and not self.latent_energy):
            raise ValueError(f"energy_config.energy_reference {energy_reference!r} needs a physical "
                             f"crystal energy; energy_function is {self.energy_function!r}")
        if energy_reference is not None and temperature_conditioning:
            raise ValueError("energy_config.energy_reference is refused with temperature_conditioning: "
                             "the trainer undoes E_ref/T at the absolute admission floors, which "
                             "assumes the run's single temperature")
        self.energy_reference_mode = energy_reference
        self.energy_reference = None  # [condition_library_size] float32, raw energy units
        self._unreferenced_scoring_ok = False

        # LAMBDA MIX. The target is a geometric path between the prior's own
        # implied density and the physical energy:
        #     p_lambda  ~  q_flow^(1-lambda) * exp(-lambda * E_phys / T)
        # At lambda=0 the fixed point is EXACTLY the fitted prior density, which
        # is what makes a null test interpretable: the policy should converge to
        # the flow and stop. Reaching that endpoint exactly requires the jacobian
        # and the reduction penalty to scale with lambda too -- both belong to the
        # physical target, and either one left on would contaminate the lambda=0
        # fixed point with a term the flow never modelled.
        self.prior_flow = None
        self.lambda_mix = float(lambda_mix)
        # the per-call leg capture used by capture_reward_legs (None = not capturing)
        self._reward_leg_capture = None
        self._mol_energy_capture = None
        if prior_flow_path is not None:
            self.prior_flow = PriorFlow.load(prior_flow_path, device=self.device)
            if len(self.prior_flow.wrap_mask) != self.data_ndim:
                raise ValueError(
                    f"prior_flow is {len(self.prior_flow.wrap_mask)}-dimensional but this "
                    f"problem's state is {self.data_ndim}-dimensional")
            print(f'prior_flow: {self.prior_flow.describe()}  lambda_mix={self.lambda_mix}')
        elif abs(self.lambda_mix - 1.0) > 1e-9:
            raise ValueError(
                f"lambda_mix={self.lambda_mix} but no energy_config.prior_flow_path was "
                f"given. Without a prior density there is nothing to mix toward, so the "
                f"setting would be silently inert -- exactly the failure this check exists "
                f"to prevent. Supply a flow, or leave lambda_mix at 1.0.")

        self.prior_knn = None
        if self.energy_function == 'latent_knn':
            if prior_knn_path is None:
                raise ValueError(
                    "energy_function 'latent_knn' requires energy_config.prior_knn_path -- "
                    "the frozen prior draw it scores against. Without one there is no "
                    "density and the term would have to invent a default, which is exactly "
                    "the silent no-op this energy exists to rule out.")
            self.prior_knn = PriorKNN.load(prior_knn_path,
                                           device=self.device,
                                           k=prior_knn_k,
                                           min_radius=prior_knn_min_radius)
            if self.prior_knn.data_ndim != self.data_ndim:
                raise ValueError(
                    f"prior_knn reference is {self.prior_knn.data_ndim}-dimensional but this "
                    f"problem's state is {self.data_ndim}-dimensional (max_z_prime="
                    f"{self.max_z_prime}); the reference was built for a different layout")
            print(f'prior_knn: {self.prior_knn.describe()}')

        self.batch = collate_data_list([MolCrystalData(max_z_prime=max_z_prime)], max_z_prime=max_z_prime)

        self.sg_cache = {}
        for sg in range(1, 230):
            self.sg_cache[sg] = np.stack(SYM_OPS[int(sg)])

        self.computes = ['reduction_en']
        # latent_knn is scored from the latent vector directly, so unlike every other
        # energy here there is no same-named crystal_batch attribute for analyze() to
        # produce -- asking for one raises inside mxtaltools.
        if self.energy_function != 'latent_knn':
            self.computes.append(self.energy_function)
        self.computes_require_cluster = any(COMPUTES_REQUIRE_CLUSTER.get(k, False) for k in self.computes)

        self._init_condition_library()

    def _init_condition_library(self):
        """
        Lookup tables for the per-sample, immutable `condition_id` computed
        in condition_samples(): a mixed-radix combination of molecule index
        (mol_id -- a dense registry built from crystal_batch.identifier,
        spanning both mol_dataset and prior_dataset, in train.py's
        init_identifiers()) and dense-local SG/Z' index. condition_id keys
        ConditionLogZTracker only -- it never touches the (potentially
        large) condition vector itself, so its cost doesn't depend on
        conditions_dim.

        n_molecules defaults to 1 here (library sized as if there's a single
        molecule) and is corrected via set_n_molecules() once the identifier
        registry is built in train.py -- MolecularCrystal is constructed
        before that, so it can't know the true count upfront.
        """
        self.n_sg = len(self.space_groups)
        self.n_zp = len(self.z_primes)
        self.n_molecules = 1

        max_sg = max(self.space_groups)
        sg_lookup = torch.full((max_sg + 1,), -1, dtype=torch.long)
        sg_lookup[torch.tensor(self.space_groups, dtype=torch.long)] = torch.arange(self.n_sg)
        self.sg_to_local = sg_lookup

        max_zp = max(self.z_primes)
        zp_lookup = torch.full((max_zp + 1,), -1, dtype=torch.long)
        zp_lookup[torch.tensor(self.z_primes, dtype=torch.long)] = torch.arange(self.n_zp)
        self.zp_to_local = zp_lookup

        # upfront library size for ConditionLogZTracker preallocation
        self.condition_library_size = self.n_molecules * self.n_sg * self.n_zp

    def set_n_molecules(self, n_molecules: int):
        """
        Called once from train.py's init_identifiers(), after the
        identifier -> mol_id registry (spanning mol_dataset and
        prior_dataset) is built, to correct condition_id's library sizing.
        """
        self.n_molecules = n_molecules
        self.condition_library_size = self.n_molecules * self.n_sg * self.n_zp

    def condition_ids_of(self, crystal_batch) -> torch.Tensor:
        """Each row's condition_id, as condition_samples() builds it: the batch's own
        `condition_id` when it carries one, else mol_id x local space group x local Z'.
        Raises on a batch with neither, or with a space group / Z' outside this run's
        condition library."""
        cid = getattr(crystal_batch, 'condition_id', None)
        if cid is not None:
            return torch.as_tensor(cid).long().flatten()
        mol_id = getattr(crystal_batch, 'mol_id', None)
        if mol_id is None:
            raise ValueError("energy_reference: a scored batch carries neither condition_id nor "
                             "mol_id, so its rows cannot be matched to a per-condition reference")
        mol_id = torch.as_tensor(mol_id).long().flatten()
        sg = torch.as_tensor(crystal_batch.sg_ind).long().flatten().to(mol_id.device)
        zp = torch.as_tensor(crystal_batch.z_prime).long().flatten().to(mol_id.device)
        sg_lut = self.sg_to_local.to(mol_id.device)
        zp_lut = self.zp_to_local.to(mol_id.device)
        if int(sg.max()) >= len(sg_lut) or int(zp.max()) >= len(zp_lut):
            raise ValueError("energy_reference: a scored row's space group or Z' is outside this "
                             "run's condition library")
        sg_local, zp_local = sg_lut[sg], zp_lut[zp]
        if bool((sg_local < 0).any()) or bool((zp_local < 0).any()):
            raise ValueError("energy_reference: a scored row's space group or Z' is outside this "
                             "run's condition library")
        return mol_id * (self.n_sg * self.n_zp) + sg_local * self.n_zp + zp_local

    def seed_energy_from(self, ens_dict) -> torch.Tensor:
        """The energy an energy reference is built from, per row of a generator_energy
        ens_dict: mol_energy + density_coeff * density_energy + pressure_energy -- the
        crystal energy WITHOUT the Jacobian change of measure, the reduction and bounding
        penalties, or any clip. It does not depend on temperature."""
        return (ens_dict['mol_energy'] + self.density_coeff * ens_dict['density_energy']
                + ens_dict['pressure_energy'])

    def set_energy_reference(self, table):
        """Install E_ref per condition_id ([condition_library_size], raw energy units).
        Every entry must be finite: a condition without a reference cannot be scored."""
        if self.energy_reference_mode is None:
            raise ValueError("set_energy_reference on a run with energy_config.energy_reference: null")
        table = torch.as_tensor(table, dtype=torch.float32).flatten().cpu()
        if table.numel() != self.condition_library_size:
            raise ValueError(f"energy reference has {table.numel()} entries, the condition library "
                             f"{self.condition_library_size}")
        if not bool(torch.isfinite(table).all()):
            raise ValueError(f"energy reference: {int((~torch.isfinite(table)).sum())} conditions "
                             f"have no finite reference")
        self.energy_reference = table

    def _exp6_parts(self, smiles: str, z_prime: int):
        """A crystal's per-molecule SMILES: `smiles` split on '|' when it names z_prime molecules, else z_prime copies
        of it (one molecule, Z' units). Raises on any other count: MXtalTools would perceive that crystal's charges
        from the geometry (exp6_ff.batch_charges)."""
        parts = smiles.split('|')
        if len(parts) == z_prime:
            return parts
        if len(parts) == 1:
            return parts * z_prime
        raise ValueError(f"exp6: SMILES {smiles!r} names {len(parts)} molecules, the crystal Z' {z_prime}")

    def check_exp6_smiles(self, batches):
        """Compute the RDKit charges (exp6_ff.rdkit_charges, the run's charge model) of every molecule of one row per
        identifier not yet checked, over `batches` (crystal batches carrying `identifier`, z, pos and their unit map),
        with that identifier's SMILES from energy_config.exp6_smiles. Raises ValueError listing every identifier with
        no SMILES in the table, or whose SMILES does not match its geometry's bond graph or gives no charges (MMFF94
        parameters missing, charges not summing to the net charge). A no-op off the SMILES route. The charges are
        cached by MXtalTools by (model, SMILES, atoms, bond graph), so the scoring calls that follow reuse them."""
        if getattr(self, 'exp6_smiles', None) is None:
            return
        from mxtaltools.analysis.exp6_ff import aunit_molecule_index, rdkit_charges
        model = self.exp6_kwargs['charges']
        failures, n_checked = {}, 0
        for batch in batches:
            ids = _identifiers(batch) if batch is not None else None
            if not ids:
                continue
            first = {}
            for row, ident in enumerate(ids):
                if ident not in self._exp6_checked and ident not in failures and ident not in first:
                    first[ident] = row
            if not first:
                continue
            for ident in [i for i in first if i not in self.exp6_smiles]:
                failures[ident] = 'no SMILES in the table'
                del first[ident]
            if not first:
                continue
            sub = batch.subsample_new_batch(torch.tensor(list(first.values()), dtype=torch.long))
            mol = aunit_molecule_index(sub).cpu()
            bounds = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(torch.bincount(mol), 0)]).tolist()
            z, pos = sub.z.cpu(), sub.pos.detach().cpu()
            zp = sub.z_prime.reshape(-1).long().tolist()
            starts = np.concatenate([[0], np.cumsum(zp)]).tolist()   # each row's first unit
            if starts[-1] != len(bounds) - 1:
                raise RuntimeError(f"check_exp6_smiles: {len(bounds) - 1} molecules in {len(zp)} rows of Z' {zp[:5]}...")
            for g, ident in enumerate(first):
                try:
                    for k, s in enumerate(self._exp6_parts(self.exp6_smiles[ident], zp[g])):
                        a, b = bounds[starts[g] + k], bounds[starts[g] + k + 1]
                        rdkit_charges(z[a:b], pos[a:b], model, smiles=s)
                    self._exp6_checked.add(ident)
                    n_checked += 1
                except Exception as e:   # every molecule is tried, and every failure listed below
                    failures[ident] = f'{self.exp6_smiles[ident]!r}: {e}'
        if failures:
            shown = sorted(failures.items())[:50]
            raise ValueError(
                f"exp6 route: {len(failures)} condition molecule(s) have no usable SMILES for their "
                f"{model!r} charges, and the exp6 route does not fall back to charges perceived from the geometry. "
                f"Remove them from the run's condition files or fix their entries in energy_config.exp6_smiles:\n"
                + '\n'.join(f'  {k}: {v}' for k, v in shown)
                + (f'\n  ... and {len(failures) - len(shown)} more' if len(failures) > len(shown) else ''))
        if n_checked:
            print(f'exp6 charges: SMILES charges computed for {n_checked} molecule(s) '
                  f'({len(self._exp6_checked)} checked in all)', flush=True)

    def set_exp6_registry(self, identifier_registry: dict):
        """Install mol_id -> SMILES from train.py's identifier -> mol_id registry, so a row carrying only mol_id (a
        buffer or store row) is scored with its molecule's SMILES. Raises unless check_exp6_smiles has passed every
        identifier of the registry. A no-op off the SMILES route."""
        if getattr(self, 'exp6_smiles', None) is None:
            return
        unchecked = sorted(set(identifier_registry) - self._exp6_checked)
        if unchecked:
            raise ValueError(f'exp6 route: {len(unchecked)} registered molecule(s) were never checked for SMILES '
                             f'charges (check_exp6_smiles), e.g. {unchecked[:5]}')
        table = [None] * (max(identifier_registry.values(), default=-1) + 1)
        for ident, mol_id in identifier_registry.items():
            table[int(mol_id)] = self.exp6_smiles[ident]
        self._exp6_smiles_of_mol_id = table

    def exp6_row_smiles(self, crystal_batch) -> list:
        """Each row's SMILES as exp6_ff.batch_charges reads them (one per molecule, joined by '|' when Z' > 1): by
        mol_id once set_exp6_registry has run and the batch carries one, else by identifier. Raises on a row whose
        molecule has no SMILES, or a batch carrying neither key."""
        n = crystal_batch.num_graphs
        mol_id = getattr(crystal_batch, 'mol_id', None)
        if mol_id is not None and self._exp6_smiles_of_mol_id is not None:
            table = self._exp6_smiles_of_mol_id
            keys = torch.as_tensor(mol_id).reshape(-1).tolist()
            smiles = [table[k] if 0 <= k < len(table) else None for k in keys]
        else:
            keys = _identifiers(crystal_batch)
            if keys is None or len(keys) != n:
                raise ValueError('exp6 route: a scored batch carries no mol_id the SMILES registry covers and no '
                                 'identifier per row, so its molecules\' SMILES cannot be found')
            smiles = [self.exp6_smiles.get(k) for k in keys]
        missing = sorted({str(k) for k, s in zip(keys, smiles) if s is None})
        if missing:
            raise ValueError(f'exp6 route: no SMILES for molecule(s) {missing[:10]} of a scored batch')
        zp = crystal_batch.z_prime.reshape(-1).long().tolist()
        return ['|'.join(self._exp6_parts(s, z)) for s, z in zip(smiles, zp)]

    def energy_reference_for(self, condition_id) -> torch.Tensor:
        """E_ref per row, on condition_id's device."""
        ids = torch.as_tensor(condition_id).long().flatten()
        return self.energy_reference.to(ids.device)[ids]

    def energy_reference_state(self) -> dict:
        """What a checkpoint stores: the mode and the installed table (or None)."""
        return {'mode': self.energy_reference_mode,
                'table': None if self.energy_reference is None else self.energy_reference.clone()}

    def unreferenced_log_r(self, log_r, condition_id):
        """log R with the reference undone, for the trainer's ABSOLUTE reward floors, so
        each floor admits exactly what it did without it. Referenced log R is
        -(E - E_ref)/T = log R_raw + E_ref/T, so this subtracts E_ref(c)/T. Identity
        when no reference is installed; T is the run's single temperature."""
        if self.energy_reference is None:
            return log_r
        if condition_id is None:
            raise ValueError("an absolute reward floor under energy_config.energy_reference needs "
                             "each row's condition_id to undo the reference")
        ref = self.energy_reference_for(condition_id).to(device=log_r.device, dtype=log_r.dtype)
        return log_r - ref.reshape(log_r.shape) / float(self.temperature)

    @contextlib.contextmanager
    def allow_unreferenced(self):
        """Scoring before the reference exists -- the trainer's init pass over the seeds,
        whose results build the table -- without the not-installed refusal."""
        prev = self._unreferenced_scoring_ok
        self._unreferenced_scoring_ok = True
        try:
            yield
        finally:
            self._unreferenced_scoring_ok = prev

    def set_reward_clip(self, dataset_rewards):
        """
        We want to restrain the range of allowable rewards, by log-clipping the log reward below a certain threshold.
        NOTE this would have to be re-done dynamically if the conditioning evolves
        :param dataset_rewards:
        :return:
        """
        max_reward = max(dataset_rewards)
        reward_range = self.reward_range
        min_allowed_reward = max_reward - reward_range
        self.energy_clip = float(
            - min_allowed_reward * self.temperature)  # convert the minimum allowed reward to a clip on the energy
        self.reward_clip = min_allowed_reward

    def fd_coordinates_for(self, sg: int, radius: float):
        """The FDCoordinates of space group ``sg`` at molecule radius ``radius`` (cached per pair)."""
        from energies.fd_coordinates import FDCoordinates
        key = (int(sg), round(float(radius), 6))
        if key not in self._fd_charts:
            self._fd_charts[key] = FDCoordinates(key[0], key[1])
        return self._fd_charts[key]

    def fd_coordinates_rows(self, sg: int, radius):
        """The FDCoordinates of space group ``sg`` for rows at molecule radii ``radius`` ([B], each rounded to 6
        decimals as fd_coordinates_for keys them): the scalar, cached chart when every row shares one radius, else
        one chart with a length box per row."""
        r = torch.round(torch.as_tensor(radius, dtype=torch.float64).reshape(-1) * 1e6) / 1e6
        if bool((r == r[0]).all()):
            return self.fd_coordinates_for(sg, float(r[0]))
        from energies.fd_coordinates import FDCoordinates
        return FDCoordinates(int(sg), r)

    def fd_rows_to_params(self, x, crystal_batch):
        """crystal_coordinates 'fd': ([B, 12] cell parameters, [B] handedness, [B] log reference density on s) of
        rows x [B, d] in [-1, 1], each through the chart of its own (space group, molecule radius); differentiable
        in x. x is in the slots of fd_layout (energies/fd_coordinates.py::FDSlotLayout). Raises for Z' > 1, a row of
        another width, or a row whose pad slots (the slots its space group leaves empty) are not 0."""
        if self.max_z_prime != 1:
            raise NotImplementedError("crystal_coordinates 'fd' is Z' = 1 only")
        sg = crystal_batch.sg_ind.reshape(-1).cpu()
        radius = crystal_batch.radius.reshape(-1).detach().cpu().double()
        params = x.new_zeros(x.shape[0], 12)
        hand = x.new_ones(x.shape[0])
        log_ref = x.new_zeros(x.shape[0])
        for g in sorted(set(sg.tolist())):
            # one chart for the space group's rows, each at its own molecule radius (bit-identical to a chart per
            # radius; a batch of many molecules is one call, not one per molecule)
            rows_cpu = torch.nonzero(sg == g).flatten()
            fc = self.fd_coordinates_rows(int(g), radius[rows_cpu])
            rows = rows_cpu.to(x.device)
            xs = x[rows]
            if xs.shape[1] != self.fd_layout.dim:
                raise ValueError(f'sg {g}: FD rows are {self.fd_layout.dim} slots wide, got {xs.shape[1]}')
            pads = ~self.fd_layout.live_mask(torch.full((1,), int(g)))[0].to(x.device)
            if bool(pads.any()) and bool((xs[:, pads] != 0).any()):
                raise ValueError(f'sg {g}: FD rows carry nonzero values in the pad slots '
                                 f'{torch.nonzero(pads).flatten().tolist()} its chart leaves empty (the policy must '
                                 f'pin them at 0: FDSlotLayout.live_mask)')
            # into the open box, as latent_to_cell_params clamps the latent: a policy whose rows are not bounded
            # (the conditional flow) draws past the faces, and a chart face is a degenerate crystal (log reference -inf)
            s = self.fd_layout.unpack(int(g), xs)
            p, h, lr = fc.to_params(s.double().cpu().clamp(-1 + FD_OPEN_EPS, 1 - FD_OPEN_EPS))
            params = params.index_copy(0, rows, p.to(x))
            hand = hand.index_copy(0, rows, h.to(x))
            log_ref = log_ref.index_copy(0, rows, lr.to(x))
        return params, hand, log_ref

    def fd_rows_of(self, batch) -> torch.Tensor:
        """crystal_coordinates 'fd': [B, data_ndim] float32 chart rows s of a stored crystal batch (its cell
        parameters and handedness; any description of each crystal), each through the chart of its own (space group,
        molecule radius). Raises ValueError, with the statuses, if a row has no s (it does not canonicalise, or its
        canonical cell is outside the length box): filter such rows out of the file first."""
        params = batch.full_cell_parameters().detach().cpu()
        hand = batch.aunit_handedness.reshape(-1).detach().cpu()
        sg = batch.sg_ind.reshape(-1).cpu()
        radius = batch.radius.reshape(-1).detach().cpu().double()
        out = torch.zeros(len(sg), self.data_ndim, dtype=torch.float32)
        self.fd_layout.group_index(sg)   # raises on a row of a group outside the run's layout
        for g in sorted(set(sg.tolist())):
            rows = torch.nonzero(sg == g).flatten()
            fc = self.fd_coordinates_rows(int(g), radius[rows])
            r = fc.from_params(params[rows], hand[rows])
            if not bool(r.ok.all()):
                from collections import Counter
                bad = Counter(st for st, ok in zip(r.status, r.ok.tolist()) if not ok)
                raise ValueError(f'sg {g}: {int((~r.ok).sum())} of {len(rows)} stored rows have no FD chart '
                                 f'point ({dict(bad)})')
            out[rows] = self.fd_layout.pack(int(g), r.s.float())
        return out

    def instantiate_crystals(self, x, mol_batch):
        if self.computes_require_cluster:
            crystal_batch = self.init_blank_crystal_batch(mol_batch)
        else:
            crystal_batch = mol_batch.clone()
        if self.crystal_coordinates == 'fd':  # canonical crystals by construction: no clamp, no crystal-system step
            if 'fd_state' in crystal_batch.keys():   # a stored row's cached chart row (train.py) belongs to that row
                delattr(crystal_batch, 'fd_state')
            params, hand, log_ref = self.fd_rows_to_params(x, crystal_batch)
            crystal_batch.set_cell_parameters(params)
            # an MLIP route clones mol_batch (no blank crystal batch), and a molecule batch may hold no handedness:
            # then the slot is made as init_blank_crystal_batch makes it, [B, max_z_prime]
            old = getattr(crystal_batch, 'aunit_handedness', None)
            shape = old.shape if old is not None else (crystal_batch.num_graphs, self.max_z_prime)
            crystal_batch.aunit_handedness = hand.reshape(shape).to(old.dtype if old is not None else torch.float32)
            crystal_batch.fd_log_reference = log_ref
            # the chart row this crystal was built from (as clamped by fd_rows_to_params), so a stored draw is never
            # canonicalised again (train.py _batch_latents reads it)
            crystal_batch.add_graph_attr(x.detach().float().clamp(-1 + FD_OPEN_EPS, 1 - FD_OPEN_EPS), 'fd_state')
            return crystal_batch
        crystal_batch.latent_to_cell_params(x)
        if self.max_z_prime > 1:
            # Aunit labelling is a gauge: relabelling the z' units describes the same
            # crystal, and the reward is invariant to it (measured on real Z'=2 acridine:
            # median |d elj| 0.003 on a -1200 scale). Pin the gauge here anyway so the
            # physics, and every crystal that leaves this function for a buffer, is
            # ordering-independent by construction rather than only to within numerics.
            # The Z'>1 ordering penalty is unaffected -- it reads the raw latents.
            crystal_batch.canonicalize_zp_aunits()
        return crystal_batch

    def drain_energy_timing(self) -> dict:
        """BaseSet's counters, plus the MLIP call's INTERNAL split for whichever of
        the mace/uma routes this run is on.

        The split is what decides whether vectorising the AtomicData builder is worth
        doing: `energy/{mace,uma}_host_frac` is the share a vectorised builder could
        address, and one minus it is the Amdahl ceiling. Measured on the machine that
        actually runs the job -- the same question could not be answered locally,
        where MACE inference takes the box down (2026-08-14, twice).

        BOTH ROUTES ARE DRAINED UNCONDITIONALLY, and that is safe rather than sloppy:
        each drain returns {} when its own route logged no calls, so the inactive one
        contributes nothing instead of a block of zeros.

        The uma split carries a subtlety the mace one does not. UMA builds its
        neighbour list INSIDE the forward (otf_graph), so `uma_forward_frac` near 1 is
        the expected reading and says nothing about whether that graph construction is
        cheap. Only present when uma_utils.install_uma_graph_timer() has been called,
        `energy/uma_graph_frac_of_forward` is the number that actually answers it.

        Drained unconditionally so the phase counters cannot accumulate across a
        window in which nothing else was logged; returns {} on stages with no energy
        calls, exactly as BaseSet does."""
        base = super().drain_energy_timing()
        for phases in (drain_mace_phase_timing(), drain_uma_phase_timing()):
            if base and phases:
                base.update(phases)
        return base

    def attach_gas_phase_reference(self, crystal_batch):
        """
        Host the MLIP gas-phase reference instead of recomputing it every call.

        WHAT IT IS. A lattice energy is (crystal - isolated molecule); mxtaltools'
        compute_lattice_uma/_mace evaluate BOTH legs per call. The second leg is an
        isolated molecule in a P1 cell at pbc=False, so for the rigid molecules this
        sampler uses its value depends only on MOLECULE IDENTITY -- not on the cell,
        not on the centroid, and (UMA being rotation-invariant) not on the sample's
        orientation either. Recomputing it per call buys nothing and costs a whole
        extra MLIP forward plus its host-side batch construction: roughly half the
        energy call.

        HOW IT SKIPS. compute_lattice_uma is already written as
        `if not hasattr(self, 'uma_gas_pot')`, so simply carrying the attribute on
        the batch bypasses the leg -- no change is needed in mxtaltools.

        HOW THE VALUE IS PRODUCED. By calling mxtaltools' own
        compute_lattice_gas_phase_* on one representative crystal per molecule,
        rather than reimplementing it. That leg has real structure worth not
        duplicating: a P1 reset, box_analysis, force_rebuild, and for Z'>1 a
        per-conformer split followed by a scatter-MEAN back onto the parent graph.

        WHAT CHANGES NUMERICALLY. Every sample of a molecule now gets ONE reference
        value instead of that molecule's value at its own orientation. The
        difference is UMA's rotation-invariance error, multiplied by 96.485 into
        kJ/mol -- i.e. this REMOVES a per-sample noise term from the reward rather
        than adding one. `gas_reference_audit` measures that term; run it before
        trusting the assumption on a new molecule set.

        Keyed on mol_id, which train.py's init_identifiers mints per identifier
        string. No mol_id (toys, unkeyed batches) -> silently do nothing and let the
        original per-call path run.
        """
        if self.energy_function not in ('uma', 'mace'):
            return
        if not getattr(self, 'host_gas_phase_reference', True):
            return
        mol_id = getattr(crystal_batch, 'mol_id', None)
        if mol_id is None:
            return

        key = f'{self.energy_function}_gas_pot'
        cache = self._gas_pot_cache
        ids = mol_id.tolist()
        missing = [i for i in dict.fromkeys(ids) if i not in cache]
        if missing:
            # one representative crystal per unseen molecule -- FIRST occurrence, so
            # the reference is a real sample of that molecule rather than a synthetic
            # pose the rest of the pipeline never produces
            first = {}
            for row, mid in enumerate(ids):
                if mid in missing and mid not in first:
                    first[mid] = row
            rows = torch.tensor([first[m] for m in missing], dtype=torch.long,
                                device=crystal_batch.device)
            sub = crystal_batch.subsample_new_batch(rows)
            fn = (sub.compute_lattice_gas_phase_uma if self.energy_function == 'uma'
                  else sub.compute_lattice_gas_phase_mace)
            vals = fn(self.predictor).detach()
            # RAISE RATHER THAN CACHE. Everywhere else a failed MLIP forward costs
            # the affected rows, because NaN is filtered downstream. Here it would
            # cost the whole RUN: this value is computed once per molecule and then
            # reused for every future sample of it, so caching a bad one silently
            # offsets that molecule's lattice energy by the entire gas leg (~20,000
            # kJ/mol) until the process exits. There is no per-row salvage at cache
            # time and no later opportunity to notice, so stopping is the only
            # honest option.
            if not torch.isfinite(vals).all():
                bad = [m for slot, m in enumerate(missing) if not torch.isfinite(vals[slot])]
                raise RuntimeError(
                    f'gas-phase reference for mol_id(s) {bad} came back non-finite '
                    f'({self.energy_function}). This is cached for the whole run, so '
                    f'it is refused rather than stored. Check the run log for "UMA '
                    f'error" and energy/uma_crash_calls; re-run once the MLIP is '
                    f'healthy, or set host_gas_phase_reference=False to compute the '
                    f'leg per call at roughly double the energy cost.')
            for slot, mid in enumerate(missing):
                cache[mid] = float(vals[slot])
            print(f"gas reference: cached {len(missing)} molecule(s) "
                  f"({len(cache)} total) -- skipping the gas leg from here on")

        ref = torch.tensor([cache[i] for i in ids], dtype=torch.float32,
                           device=crystal_batch.device)
        crystal_batch.add_graph_attr(ref, key)

    @torch.no_grad()
    def gas_reference_audit(self, crystal_batch, n: int = 8):
        """
        Measure what hosting the gas reference actually costs in accuracy: recompute
        the leg for `n` live samples and compare against the cached value, in kJ/mol.

        This is the number that decides whether hosting is a pure speedup or a
        correctness fix. The gas energy is subtracted and then scaled by 96.485, so a
        spread here is noise that was riding in every reward -- against a lattice
        energy of order 100 kJ/mol, a few tenths is real. Returns {} when hosting is
        off or unkeyed.
        """
        if self.energy_function not in ('uma', 'mace'):
            return {}
        key = f'{self.energy_function}_gas_pot'
        cached = getattr(crystal_batch, key, None)
        if cached is None:
            return {}
        rows = torch.arange(min(n, crystal_batch.num_graphs), device=crystal_batch.device)
        sub = crystal_batch.subsample_new_batch(rows)
        delattr(sub, key)  # force the real leg to run
        fn = (sub.compute_lattice_gas_phase_uma if self.energy_function == 'uma'
              else sub.compute_lattice_gas_phase_mace)
        fresh = fn(self.predictor).detach()
        drift = (fresh - cached[rows]) * 96.485
        return {'gas_ref/drift_mean_kj': float(drift.mean()),
                'gas_ref/drift_absmax_kj': float(drift.abs().max()),
                'gas_ref/drift_std_kj': float(drift.std()) if drift.numel() > 1 else 0.0}

    def stamp_lj_coeff(self, crystal_batch):
        """Write this run's `lj_coeff` onto the batch as a per-graph attribute.

        THE COEFFICIENT RIDES WITH THE DATA. `compute_eLJ_energy` reads it and
        scales its own output, so `.elj` is calibrated the moment it is written
        and every consumer of that attribute -- buffer y, the energy marginal,
        the prior gates -- sees one quantity instead of a raw sum that each
        caller had to remember to scale. Nothing downstream multiplies again;
        `generator_energy` consumes `mol_energy` unscaled for exactly that
        reason.

        Stamped HERE because `instantiate_crystals` is the single point every
        freshly-built crystal passes through on its way to `analyze`. Rows that
        were STORED before this existed carry a raw `.elj` and no attribute, and
        `generator_energy` reads the stored value rather than recomputing it --
        so those need migrating (stamp + rescale the column), not just stamping.
        The absent attribute is what identifies them.
        """
        n = crystal_batch.num_graphs
        crystal_batch.lj_coeff = torch.full((n,), float(self.lj_coeff),
                                            device=crystal_batch.device,
                                            dtype=torch.float32)

    #: how far a batch's stamped lj_coeff may sit from the run's before it is a
    #: different calibration rather than a float round-trip through a .pt
    LJ_COEFF_RTOL = 1e-6

    def assert_lj_coeff_stamped(self, crystal_batch):
        """Refuse a batch whose `.elj` is in an unknown currency.

        `.elj` is read off the row here, never recomputed, so a row stored before
        the coefficient rode with the data carries a RAW sum -- and since
        `crystal_energy` no longer multiplies, its composite comes out inflated by
        1/lj_coeff (2.62x on mipcas, measured). Finite, plausible, and wrong on
        every backward and replay draw. There is nothing in the value itself to
        tell the two apart, so the ABSENCE of the stamp is the only signal, and it
        has to be fatal rather than defaulted.

        Presence is not sufficient either: two sources can both be stamped and
        DISAGREE -- a prior calibrated at 0.3636 mixed with an anchor set built at
        1.0 would pass an existence check and silently blend currencies. So the
        value is compared too.

        `latent_energy` routes never read `.elj` and never reach this.
        """
        coeff = getattr(crystal_batch, 'lj_coeff', None)
        if coeff is None:
            raise AttributeError(
                "crystal_batch carries no `lj_coeff`, so its `%s` is in an unknown "
                "currency. Freshly built crystals are stamped by "
                "analyze_crystal_batch; a batch reaching here without one was "
                "STORED before the coefficient rode with the data (a buffer "
                "sidecar, a prior .pt). Migrate it -- stamp the run's coefficient "
                "and multiply the stored `%s` column by it -- rather than letting "
                "its %s term score %.3gx too large (the composite less, since the "
                "other terms do not scale: 2.62x on mipcas against 2.75x here)."
                % (self.energy_function, self.energy_function, self.energy_function,
                   1.0 / float(self.lj_coeff) if self.lj_coeff else float('inf')))
        # EVERY ROW, not row 0. The case this exists to catch is a MIXED batch --
        # prior rows at 0.3636 collated with anchor rows at 1.0 -- and a
        # single-element read passes that whenever row 0 happens to match the
        # run. The mixture is precisely what a row-0 check cannot see.
        vals = torch.as_tensor(coeff).flatten().to(torch.float64)
        want = float(self.lj_coeff)
        bad = (vals - want).abs() > self.LJ_COEFF_RTOL * max(abs(want), 1.0)
        if bool(bad.any()):
            uniq = torch.unique(vals).tolist()
            raise ValueError(
                f'crystal_batch carries lj_coeff values {uniq[:8]}'
                f'{" ..." if len(uniq) > 8 else ""} but this run uses {want!r} '
                f'({int(bad.sum())} of {vals.numel()} rows disagree). Both sides '
                f'are stamped, so this is two energy currencies mixed in one '
                f'batch, not a missing migration.')

    def analyze_density_guarded(self, crystal_batch, analyze_kwargs):
        """crystal_batch.analyze(self.computes), except that with cfg:energy_config.mlip_max_packing_coeff set, a cell
        whose packing coefficient is above it is not handed to the MLIP: its energy key carries
        |cfg:energy_config.implausible_energy_below|, so it is read downstream as the screen's rows are (a clash), and
        its other computes (the reduction penalty) are evaluated as usual. The rows are counted in mlip_guarded_rows.
        With cfg:energy_config.mlip_min_contact set, a cell whose closest intermolecular atom pair is nearer than it
        (MXtalTools run_search.closest_intermolecular_contact, built with the analysis's std_orientation) is guarded the
        same way and counted in mlip_contact_rows: MACE's energy holes are interpenetrated cells at ordinary packing
        (acr_nov25 stores, 2026-11-29: 160 rows from -150 to -999 kJ/mol per molecule, every one with its closest pair
        at 0.21-0.57 A; real rows within 3 kT of the floor 1.63 A and up, the five priors' states 1.50 A and up).

        Why: MACE's neighbour list grows with the density, and one cell far denser than any crystal can run the card
        out of memory on its own. A barely trained exact-density flow draws such cells: over acridine's sg 14 latent box
        (inn_acr_oct23, 2026-10-23) 73% of cells have a packing coefficient above 1, the median 3.3 and the largest
        ~600, and the untrained flow's first evaluation failed at one crystal per call. The density wall already puts
        any such cell hundreds of kJ/mol above every crystal, so the guard moves no reward a sampler of the problem
        should see."""
        stored = getattr(crystal_batch, 'stored_mlip_energy', None) if getattr(self, '_use_stored_mlip', False) else None
        if stored is not None:   # use_stored_mlip_energy: every row's MLIP energy is given, the rest computed
            rest = [k for k in self.computes if k != self.energy_function]
            out = crystal_batch.analyze(rest, **analyze_kwargs) if rest else {}
            out[self.energy_function] = torch.as_tensor(stored).reshape(-1).to(crystal_batch.device, torch.float32)
            return out
        cap = self.mlip_max_packing_coeff
        dense = torch.zeros(crystal_batch.num_graphs, dtype=torch.bool, device=crystal_batch.device)
        if cap is not None:
            dense = crystal_batch.packing_coeff.flatten() > cap
        n_dense = int(dense.sum())
        if self.mlip_min_contact is not None:
            from mxtaltools.crystal_search.run_search import closest_intermolecular_contact
            ok = torch.nonzero(~dense).flatten()
            if len(ok):   # a dense cell is guarded already, and its cluster is the expensive one
                near = closest_intermolecular_contact(
                    crystal_batch.subsample_new_batch(ok),
                    std_orientation=bool(analyze_kwargs.get('std_orientation', False))).to(dense.device)
                clash = near < self.mlip_min_contact
                if bool(clash.any()):
                    dense = dense.clone()
                    dense[ok[clash]] = True
                    self.mlip_contact_rows += int(clash.sum())
        if not bool(dense.any()):
            return crystal_batch.analyze(self.computes, **analyze_kwargs)
        keep, drop = torch.nonzero(~dense).flatten(), torch.nonzero(dense).flatten()
        if not hasattr(crystal_batch, 'computes'):
            # analyze binds these on the batch it runs on; the sub-batches get them, so the batch itself must too, or
            # it no longer appends to a batch analyze ran on (batched_analyze_crystal_batch's chunks)
            crystal_batch._init_computes()
        rest = [k for k in self.computes if k != self.energy_function]
        parts = []  # (rows, outputs) per sub-batch
        if len(keep):
            parts.append((keep, crystal_batch.subsample_new_batch(keep).analyze(self.computes, **analyze_kwargs)))
        guarded = crystal_batch.subsample_new_batch(drop).analyze(rest, **analyze_kwargs) if rest else {}
        like = parts[0][1][self.energy_function] if parts else torch.zeros(0, dtype=torch.float32)
        guarded[self.energy_function] = torch.full((len(drop),) + tuple(like.shape[1:]),
                                                   abs(self.implausible_energy_below), dtype=like.dtype,
                                                   device=crystal_batch.device)
        parts.append((drop, guarded))
        order = torch.cat([rows for rows, _ in parts])
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(len(order), device=order.device)
        keys = set().union(*(o.keys() for _, o in parts))
        missing = [k for k in keys if any(k not in o for _, o in parts)]
        if missing:
            raise RuntimeError(f'analyze_density_guarded: outputs {missing} came back from one sub-batch only')
        self.mlip_guarded_rows += n_dense
        return {k: torch.cat([o[k].to(crystal_batch.device) for _, o in parts])[inverse.to(crystal_batch.device)]
                for k in keys}

    def analyze_crystal_batch(self, x, mol_batch, temperature, return_batch=False,
                              keep_grads: bool = False):  # x is gfn_outputs
        crystal_batch = self.instantiate_crystals(x, mol_batch)
        self.stamp_lj_coeff(crystal_batch)
        if not getattr(self, '_use_stored_mlip', False):   # a stored MLIP energy needs no gas leg
            self.attach_gas_phase_reference(crystal_batch)

        analyze_kwargs = dict(cutoff=10,
                              supercell_size=10,
                              std_orientation=False,
                              predictor=self.predictor)
        analyze_kwargs.update(self.analyze_kwargs)

        if self.vector_conditioning:
            # per-sample condition override: today's static self.analyze_kwargs['c']/['width']
            # (a single fixed vector from YAML) isn't valid once distinct molecules_path entries
            # carry their own condition vectors, so replace them with the per-sample values
            # carried on the batch itself (set on each entry when the toy dataset was built,
            # riding through condition_samples/instantiate_crystals like any other attribute).
            # mxtaltools' latent_multiharmonic_en/_latent_field_params already broadcasts a
            # [B, cond_dim] `c` correctly (einsum 'kdc,...c->...kd').
            if not hasattr(crystal_batch, 'c'):
                raise RuntimeError(
                    "vector_conditioning is enabled but crystal_batch has no `c` attribute -- "
                    "instantiate_crystals likely dropped it (e.g. via init_blank_crystal_batch's "
                    "set_mol_attrs), or molecules_path/prior_path entries weren't built with `c` set "
                    "(see data_processing/generate_toy_prior.py)."
                )
            analyze_kwargs['c'] = crystal_batch.c.to(x.device)
            if hasattr(crystal_batch, 'width'):
                analyze_kwargs['width'] = crystal_batch.width.to(x.device)

        # the exp6 route's RDKit charges: each row's SMILES rides on the batch for this analyze call only (MXtalTools
        # exp6_ff.batch_charges reads crystal_batch.smiles), so no buffer or store row gains a string column
        smiles_route = getattr(self, 'exp6_smiles', None) is not None
        had_smiles, own_smiles = 'smiles' in crystal_batch.keys(), getattr(crystal_batch, 'smiles', None)
        if smiles_route:
            crystal_batch.smiles = self.exp6_row_smiles(crystal_batch)
        try:
            with torch.set_grad_enabled(keep_grads):
                out = self.analyze_density_guarded(crystal_batch, analyze_kwargs)
        finally:
            if smiles_route:
                if had_smiles:
                    crystal_batch.smiles = own_smiles
                else:
                    delattr(crystal_batch, 'smiles')

        for key in out.keys():
            crystal_batch.add_graph_attr(out[key], key)

        crystal_energy, ens_dict = self.generator_energy(crystal_batch, temperature, raw_latents=x)

        crystal_batch.add_graph_attr(crystal_energy, 'gfn_energy')

        # A "just patch it for now" pass used to sit here, zeroing any inf/nan in
        # crystal_energy. It is REMOVED, not moved: generator_energy now raises on
        # a non-finite energy, so this was unreachable, and an unreachable repair
        # reads as a safety net that is holding. It was also the worse of the two
        # behaviours -- energy 0 is a plausible MIDDLING reward, so a clash became
        # an ordinary-looking sample that a buffer would happily admit, rather
        # than something anything downstream could notice.

        _capture = getattr(self, '_mol_energy_capture', None)
        if _capture is not None:   # the stored lattice-energy column, graph attached (capture_mol_energy)
            _capture.append(ens_dict['mol_energy'])
        for key in ens_dict.keys():
            setattr(crystal_batch, key, ens_dict[key].cpu().detach())

        if return_batch:
            return crystal_energy, clean_batch(crystal_batch.cpu().detach())
        else:
            return crystal_energy, None

    #: The three REWARD LEGS generator_energy captures under capture_reward_legs(),
    #: in this order and in ENERGY units (before energy()'s division by
    #: temperature): flow_energy (0 on a run without a flow), physical_energy, and
    #: the bounding total. The training total is
    #:     (1 - lam) * flow + lam * phys + bound     for lam strictly inside (0, 1)
    #:     flow + bound / phys + bound               at lam = 0 / lam = 1, EXACTLY
    #: (see the endpoint note in generator_energy). Consumed by
    #: gflownet_losses.terminal_force_legs, which stores each leg's gradient so a
    #: replay row's terminal force can be re-mixed at a later lambda.
    REWARD_LEGS = ('flow', 'phys', 'bound')

    @contextlib.contextmanager
    def use_stored_mlip_energy(self):
        """Inside the block, an analysed batch carrying ``stored_mlip_energy`` [B] (the MLIP route's energy key, kJ/mol
        per molecule) takes it as each row's MLIP energy and computes only the other computes, with no MLIP call
        (analyze_density_guarded). For rows whose MLIP energy is already known, e.g. a search's recorded descent states
        (data_processing/build_noised_prior.py --stored_energies). A batch without the attribute is analysed as usual.
        Not re-entrant."""
        if self.energy_function not in ('mace', 'uma'):
            raise ValueError(f'use_stored_mlip_energy is for the MLIP routes, not {self.energy_function!r}')
        if getattr(self, '_use_stored_mlip', False):
            raise RuntimeError('use_stored_mlip_energy blocks do not nest')
        self._use_stored_mlip = True
        try:
            yield
        finally:
            self._use_stored_mlip = False

    @contextlib.contextmanager
    def capture_mol_energy(self):
        """Collect, per analyze_crystal_batch call inside the block (call order; the OOM-recovery path chunks one
        batch into several), the [B] mol_energy column the call stores on its rows, graph attached, so that under
        keep_grads its gradient with respect to the analysed state is the gradient of exactly that stored column
        (build_noised_prior --forces). Not re-entrant; the list is dropped on exit."""
        if getattr(self, '_mol_energy_capture', None) is not None:
            raise RuntimeError("capture_mol_energy blocks do not nest")
        self._mol_energy_capture = []
        try:
            yield self._mol_energy_capture
        finally:
            self._mol_energy_capture = None

    @contextlib.contextmanager
    def capture_reward_legs(self):
        """Collect the reward legs of every row scored inside the block: a list
        of [B, 3] tensors, one per generator_energy call in call order (the
        OOM-recovery path chunks one batch into several calls). The tensors
        keep their graph, so under keep_grads each leg differentiates on its
        own. Not re-entrant. The capture list is dropped on exit whatever
        happens, so no graph is ever left parked on the energy function."""
        if getattr(self, '_reward_leg_capture', None) is not None:
            raise RuntimeError("capture_reward_legs blocks do not nest")
        self._reward_leg_capture = []
        try:
            yield self._reward_leg_capture
        finally:
            self._reward_leg_capture = None

    def generator_energy(self, crystal_batch, temperature, raw_latents: Optional[torch.tensor] = None):
        ens_dict = {}

        # BEFORE latent_params() below, which calls canonicalize_zp_aunits() IN PLACE:
        # the Z'>1 ordering term punishes the POLICY for emitting a non-canonical aunit
        # order, so it has to be read off the emitted state. Reading it after the batch
        # had been canonicalized is what made it identically zero (it was unreachable
        # anyway while max_z_prime was pinned at 1).
        zp_ordering_energy = None
        if self.max_z_prime > 1:
            zp_ordering_energy = self.compute_zp_order_penalty(crystal_batch, raw_latents)

        # Gauge by route: on toys every latent dim is real data and the default
        # gauge-fix MUTATES the batch's centroids in place -- this call, running
        # inside the init analysis pass, was what re-pinned the toy prior's
        # u,v,w after every other read had been converted (P1 tripwire hunt,
        # 2026-08-24).
        latents = crystal_batch.latent_params(gauge_fix_free_axes=self.is_crystal)
        if raw_latents is not None:
            upper_violation = F.relu(raw_latents - 1)
            lower_violation = F.relu(-(raw_latents + 1))
            # quadratic term gives a gentle, zero-slope onset right at the boundary; quartic
            # term steepens the wall for larger excursions without sharpening that onset
            bounding_energy = (upper_violation ** 2# + upper_violation ** 4
                               + lower_violation ** 2# + lower_violation ** 4
                               ).sum(
                dim=-1)  # discourage exploration beyond clip range
        else:
            bounding_energy = torch.zeros_like(latents[:, 0])

        if zp_ordering_energy is not None:
            bounding_energy = bounding_energy + zp_ordering_energy

        # energy() divides the total energy by temperature before use; pre-multiply here so
        # this domain-validity constraint stays equally stiff across sampling temperatures,
        # matching the same compensation already applied to jacobian_energy below
        bounding_nats = bounding_energy   # before the x T: the term's share of -log R, the same at every T
        bounding_energy = bounding_energy * temperature

        # `and not self.latent_energy`: a latent-scored crystal (latent_gaussian) has a
        # real crystal parameterization but no packing coefficient, pressure term or
        # physical mol_energy to read, so it must not enter this block. Without the
        # second clause it would walk straight into density_penalty(packing_coeff).
        if self.is_crystal and not self.latent_energy:
            density_energy = density_penalty(crystal_batch.packing_coeff, lo=self.density_wall_start)
            self.assert_lj_coeff_stamped(crystal_batch)
            mol_energy = getattr(crystal_batch, self.energy_function)
            if self.energy_function not in PER_MOLECULE_ENERGY_FUNCTIONS:   # exp6: already per molecule, kJ/mol
                mol_energy = mol_energy / crystal_batch.z_prime

            if self.energy_function in ['lj', 'qlj', 'elj'] and self.lj_rescale is not None:
                # rescale functions with LJ-type minima to uma statistics
                mol_energy = self.lj_rescale * mol_energy

            if self.implausible_energy_below is not None:
                mol_energy, flagged = screen_implausible_energy(mol_energy, self.implausible_energy_below)
                self.implausible_rows += int(flagged.sum())

            reduction_energy = F.relu(crystal_batch.reduction_en)  # punish positive energies
            reduction_nats = reduction_energy
            # same temperature compensation as bounding_energy above -- this is a validity
            # constraint, not part of the target Boltzmann distribution, so it shouldn't soften at high T
            reduction_energy = reduction_energy * temperature

            atm_conv = 101325  # conversion from atmospheres to Pa
            PV_en_conv = 6.022 * 10 ** -10  # conversion to energy in Pa*A^3 to kJ/mol
            pressure_energy = self.pressure * PV_en_conv * atm_conv * crystal_batch.cell_volume / crystal_batch.sym_mult / crystal_batch.z_prime

            ens_dict['reduction_energy'] = reduction_energy
            ens_dict['mol_energy'] = mol_energy
            ens_dict['density_energy'] = density_energy
            ens_dict['bounding_energy'] = bounding_energy
            ens_dict['pressure_energy'] = pressure_energy
            # the two validity penalties in nats (their x T cancels in log R): read by store_terms_from. Neither key
            # name holds 'energy', so log_thermo_properties does not log them
            ens_dict['penalty_nats'] = self.bounding_coeff * bounding_nats + self.reduction_coeff * reduction_nats
        else:
            # reduction_energy is structurally zero for a latent-scored problem, which is
            # what keeps the analytic log Z exact. It matters: on P-1 the reduced region
            # is a thin, oddly-shaped set in box-latent space, and no zero-reduction ball
            # wide enough for a gaussian was found in 4000 draws (best: 0 at the centre,
            # 0.105 at the edge of a +-0.15 ball). Leaving the penalty on would contaminate
            # the target by ~1 nat at 1.5 sigma. Being structural rather than a config
            # knob means a config cannot switch it back on by accident.
            reduction_energy = torch.zeros_like(bounding_energy)
            # still log the bounding term -- for a latent-scored problem it is the ONLY
            # active penalty, so dropping it from ens_dict would leave the run with no
            # visibility into the one thing constraining the box
            ens_dict['bounding_energy'] = bounding_energy
            ens_dict['penalty_nats'] = self.bounding_coeff * bounding_nats

        if self.energy_function == 'latent_harmonic':
            crystal_energy = getattr(crystal_batch, 'latent_harmonic')

        elif self.energy_function == 'latent_multiharmonic':
            crystal_energy = getattr(crystal_batch, 'latent_multiharmonic')

        elif self.energy_function == 'latent_gaussian':
            # Same compute as latent_harmonic (crystal_analysis.py reuses the function),
            # but on a batch whose is_crystal is True -- so dead rows, periodic angle dims
            # and the jacobian correction are all live. Set `c` to the canonical value
            # (0.0) on dead rows in analyze_kwargs and the energy becomes live-dims-only
            # for free: their contribution is exactly ((0 - 0)/w)^2 = 0.
            crystal_energy = getattr(crystal_batch, 'latent_gaussian')

        elif self.energy_function == 'latent_knn':
            # `latents`, not raw_latents: the reference draw was extracted through the
            # same latent_params(gauge_fix_free_axes=is_crystal) call above, and the two
            # must share a gauge or every distance is wrong by a free-axis translation
            # that nothing downstream would flag.
            crystal_energy = self.prior_knn.energy(latents)

        elif self.energy_function in ['lj', 'qlj', 'elj', 'silu', 'uma', 'mace', 'exp6']:
            # NO `self.lj_coeff *` HERE ANY MORE: `.elj` arrives already scaled,
            # because compute_eLJ_energy multiplies by the batch's own lj_coeff
            # (stamp_lj_coeff writes it). Multiplying again would square the
            # calibration -- 0.132 instead of 0.364 on mipcas -- and stay finite
            # and plausible the whole way. The composite total is unchanged: the
            # same product, formed one step earlier.
            # density_reference_temperature set: the wall x T / T_ref, the same nats at every T (log_r_from_terms)
            crystal_energy = mol_energy + self.density_coeff * self._tempered_density(density_energy, temperature) \
                + pressure_energy

        else:
            assert False, f'{self.energy_function} not implemented'

        # `or self.latent_energy`: the jacobian is a CHANGE OF MEASURE from the box-latent
        # parameterization to the physical one (cartesian aunit position, Haar rotation), so
        # that a target defined by a PHYSICAL energy is sampled correctly in physical space.
        # A latent-space analytic target is defined IN the latent space, so there is no
        # measure to correct and the correction is not merely unnecessary but wrong: the
        # target would become gaussian * |J|, which has no closed form in box coordinates.
        # It would also silently break the dead-row test itself -- rows 3/4/5 are cell
        # angles, which enter cell_volume, so with the jacobian on those dims are no longer
        # flat even when the energy ignores them, and the rows-live arm's fictitious volume
        # stops being log 2 per dim.
        if not self.is_crystal or self.latent_energy:
            jacobian_energy = torch.zeros_like(bounding_energy)
            ens_dict['log_reference_nats'] = torch.zeros_like(bounding_nats)
        elif self.crystal_coordinates == 'fd':
            # the same change of measure, from Lebesgue on the FD chart's s to the reference measure (Haar
            # orientation, fractional centre x Z' log V, the latent's cell measure): fd_coordinates.log_reference
            jacobian_energy = -temperature * crystal_batch.fd_log_reference
            ens_dict['jacobian_energy'] = jacobian_energy
            ens_dict['log_reference_nats'] = torch.as_tensor(crystal_batch.fd_log_reference)   # its share of log R
        else:
            jacobian_energy, jacobian_components = self.compute_jacobian(crystal_batch, temperature)
            ens_dict.update(jacobian_components)
            ens_dict['log_reference_nats'] = torch.zeros_like(bounding_nats)

        # THE PATH'S TWO LEGS. The mix is EXACTLY LINEAR in them:
        #
        #     total_lam = (1 - lam) * flow_energy + lam * physical_energy
        #                 + bounding_energy * bounding_coeff
        #
        # so a stored pair re-mixes to any lambda by a plain weighted sum, with no
        # rescore and no correction term. Delta = physical_energy - flow_energy is
        # the path's sufficient statistic.
        #
        # `flow_energy` IS the lambda=0 leg -- there is no separate key for it. An
        # `energy_at_lambda0` briefly existed and was deleted: once bounding moved
        # out to the total it was byte-for-byte `flow_energy`, i.e. a second name
        # for one tensor, which is the collision that has cost this codebase real
        # bugs. `physical_energy` needs its own key because it is
        # crystal + reduction*rc + jacobian and matches no single existing attribute.
        # ⚠ Neither leg is the total at its endpoint -- bounding is added outside
        # both -- which is exactly what makes them valid for a STORED row, whose
        # live re-score carries no bounding at all.
        lam = float(self.lambda_mix)
        flow_energy = None
        if self.prior_flow is not None:
            if self.energy_clip is not None:
                raise ValueError(
                    "lambda mixing and reward_range/energy_clip cannot both be active: the "
                    "clip is a nonlinear rescale of the PHYSICAL energy, so applying it to a "
                    "mixture would make the lambda=0 endpoint something other than the flow. "
                    "Set reward_range: null for null-test and annealing runs.")
            # * temperature so energy()'s later division by it cancels: the flow is a
            # log-density, not a Boltzmann energy, and must not be tempered. The
            # physical leg keeps its temperature dependence.
            flow_energy = self.prior_flow.energy(latents) * temperature
            ens_dict['flow_energy'] = flow_energy
            ens_dict['lambda_mix'] = torch.full_like(flow_energy, lam)

        # ⚠ THE LEGS EXCLUDE `bounding_energy`, DELIBERATELY, and it is added to the
        # total instead. Two reasons, and the second is the load-bearing one:
        #
        # 1. SEMANTICS. Bounding is the only term computed from `raw_latents` -- a
        #    penalty on what the POLICY EMITTED, not a property of the structure.
        # 2. STORED ROWS. A buffer row re-scored through prebuilt_sample_to_reward
        #    gets bounding from the raw_latents the CALLER hands it -- the stored
        #    trajectory's pre-clamp terminal on the replay path (train.py
        #    _finish_replay_draw, 2026-09-13), nothing on the prior-buffer path, so
        #    there bounding is 0. A leg carrying an ADMISSION-TIME bounding term
        #    would be permanently wrong for every stored row, and -- since it
        #    enters the mix with total weight (1-lam) + lam = 1 -- recomposing at
        #    the current lambda would NOT remove it. Excluding it from the legs is
        #    what makes a stored pair of legs re-mixable into exactly the row's
        #    live energy by a plain weighted sum, with bounding scored live on top.
        #
        # The total is algebraically unchanged either way (bounding carried weight
        # 1 before and carries weight 1 now), so lambda-free runs stay bit-identical.
        bounding_total = bounding_energy * self.bounding_coeff
        if self.energy_clip is not None:
            # the clip and the flow are mutually exclusive (raised above), so
            # there is no lambda=0 endpoint here and this IS the physical leg.
            # The clip is nonlinear and brackets bounding, so it cannot be pulled
            # back out -- this branch keeps bounding inside the leg and adds no
            # second copy below.
            clipped = (log_rescale_positive(crystal_energy, self.energy_clip) +
                       bounding_total +
                       reduction_energy * self.reduction_coeff)
            # to prevent total saturation by the energy function, add a buffer over the clip
            physical_energy = (
                log_rescale_positive(clipped, self.energy_clip + 0.1 * np.abs(self.energy_clip))
                + jacobian_energy)
            bounding_total = torch.zeros_like(bounding_total)
        else:
            crystal_leg = crystal_energy
            if self.physical_energy_clip is not None:
                # PHYSICAL-LEG TAIL CLIP: log-compress crystal energies above an
                # absolute cutoff so a sterically bad sample's reward penalty grows
                # like log(E) instead of E under lambda mixing. Only the physical
                # leg is rescaled, so the lambda=0 endpoint is still exactly the
                # flow and a stored pair of legs still re-mixes by a weighted sum.
                # `physical_clip_active_frac` says how many rows it compressed.
                crystal_leg = log_rescale_positive(crystal_energy, self.physical_energy_clip)
                ens_dict['physical_clip_active_frac'] = torch.full_like(
                    crystal_energy, float((crystal_energy > self.physical_energy_clip).float().mean()))
            physical_energy = (crystal_leg +
                                 reduction_energy * self.reduction_coeff +
                                 jacobian_energy)

        # THE PER-CONDITION REFERENCE, on the PHYSICAL leg only and after any clip: under
        # lambda mixing it scales with lambda so the flow endpoint stays exact, and the
        # clips keep their absolute thresholds. ens_dict['mol_energy'] stays raw.
        if self.energy_reference_mode is not None:
            if self.energy_reference is not None:
                reference = self.energy_reference_for(
                    self.condition_ids_of(crystal_batch)).to(physical_energy)
                physical_energy = physical_energy - reference
                ens_dict['energy_reference'] = reference
            elif not self._unreferenced_scoring_ok:
                raise RuntimeError(
                    f"energy_config.energy_reference is {self.energy_reference_mode!r} but no "
                    f"reference table is installed: this reward would be in the unreferenced "
                    f"currency. The trainer installs it after init_identifiers; an offline tool "
                    f"must load the checkpoint's 'energy_reference' with set_energy_reference.")

        # WHETHER THE CLIP ACTUALLY FIRED, as a number. Deliberately OUTSIDE the
        # branch above -- that block is frozen by owner decision and this reads
        # from it without altering it.
        #
        # Without this, "the clip is armed" is unfalsifiable from a run's logs:
        # energy_clip appears once in the config panel and nothing reports
        # whether a single sample was ever compressed. On mipcas the clip lands
        # ~620 units above the working range and fires on NOTHING, so a run can
        # look clip-protected while the branch has never executed. That is
        # exactly the shape of failure this codebase keeps producing -- a channel
        # that returns plausible numbers while doing nothing.
        if self.energy_clip is not None:
            # NAME MUST CONTAIN 'energy'. log_thermo_properties logs ens_dict
            # keys via `if ('energy' in key or 'pot' in key)` -- an explicit
            # filter, not a loop over everything -- so a key named
            # `clip_active_frac` is silently dropped and never reaches wandb.
            # Caught only because the tight-clip run logged no such metric.
            ens_dict['energy_clip_active_frac'] = torch.full_like(
                crystal_energy,
                float((crystal_energy > self.energy_clip).float().mean()))

        if flow_energy is None:
            mixed = physical_energy
        elif lam == 0.0:
            # ⚠ NOT `(1-lam)*E0 + lam*E1`: 0 * inf is NaN, so a non-finite
            # PHYSICAL leg would poison a lambda=0 total even though the physical
            # energy carries zero weight there. That is the one run where the
            # physical energy is definitionally irrelevant -- the null test --
            # and it would die on the first clashing sample. Endpoints are taken
            # exactly rather than arithmetically, which also makes lambda=1
            # bitwise E1 by construction instead of by floating-point luck.
            mixed = flow_energy
        elif lam == 1.0:
            mixed = physical_energy
        else:
            mixed = (1.0 - lam) * flow_energy + lam * physical_energy
        # bounding is added ONCE, outside the mix -- see the note above. Zeroed on
        # the energy_clip branch, where it is already sealed inside the leg.
        total_energy = mixed + bounding_total
        _capture = getattr(self, '_reward_leg_capture', None)
        if _capture is not None:
            # the legs the total was composed from, in REWARD_LEGS order, graph
            # attached; a flow-free run captures a zero flow leg so the column
            # has one shape on every route
            _capture.append(torch.stack(
                [flow_energy if flow_energy is not None else torch.zeros_like(physical_energy),
                 physical_energy, bounding_total], dim=-1))
        ens_dict['physical_energy'] = physical_energy

        self._assert_finite_energy(total_energy, ens_dict, crystal_batch)
        return total_energy, ens_dict

    #: Energy functions whose non-finite outputs are EXPECTED and already
    #: contained, so `_assert_finite_energy` must not fire on them. A failed MLIP
    #: forward substitutes NaN deliberately (uma_utils._crashed_energy) and the
    #: design absorbs it: isfinite filters in update_best_energy, the prior-seed
    #: path, and the eval pooled-Z reduction, a non-finite-gradient step skip, and
    #: a MAX_CONSECUTIVE_CRASHES streak tripwire whose stated policy is "tolerate a
    #: blip; refuse to limp". Raising here would sit UPSTREAM of all five and turn
    #: a single transient fault -- below the threshold the retry logic exists to
    #: defer to -- into a dead job.
    _TOLERATES_NONFINITE = ('uma', 'mace')

    def _assert_finite_energy(self, total_energy, ens_dict, crystal_batch):
        """A non-finite energy is a BUG *on the routes that cannot produce one*,
        so raise rather than pass it downstream -- except where it is contained.

        This is the single funnel -- `analyze_crystal_batch` (the live rollout) and
        `prebuilt_sample_to_reward` (the buffer/anchor path) both land here -- so one
        check covers every energy the run produces. It is deliberately a raise and not
        a filter: `log_reward` is `-energy/T`, so a +inf energy becomes a -inf reward,
        and NOTHING downstream rejects one. `AnchorBuffer.admit` tests no finiteness at
        all and sorts candidates by ascending energy, so a -inf row would be admitted
        AS THE BEST ANCHOR for its condition and then persist; a single such row also
        NaNs the whole fused loss, since train.py adds `pooled_coeff * pooled_rows.mean()`
        unguarded.

        WHY THIS IS SCOPED. On ELJ the pair potential is wrapped in nan_to_num and
        the core term is a bounded exponential, so a non-finite total genuinely
        cannot arise from the physics and means something is broken. On an MLIP
        route it CAN and is already handled -- see _TOLERATES_NONFINITE. There is no
        universal answer here, only a per-route one.

        ⚠ AN EARLIER VERSION OF THIS DOCSTRING CLAIMED `reward_range`/`energy_clip`
        used to absorb +inf via `.clip(max=clip)`, and that lambda runs removed that
        protection. BOTH HALVES WERE FALSE. `log_rescale_positive` is
        `where(y > cutoff, cutoff + log1p(y - cutoff), y)`, not a clamp -- +inf
        passes through both of its stages unchanged. The thing that actually
        absorbed non-finites was the `crystal_energy[isinf] = 0` patch in
        analyze_crystal_batch, which this change removed. Kept as a note because
        the false version read as a risk assessment that had been done.

        ⚠ THE SECOND HALF NOW MATTERS MORE, NOT LESS. `set_reward_clip` used to
        have no callers, so `energy_clip` was None on every real crystal run and
        the point was academic. It is armed at init_prior_dataset as of
        2026-09-02, which makes it tempting to read the clip as a non-finite
        guard. IT IS NOT ONE. The clip bounds how far a FINITE energy can climb;
        +inf and NaN reach this raise exactly as before, and this raise is still
        the only thing that stops them.

        The per-component report is the point: it says WHICH term went non-finite, so
        the bug is localised at the raise instead of being inferred from a NaN loss
        thousands of steps later.
        """
        if self.energy_function in self._TOLERATES_NONFINITE:
            return
        bad = ~torch.isfinite(total_energy)
        n_bad = int(bad.sum())
        if n_bad == 0:
            return
        parts = []
        for k, v in ens_dict.items():
            if torch.is_tensor(v) and v.shape[:1] == total_energy.shape[:1]:
                n = int((~torch.isfinite(v)).sum())
                if n:
                    parts.append(f'{k}={n}')
        ids = getattr(crystal_batch, 'identifier', None)
        rows = torch.nonzero(bad, as_tuple=False).flatten()[:5].tolist()
        named = ''
        if isinstance(ids, (list, tuple)) and len(ids) == total_energy.shape[0]:
            named = f'  first offenders: {[ids[i] for i in rows]}'
        raise FloatingPointError(
            f'non-finite energy on {n_bad}/{total_energy.shape[0]} samples '
            f'(energy_function={self.energy_function}, lambda_mix={self.lambda_mix}, '
            f'energy_clip={self.energy_clip}). '
            f'Non-finite components: {", ".join(parts) or "none -- the total alone"}. '
            f'Row indices {rows}.{named} '
            f'This is a bug in the energy, not a bad sample to be filtered: a +inf '
            f'energy becomes a -inf reward, and AnchorBuffer.admit would take it as '
            f'the BEST anchor for its condition.')

    def compute_jacobian(self, crystal_batch, temperature):
        """jacobian correction for aunit positions and orientation angles only"""
        # rotvec columns only, but the CALL still gauge-fixes centroids in place
        # under the default -- same route gating as generator_energy (P1)
        latent_rotvecs = crystal_batch.latent_params(
            gauge_fix_free_axes=self.is_crystal)[:, -3 * crystal_batch.max_z_prime:]
        sph_rotvec = lat2sph_rotvec(latent_rotvecs, crystal_batch.max_z_prime)
        sph = sph_rotvec.view(crystal_batch.num_graphs, crystal_batch.max_z_prime, 3)
        theta = sph[..., 0]  # polar angle
        r = sph[..., 2]  # rotation magnitude
        eps = 1e-8
        # NB the clamps below bound these terms' VALUES, not their gradients, and the
        # non-finite d(jacobian)/dx seen on out-of-box rot_theta rows is NOT fixable here:
        # it is created upstream in latent_params()'s crystal -> latent rotation inverse,
        # whose local derivative is infinite outside the theta chart [0, pi/2], so any mask
        # applied to theta/r here still meets 0 * Inf = NaN in that backward. Measured
        # 2026-09-21: 3 rows in 1024 of a phase-1 policy's draws, all with |rot_theta| > 1.
        # these come from composing the transforms of spherical -> cartesian ball and then to uniform rotation;
        # sum over z', because each dim gets its own correction
        rot_r_energy = - temperature * 2 * torch.log(torch.sin(r / 2).clamp_min(eps)).sum(dim=-1)
        rot_theta_energy = - temperature * torch.log(torch.sin(theta).clamp_min(eps)).sum(dim=-1)
        frac_jacobian_energy = - crystal_batch.z_prime * temperature * torch.log(
            # this comes from the cartesian -> fractional transform, with a factor for each independent object transformed
            crystal_batch.cell_volume / crystal_batch.sym_mult)
        jacobian_energy = rot_r_energy + rot_theta_energy + frac_jacobian_energy
        # split out for logging: the rotational terms diverge (log) at r -> 0 and
        # theta -> 0/pi, so their batch MAX is the diagnostic (train.py's
        # log_thermo_properties logs it); the frac term is the -T*z'*log V measure
        # tilt toward larger cells. jacob_july24 measured healthy-window peaks at
        # 0.8-3.5 nats -- the clamp caps a graze at ~37, seen only during excursions
        components = {
            'jacobian_energy': jacobian_energy,
            'rot_r_jacobian_energy': rot_r_energy,
            'rot_theta_jacobian_energy': rot_theta_energy,
            'frac_jacobian_energy': frac_jacobian_energy,
        }
        return jacobian_energy, components

    def compute_zp_order_penalty(self, crystal_batch, raw_latents: Optional[torch.tensor] = None):
        """
        Penalize the policy for emitting asymmetric units out of the canonical order
        (closest -> furthest from the origin). A domain-validity term on the raw latent,
        exactly like the [-1, 1] range term it is added to.

        Reads `raw_latents` rather than crystal_batch.aunit_centroid so the penalty does
        not depend on whether anything has canonicalized the batch: mxtaltools'
        `latent_params()` calls `canonicalize_zp_aunits()` in place, and the crystal
        builder may canonicalize too, either of which silently zeroes a batch-read
        version of this term. Datasets are stored canonical by construction, so the
        raw_latents=None fallback (prebuilt_sample_to_reward) reads the batch and
        legitimately scores ~0 there.

        The comparison is done on the CELL-fractional centroid, not on the latent
        directly: that is the quantity canonicalize_aunit_order sorts on, and the two
        orderings differ because the aunit box is anisotropic (SG14 auv = [1, .25, 1]),
        so ranking by |latent| would punish states that are already canonical.
        """
        n, k = crystal_batch.num_graphs, self.max_z_prime
        if raw_latents is not None:
            # same [-1,1] -> [0,1] -> *auv chain as inv_latent_transform's centroid leg
            if not hasattr(crystal_batch, 'asym_unit_lut'):
                crystal_batch.build_asym_unit_tensor()
            auvs = crystal_batch.asym_unit_lut[crystal_batch.sg_ind].to(raw_latents.device)
            lat_centroids = raw_latents[:, 6:6 + 3 * k].reshape(n, k, 3)
            per_aunit_centroids = (lat_centroids / 2 + 0.5) * auvs.unsqueeze(1)
        else:
            per_aunit_centroids = crystal_batch.aunit_centroid.reshape(n, k, 3)

        idx = torch.arange(k, device=crystal_batch.device)[None, ...]
        mask = (idx >= (crystal_batch.z_prime[..., None]))[..., None].expand(-1, -1, 3)
        # fill unused z' slots with 1 so they sort last -- OUT OF PLACE: reshape of a
        # contiguous (n, 3*max_z_prime) returns a VIEW, so writing through it would mutate
        # crystal_batch.aunit_centroid itself and sever the autograd path the bounding
        # energy rides on. Same idiom as mxtaltools' canonicalize_aunit_order.
        per_aunit_centroids = torch.where(mask, torch.ones_like(per_aunit_centroids), per_aunit_centroids)
        origin_dists = per_aunit_centroids.norm(dim=2)
        overlaps = -origin_dists.diff(dim=1)
        return F.relu(overlaps).mean(dim=-1) ** 2

    def crystal_multiharmonic_en(self, crystal_batch, latents):
        if not hasattr(self, 'modes'):
            self.modes = torch.tensor(generate_modes(10, self.dim, 4.0, 3.0), device=self.device)
            self.crystal_modes = crystal_batch.latent_transform.inverse(self.modes,
                                                                        crystal_batch.sg_ind[:10],
                                                                        crystal_batch.radius[:10])
        diffs = latents[:, None, :] - self.modes[None, :, :]
        sqdist = (diffs ** 2).sum(dim=-1)  # (B, K)
        exponent = -0.5 * sqdist  # (B, K)
        crystal_energy = -torch.logsumexp(exponent, dim=1)  # (B,)
        return crystal_energy

    def latent_multiharmonic_en(self, crystal_batch, latents):
        if not hasattr(self, 'modes'):
            self.modes = torch.tensor(generate_modes(10, self.dim, 4.0, 3.0), device=self.device)
            self.crystal_modes = crystal_batch.latent_transform.inverse(self.modes,
                                                                        crystal_batch.sg_ind[:10],
                                                                        crystal_batch.radius[:10])
        diffs = latents[:, None, :] - self.modes[None, :, :]
        sqdist = (diffs ** 2).sum(dim=-1)  # (B, K)
        exponent = -0.5 * sqdist  # (B, K)
        crystal_energy = -torch.logsumexp(exponent, dim=1)  # (B,)
        """
                    #Partition function
                    
                    D = self.modes.shape[1]
                    det_term = (2 * np.pi * self.temperature) ** (D / 2)
                    weights = torch.ones(self.modes.shape[0], device=self.modes.device) / self.modes.shape[0]
                    Z = det_term * torch.sum(weights).item()
                    log_Z = np.log(Z)
                    """
        return crystal_energy

    def crystal_harmonic_en(self, crystal_batch):
        # a trivial energy function, for testing
        cell_params = crystal_batch.zp1_cell_parameters()
        if not hasattr(self, 'modes'):
            self.modes = -torch.ones((1, self.dim), device=self.device)
            self.crystal_modes = crystal_batch.latent_transform.inverse(self.modes,
                                                                        crystal_batch.sg_ind[:1],
                                                                        crystal_batch.radius[:1])
        crystal_energy = 0.5 * (cell_params - self.crystal_modes[0]).pow(2).sum(dim=1)
        # analytic Z = (2pi*T)^(d/2)
        return crystal_energy

    @torch.no_grad()
    def prebuilt_sample_to_reward(self, crystals, temperature, return_ens_dict: bool = False,
                                  raw_latents: Optional[torch.Tensor] = None):
        """
        For pre-built, pre-scored crystal, generate the approriate reward for this point in training.
        :param temperature: per-sample torch float tensor containing temperature for each sample to be rewarded
        :param crystals:
        :param return_ens_dict: also return generator_energy's ens_dict (the live legs,
            physical_energy / bounding_energy / flow_energy) as a second value
        :param raw_latents: the POLICY's pre-clamp terminal state for these rows (a stored
            trajectory's last state). With it, the bounding penalty is scored live exactly as
            on a fresh forward row; without it bounding is 0 -- which on the replay seat
            meant the box never reached the policy at all (2026-09-13: samples walked out
            of the box on dim 6 at lambda 0.032 while the replay branch carried the
            training). Bounding stays OUTSIDE the two energy legs either way.
        :return:
        """
        if isinstance(crystals, list):
            crystal_batch = collate_data_list(crystals)
        else:
            crystal_batch = crystals

        energy, ens_dict = self.generator_energy(crystal_batch, temperature, raw_latents=raw_latents)

        if torch.is_tensor(temperature):
            sample_temperature = temperature.to(crystal_batch.device)
        elif isinstance(temperature, float) or isinstance(temperature, int):
            sample_temperature = temperature * torch.ones_like(energy, device=crystal_batch.device)
        else:
            assert False

        if return_ens_dict:
            return -energy / sample_temperature, ens_dict
        return -energy / sample_temperature

    def _tempered_density(self, density_energy, temperature):
        """density_energy x T / density_reference_temperature, broadcast as reduction_energy x temperature is in
        generator_energy; density_energy itself when density_reference_temperature is None."""
        if self.density_reference_temperature is None:
            return density_energy
        return density_energy * (temperature / self.density_reference_temperature)

    def store_terms_from(self, src) -> torch.Tensor:
        """[n, 4] float32 on the CPU, columns STORE_TERM_KEYS (density_energy, pressure_energy, penalty_nats,
        log_reference_nats): the terms of a scored row that do not depend on the temperature it was scored at, read off
        a generator_energy ens_dict or a batch analyze_crystal_batch scored (which carries the ens_dict's keys).
        log_r_from_terms rebuilds log R at any temperature from them and the row's mol_energy."""
        cols = []
        for key in STORE_TERM_KEYS:
            v = src.get(key) if isinstance(src, dict) else getattr(src, key, None)
            if v is None:
                raise ValueError(f"store_terms_from: the scored rows carry no {key!r} (a crystal energy on the FD "
                                 f"chart writes it in generator_energy)")
            cols.append(torch.as_tensor(v).detach().float().flatten().cpu())
        if len({c.numel() for c in cols}) != 1:
            raise ValueError(f"store_terms_from: term columns of {[c.numel() for c in cols]} rows")
        return torch.stack(cols, 1)

    @torch.no_grad()
    def log_r_from_terms(self, energy, terms, log_T) -> torch.Tensor:
        """[n] float32 log R at log10 kT = log_T of rows whose mol_energy is `energy` [n] and whose store_terms_from
        terms are `terms` [n, 4], with no energy call. With T = 10 ** log_T, w = T / density_reference_temperature (1
        when that is None) and U = energy + density_coeff x (dens x w) + pv:

            energy_clip armed:  E = lrp(lrp(U, clip) + T pen, clip + 0.1 |clip|) - T logref
            otherwise:          E = C(U) + T pen - T logref,  C = lrp(., physical_energy_clip) or the identity

        and log R = -E / T, generator_energy's composition term for term (lrp = log_rescale_positive). log_T: [n] or
        one value. Raises under a prior_flow, an energy reference, a latent or non-crystal energy, or a chart other
        than fd, where those terms do not determine log R."""
        if self.prior_flow is not None:
            raise ValueError("log_r_from_terms: a prior_flow mixes a flow leg the stored terms do not hold")
        if self.energy_reference_mode is not None:
            raise ValueError("log_r_from_terms: an energy reference is not among the stored terms")
        if self.latent_energy or not self.is_crystal:
            raise ValueError(f"log_r_from_terms needs a physical crystal energy, not {self.energy_function!r}")
        if self.crystal_coordinates != 'fd':
            raise ValueError("log_r_from_terms needs crystal_coordinates 'fd' (the log reference is the FD chart's)")
        energy = torch.as_tensor(energy).detach().float().flatten()
        terms = torch.as_tensor(terms).detach().float().to(energy.device)
        n = energy.numel()
        if terms.shape != (n, len(STORE_TERM_KEYS)):
            raise ValueError(f"log_r_from_terms: terms of shape {tuple(terms.shape)} for {n} rows")
        log_T = torch.as_tensor(log_T).detach().float().to(energy.device).reshape(-1)
        if log_T.numel() == 1:
            log_T = log_T.expand(n)
        elif log_T.numel() != n:
            raise ValueError(f"log_r_from_terms: {log_T.numel()} temperatures for {n} rows")
        T = 10 ** log_T
        dens, pv, pen, logref = terms.unbind(1)
        u = energy + self.density_coeff * self._tempered_density(dens, T) + pv
        if self.energy_clip is not None:
            clipped = log_rescale_positive(u, self.energy_clip) + T * pen
            total = log_rescale_positive(clipped, self.energy_clip + 0.1 * np.abs(self.energy_clip)) - T * logref
        else:
            leg = u if self.physical_energy_clip is None else log_rescale_positive(u, self.physical_energy_clip)
            total = leg + T * pen - T * logref
        return -total / T

    def energy(self,
               x,
               mol_batch,
               log_temperature: torch.tensor,
               return_exp: bool = False,
               keep_grads: bool = False,
               internal_oom_recovery: Optional[bool] = None):
        """
        Energy is not really bounded. Or necessarily well scaled.
        We do exponential rescaling later with a temperature. For higher temperature,
        potential is less sharply peaked.
        :param mol_batch:
        :param temperature:
        :param x:
        :param internal_oom_recovery: per-call override of self.internal_oom_recovery -- pass
            True to force the adaptive sub-batching/OOM catch-and-shrink path for this call
            regardless of the instance default (e.g. a one-off pass over a huge prior dataset
            at init, where a slow, self-healing pass is preferable to a hard crash).
        :return:
        """
        temperature = 10 ** log_temperature
        if return_exp:
            energy, crystal_batch = self.batched_analyze_crystal_batch(x, mol_batch, temperature,
                                                                       return_batch=return_exp,
                                                                       keep_grads=keep_grads,
                                                                       internal_oom_recovery=internal_oom_recovery)
            return energy / temperature, crystal_batch
        else:
            energy = self.batched_analyze_crystal_batch(x, mol_batch, temperature,
                                                        return_batch=return_exp,
                                                        keep_grads=keep_grads,
                                                        internal_oom_recovery=internal_oom_recovery)
            return energy / temperature

    def batched_analyze_crystal_batch(self, x, mol_batch, temperature,
                                      return_batch=False, keep_grads: bool = False,
                                      internal_oom_recovery: Optional[bool] = None):
        use_recovery = self.internal_oom_recovery if internal_oom_recovery is None else internal_oom_recovery
        if not use_recovery:
            # analyze the whole batch in a single call: no adaptive sub-batching, no OOM
            # catch-and-shrink here -- any OOM raises straight through to the caller, so
            # a global batch size reduction (e.g. train.py's handle_train_epoch_error) can
            # handle it instead of this class quietly shrinking its own internal chunk size.
            outs = self.analyze_crystal_batch(x, mol_batch, temperature,
                                              return_batch=return_batch, keep_grads=keep_grads)
            energy = outs[0] if keep_grads else outs[0].detach()
            if return_batch:
                return energy, outs[1]
            else:
                return energy

        if not hasattr(self, 'batch_size'):
            if self.energy_function in ['uma', 'mace']:
                self.batch_size = 1000
            else:
                self.batch_size = 10000
        cursor = 0
        n_samples = len(x)
        energies = torch.zeros(len(x), dtype=torch.float32, device='cpu')
        already_oomed = False
        parts = []   # each chunk's analysed batch, merged once after the loop (merge_batches)
        while cursor < n_samples:  # todo get a single unified interface for all the places we do this
            try:
                inds = np.arange(cursor, min(n_samples, cursor + self.batch_size))
                mol_batch_i = mol_batch.subsample_new_batch(inds)

                outs = self.analyze_crystal_batch(x[inds], mol_batch_i, temperature[inds],
                                                  return_batch=return_batch, keep_grads=keep_grads)

                if not keep_grads:
                    energies[inds] = outs[0].cpu().detach()
                else:
                    energies[inds] = outs[0].cpu()

                if return_batch:
                    batch_i = outs[1].detach().cpu()
                    for attr in SG_LOOKUP_TABLES:
                        if hasattr(batch_i, attr):
                            delattr(batch_i, attr)
                    parts.append(batch_i)

                cursor += len(inds)
                if (self.batch_size <= 100000) and (self.batch_size < n_samples) and not already_oomed:
                    self.batch_size += max(int(self.batch_size * 0.01), 1)

            except (RuntimeError, ValueError) as e:
                if is_cuda_oom(e):
                    if self.batch_size == 1:
                        assert False, "Cascading OOM failure in molecule energy evaluation"
                    self.batch_size = max(int(self.batch_size * 0.65), 1)
                    # UNSILENCED 2026-08-29. This print was commented out, which made
                    # an energy-side OOM cascade completely invisible: the chunk
                    # ratchets down inside this loop, the global batch controller
                    # never learns, and the only external symptom is the run getting
                    # slower. That is the swallowed-diagnostic shape this project
                    # keeps paying for -- and it matters much more now that the MLIP
                    # phase-2 arms run with internal_oom_recovery TRUE, where this
                    # loop is the ONLY thing standing between the MLIP's memory
                    # ceiling and the training batch.
                    print(f"OOM in energy evaluation: dropping chunk size to "
                          f"{self.batch_size} (n_samples={n_samples})")
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    already_oomed = True
                    sleep(0.1)
                else:
                    raise e

        del outs
        samples_batch = merge_batches(parts) if parts else None
        del parts
        # RESTORED 2026-08-14. These were commented out; on the mace/uma route that
        # left the largest allocation the process ever makes -- the init pass over the
        # whole prior dataset, chunked at supercell_size 10 -- holding its blocks in
        # the caching allocator for the rest of the run. They are free blocks, not a
        # leak, but `cuda_memory_fraction` is a HARD cap (set_per_process_memory_fraction
        # in train.py), so cache the run cannot reuse still counts against it, and the
        # blocks are shaped like supercell neighbour lists that a T-step MLP rollout
        # never asks for.
        #
        # This flush syncs the device, so a caller on the training cadence opts out: the
        # store's dataset growth (train.py::Modeller._store_grow) passes
        # OOM_RECOVERY_KEEP_CACHE, keeping the chunking and the flush an OOM itself runs
        # above. What reaches it is the init pass and the other calls that pass
        # internal_oom_recovery=True, whose footprint outlives them.
        if internal_oom_recovery != OOM_RECOVERY_KEEP_CACHE:
            gc.collect()
            if torch.cuda.is_available():        # synchronize() RAISES with no device
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

        if return_batch:
            return energies.to(x.device), samples_batch
        else:
            return energies.to(x.device)

    def init_blank_crystal_batch(self,
                                 mol_batch):
        device = mol_batch.device
        n = mol_batch.num_graphs

        if self.sg_conditioning or (self.fd_layout is not None and len(self.fd_layout.groups) > 1):
            # each row's own group: an FD state over several groups is the chart of the row's group
            sgs = mol_batch.sg_ind
        else:
            sgs = torch.full(
                (n,),
                int(self.space_groups[0]),
                dtype=torch.long,
                device=device,
            )

        crystal_batch = self.batch.clone().to(self.device)

        ones3 = torch.ones((n, 3), device=device)
        zeros1 = torch.zeros(n, device=device)
        eye3 = torch.eye(3, device=device).expand(n, 3, 3).clone()
        ones1 = torch.ones(n, device=device)
        trues1 = torch.ones(n, dtype=torch.bool, device=device)

        z_ones3 = torch.ones((n, 3 * self.max_z_prime), device=device)
        z_ones1 = torch.ones((n, self.max_z_prime), device=device)
        setattr(crystal_batch, '_num_graphs', mol_batch.num_graphs)
        # `device` is a computed property (self.z.device) on crystal_batch, but z isn't
        # set yet, so temporarily force it via setattr so set_mol_attrs can use self.device.
        # setattr on this class writes straight into the underlying PyG store rather than
        # the property, so it must be removed again once z is populated below -- otherwise
        # it leaks a raw torch.device into to_dict()/clone() and breaks any code that later
        # treats this batch as a plain mol_batch (e.g. crystal batches recycled as anchors).
        setattr(crystal_batch, 'device', mol_batch.device)
        crystal_batch.set_mol_attrs(mol_batch.clone())
        delattr(crystal_batch, 'device')

        blank_batch_properties = {
            'aunit_handedness': z_ones1,
            'nonstandard_symmetry': ~trues1,
            'cell_lengths': ones3,
            'cell_angles': ones3,
            'aunit_centroid': z_ones3,
            'aunit_orientation': z_ones3,
            'lj': zeros1,
            'scaled_lj': zeros1,
            'reduction_en': zeros1,
            'T_fc': eye3,
            'T_cf': eye3,
            'cell_volume': zeros1,
            'packing_coeff': zeros1,
            'density': zeros1,
            'z_prime': ones1,
            'is_well_defined': trues1,
        }

        crystal_batch.set_mol_attrs(mol_batch.clone())
        slice_dict = torch.arange(0, crystal_batch.num_graphs + 1, 1, device='cpu')
        inc_dict = torch.zeros(crystal_batch.num_graphs, dtype=torch.long, device='cpu')
        for key in blank_batch_properties:
            crystal_batch.add_graph_attr(blank_batch_properties[key], key, slice_dict, inc_dict)

        crystal_batch.reset_sg_info(sgs)
        crystal_batch.add_graph_attr(mol_batch.z_prime, 'z_prime', slice_dict, inc_dict)

        return crystal_batch

    def sample(self,
               batch_size,
               reasonable_only: bool = False,
               target_packing_coeff: Optional[float] = None
               ):
        """
        Return random crystal sample
        note this is NOT weighted by energy
        """
        assert False, "not implemented"
        # with torch.no_grad():
        #     crystal_batch = self.init_blank_crystal_batch(batch_size)
        #     if not reasonable_only:
        #         crystal_batch.sample_random_reduced_crystal_parameters(target_packing_coeff=target_packing_coeff)
        #
        #     else:  # higher quality crystals, but expensive
        #         crystal_batch.sample_reasonable_random_parameters(
        #             tolerance=3,
        #             max_attempts=50,
        #             target_packing_coeff=target_packing_coeff,
        #             sample_niggli=True
        #         )
        #
        #     return crystal_batch.zp1_std_cell_parameters()

    def condition_samples(self,
                          mol_batch,
                          temperature: torch.tensor = None,
                          sg_inds: torch.tensor = None,
                          z_primes: torch.tensor = None,
                          repeats: int = 1,
                          ):
        """
        mol_batch is assumed to already be tiled into `repeats`-sized groups of
        identical molecules (x-repeated-K-times layout, as produced by
        CrystalBuffer.loader(..., repeats=repeats)). Conditions are sampled once
        per group and broadcast across the group via repeat_interleave, so every
        trajectory drawn for a given molecule shares the same condition.

        Also computes and attaches, as plain attributes on `mol_batch`
        (matching the existing z_prime/sg_ind convention rather than
        add_graph_attr), two immutable per-sample fields:
          - `conditions`: the realized float condition vector (detached)
          - `condition_id`: a mixed-radix combination of mol_id (identifier
            -> dense integer registry spanning mol_dataset AND prior_dataset,
            built once in train.py's init_identifiers()) and dense-local
            SG/Z' index, used only to key ConditionLogZTracker
        Both ride along automatically into any buffer this batch is later
        added to, since CrystalBuffer/AnchorBuffer.add carries the whole
        resident Batch through generically -- no buffer.py changes needed.

        When vector_conditioning is on, toy energy functions read their
        condition vector directly off the batch too: molecules_path entries
        carry a `c` attribute (and optionally `width`), which gets appended
        into the condition tensor here and read again in
        analyze_crystal_batch. This is deliberately independent of
        molecule_conditioning: that flag routes the condition through
        VectorMoleculeGraphModel (a GNN over the actual molecule graph, for
        physical runs where "the condition is the graph itself");
        vector_conditioning instead keeps conditions_type='vector' (a plain
        scalarMLP over the condition tensor -- see models/gfn.py's
        init_conditioner) since toy `c` vectors aren't tied to any real
        molecular graph and running the GNN over blank/dummy scaffolding
        would be wasted machinery.
        """
        num_groups = mol_batch.num_graphs // repeats

        conds = []  # feedback of zp information is broken
        if self.temperature_conditioning:
            """
            sample temp range, or a fixed temp, or an override temp
            """
            if temperature is None and self.untagged_temperature is not None:
                temperature = torch.full((mol_batch.num_graphs,), float(self.untagged_temperature))
            if temperature is not None:
                log_T_tensor = torch.log10(torch.as_tensor(temperature, dtype=torch.float32))
            else:
                # Uniform samples in [0, 1]
                u = torch.rand(num_groups, dtype=torch.float32)
                # Transform to [log_low, log_high]
                log_T_tensor = self.log_temperature_range[0] + u * (
                            self.log_temperature_range[1] - self.log_temperature_range[0])
                log_T_tensor = log_T_tensor.repeat_interleave(repeats)

            # [n, 1], as the untagged branch below: the reward divides [n, 1] energies by 10 ** log_T, and a flat [n]
            # tensor would broadcast against them
            log_T_tensor = log_T_tensor.to(mol_batch.device).reshape(-1, 1)
            conds.append(log_T_tensor)
        else:
            log_T_tensor = torch.log10(
                torch.ones((mol_batch.num_graphs, 1), device=mol_batch.device) * self.temperature)

        if sg_inds is not None:
            sg_to_sample = sg_inds.clone()
        else:
            sg_to_sample = torch.tensor(
                np.random.choice(self.space_groups, num_groups, replace=True)
            ).repeat_interleave(repeats).to(mol_batch.device)

        if z_primes is not None:
            zp_to_sample = z_primes.clone()
        else:
            zp_to_sample = torch.tensor(
                np.random.choice(self.z_primes, num_groups, replace=True)
            ).repeat_interleave(repeats).to(mol_batch.device)

        if self.sg_conditioning:
            conds.append(torch.stack([self.SG_FEATURE_TENSOR[sg]
                                      for sg in sg_to_sample]).to(mol_batch.device)
                         )

        if self.zp_conditioning:
            conds.append(zp_to_sample.clone()[:, None].float())

        if self.vector_conditioning:
            if not hasattr(mol_batch, 'c'):
                raise RuntimeError(
                    "vector_conditioning is enabled but mol_batch has no `c` attribute -- "
                    "molecules_path/prior_path entries weren't built with `c` set (see "
                    "data_processing/generate_toy_prior.py)."
                )
            conds.append(mol_batch.c.to(mol_batch.device))

        if self.embedding_conditioning:
            if not hasattr(mol_batch, 'embedding') or mol_batch.embedding is None:
                raise RuntimeError(
                    "embedding_conditioning is enabled but mol_batch has no `embedding` "
                    "attribute -- molecules_path/prior_path entries weren't built with one "
                    "(see build_qm9_conditions.py).")
            # stored [n_graphs, 3, bottleneck] (equivariant, kept in that shape so a future
            # augmentation can rotate it with the molecule); the conditioner takes a flat
            # vector, and flattening is well defined ONLY because the molecule frame is
            # pinned -- build_qm9_conditions.py makes the file a fixed point of the
            # trainer's own orient_molecule(mode='std') for exactly this reason
            emb = mol_batch.embedding.to(mol_batch.device)
            emb = emb.reshape(mol_batch.num_graphs, -1)
            if emb.shape[-1] != self.embedding_conditioning_dim:
                raise RuntimeError(
                    f"embedding width {emb.shape[-1]} != embedding_conditioning_dim "
                    f"{self.embedding_conditioning_dim}; the conditioner was built for a "
                    f"different encoder than the one that baked this file")
            conds.append(emb)

        mol_batch.z_prime = zp_to_sample
        mol_batch.reset_sg_info(sg_to_sample)

        conds = [c if c.dim() > 1 else c[:, None] for c in conds]
        if len(conds) == 0:
            condition = torch.zeros((mol_batch.num_graphs, 1), device=mol_batch.device)
        else:
            condition = torch.cat(conds, dim=-1)

        mol_id = getattr(mol_batch, 'mol_id', None)
        if mol_id is None:
            # a batch whose dataset had no .identifier field to register (e.g. an
            # older/synthetic prior file that predates init_identifiers()) has no
            # molecule identity of its own -- collapse onto molecule index 0
            # rather than erroring, so condition_id there only resolves SG/Z'.
            mol_id = torch.zeros(mol_batch.num_graphs, dtype=torch.long, device=mol_batch.device)
        else:
            mol_id = mol_id.to(mol_batch.device)

        sg_local = self.sg_to_local.to(mol_batch.device)[sg_to_sample]
        zp_local = self.zp_to_local.to(mol_batch.device)[zp_to_sample]
        condition_id = (mol_id * (self.n_sg * self.n_zp) +
                        sg_local * self.n_zp +
                        zp_local)

        mol_batch.conditions = condition.detach()
        mol_batch.condition_id = condition_id

        # sg_to_sample / zp_to_sample used to ride along here and were unpacked but never
        # read at any of the 11 call sites -- they are already on the batch as
        # `sg_ind` / `z_prime`, which is where callers that want them get them. Dropping
        # them also removes the last crystal-shaped members of this signature, so a
        # non-crystal energy_function can implement it without padding.
        return (mol_batch,
                log_T_tensor.flatten(),
                condition,
                condition_id,
                )


def generate_modes(K=20, D=12, rho=4.0, delta=3.0, seed=42):
    np.random.seed(seed)
    mus = []

    def is_well_separated(new_mu, mus, delta):
        if len(mus) == 0:
            return True
        dists = np.linalg.norm(np.array(mus) - new_mu, axis=1)
        return np.all(dists >= delta)

    while len(mus) < K:
        mu = np.random.randn(D)
        mu = rho * mu / np.linalg.norm(mu)
        if is_well_separated(mu, mus, delta):
            mus.append(mu)

    return np.stack(mus)  # shape (K, D)


def clean_batch(batch):
    # Detach all tensors and move them to CPU in-place
    keys = set()
    if hasattr(batch, 'keys'):
        keys.update(batch.keys())  # standard PyG data attributes

    # Also grab any extra custom tensor attributes (e.g. ellipsoid_overlap)
    for k in batch.__dict__:
        val = getattr(batch, k)
        if torch.is_tensor(val) or (isinstance(val, list) and all(torch.is_tensor(v) for v in val)):
            keys.add(k)

    for key in keys:
        try:
            val = getattr(batch, key)
            if torch.is_tensor(val):
                setattr(batch, key, val.detach().cpu())
            elif isinstance(val, list) and all(torch.is_tensor(v) for v in val):
                setattr(batch, key, [v.detach().cpu() for v in val])
        except Exception:
            continue  # ignore protected or bad attrs
    del batch.asym_unit_dict
    return batch
