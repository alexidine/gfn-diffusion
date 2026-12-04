"""A normalizing flow (NF) as a train.py policy -- here the exact-density autoregressive spline flow -- a one-step sampler with the interface of models/gfn.py::GFN.

A trajectory is one step, s0 -> x. Forward, x is drawn from q(x | c) and log P_F = log q(x | c), exact; backward, the
path x -> s0 is deterministic, log P_B = 0. log_flow[:, 0] is the level head log Z(c); there is no per-step flow. With
these, the trainer's losses (gflownet_losses.py) read a length-1 trajectory and need no change, and the trainer's
loop, stage protocol, buffers, clipping, LR control, evaluation and checkpointing run as they do for the SDE policy.
Plan: docs/design/flow_policy_port.md.

The geometry -- the wrapped (angular) rows, the dead rows and the values they are pinned at -- is read off a GFN built
from the same config, so it is the SDE policy's own. The flow itself is models/spline_flow.py's ConditionalLatentFlow
(conditional runs) or LatentFlow (unconditional), built from the `nf` settings dict (NF_DEFAULTS; mk_dev's model.nf).

Parameter groups, under the names the trainer's optimizers read: forward_policy = the flow's blocks;
conditions_embedding_model = what reads the condition (the context network, and the atom encoder in molecule mode);
flow_model = the level head; t_model, s_model and backward_policy are empty (a one-step flow has no time or state
embedding and a fixed P_B).

The pathwise draw and the score: pathwise_draw() hands a row (a fresh draw, or a stored row) carrying the derivative of
the reparameterised draw through its base point (ConditionalLatentFlow.implicit_draw), with d log q / d x at fixed
parameters, for the pathwise reverse-KL term (gflownet_losses.py::pathwise_term); score() is d log q / d x with the graph kept, for score matching
(both standard frame only).

Not supported (raise): a gradient through the trajectory's states (detach_traj False, path_grad_last_k > 0), replay-
tail re-propagation (resample_last_k, implied_noise_last_k), state forces and features, exploration noise.
"""
import contextlib

import torch
import torch.nn as nn

from models.architectures import LearnableScalar
from models.spline_flow import CANONICAL_FRAMES, ConditionalLatentFlow, LatentFlow

# the flow's settings: inn_modeller.py's flags of the same names, with its defaults, so model.kind nf reproduces
# its flow. 'auto' / None are resolved per route as it resolves them (resolve_flow_settings)
NF_DEFAULTS = dict(
    conditioner='transformer',      # 'transformer' (causal transformer) or 'made'
    n_blocks=1, n_bins=32, bound=5.0,
    hidden=512, hidden_layers=2,    # the MADE conditioner's width and depth
    tf_width=256, tf_layers=4, tf_heads=8, tf_norm='layer', tf_fp32=False,
    context_dim=128, context_hidden=512,
    atom_tokens=False,              # False; True (AtomEncoder: xyz in the node input, cross-attended tokens); 'split'
                                    # (SplitAtomEncoder: invariant trunk s for the level head, point head p, tokens
                                    # cross-attended); 'split_pooled' (the same, pooled s and p only, no cross-attention);
                                    # 'scalars' (the molecule route with no atom encoder: the context and the level head
                                    # read only mol_scalars, when set, and the condition columns; prefix rows still read
                                    # the molecule's radius)
    atom_node_dim=128, atom_convs=3, atom_cutoff=10.0, atom_radial=32,
    atom_point_convs=None,          # the split encoder's point-stream message-passing rounds; None = atom_convs, 0 = a
                                    # per-atom MLP
    atom_chirality=True,            # the split encoder's invariant trunk also reads CHIRAL_CHANNELS learned per-atom
                                    # pseudoscalars (models/spline_flow.py::ChiralChannels), so the level head and the
                                    # context tell a molecule from its mirror image (owner, 2026-11-04: on by default).
                                    # Read by the split encoder only: the xyz encoder reads coordinates already, and a
                                    # policy without atom tokens has no molecule encoder
    min_bin_height='auto', min_bin_height_rows='all',
    tied_derivatives=None, tied_factor=None,
    bounded_rows='auto',            # 'auto', 'none'/None, 'linear' (every live unwrapped row on the closed [-1, 1]), or rows '0,3'
    block_orders='auto',            # 'auto' (one-block unconditional: 'id', the chart's own order, cell first; else
                                    # the alternating orders), 'none'/None, or one order per block: 'id', 'rev' or rows
    fold_half_rows=None,            # rows '7,8' whose distribution repeats every half period
    mix_k=0,                        # > 0: a mixture-of-logistics block of k components (unconditional)
    row_tokens='plain',             # 'plain' (each row its value only); 'typed' (crystal_fd's chart rows as typed tokens
                                    # with their physical values and allowed ranges, models/fd_row_describer.py; read
                                    # by every block in the chart's own order, each from its own input rows; blocks
                                    # in other orders plain); 'prefix' (typed, and each row also reads the prefix physics of the blocks
                                    # completed before it: packing, interplanar spacings, symmetry-image distances)
    mol_scalars=False,              # True (molecule route): the level head and the context also read the molecule's
                                    # log volume, log radius and log principal extents (MOL_SCALARS)
    sym_ops='none',                 # 'none'; 'pooled' (molecule route): the level head and the context also read e_g of
                                    # the row's space group from its symmetry operations (models/sym_ops.py);
                                    # 'tokens': pooled, and each operation is also a token of the cross-attention
                                    # memory beside the atom tokens (needs atom_tokens split or True)
    sym_ops_init=None,              # with sym_ops pooled: a models/sym_ops.py save_encoder file, whose pretrained encoder
                                    # e_g starts from (width and hidden from the file); None = a new one, SYM_OPS_SHAPE
)
# settings built after mk_dev's nf block was last edited (mk_dev is owner-edited): accepted and defaulted like
# NF_DEFAULTS, absent from mk_dev until the owner adds them, then moved into NF_DEFAULTS (tests/models/test_nf_policy.py
# pins both halves)
NF_PENDING_DEFAULTS = dict(
    tf_mlp_ratio=4,                 # each transformer layer's MLP is tf_width -> tf_mlp_ratio x tf_width -> tf_width
    level_hidden=256,               # the level head's (log Z(c)) residual MLP width (conditional route)
    cond_bottleneck=0,              # > 0 (molecule route with an atom encoder): each pooled molecule vector is projected
                                    # to this width and bounded by tanh before the context and the level head read it
    cond_noise=0.0,                 # with cond_bottleneck: N(0, cond_noise^2) added to it per row in training mode (at
                                    # most cond_bottleneck x 1/2 log(1 + 1/cond_noise^2) nats of the molecule per vector)
    rotate_frames=False,            # True (molecule route with an atom encoder, FD chart, no K-cut group): every training-
                                    # mode step presents each row's molecule in a fresh random frame R0 (uniform on
                                    # SO(3)): the encoder reads the atoms rotated by R0 (the quaternion rides in the
                                    # condition) and the flow models the orientation rows re-expressed for that frame
                                    # (R -> R R0^T, energies/fd_coordinates.py::rotate_orientation); states, log q and
                                    # everything outside the step stay in the standard frame (log q carries the map's
                                    # Haar Jacobian). Eval mode (readouts, eval draws) presents the standard frame
    mirror_frames=False,            # True (as rotate_frames: molecule route with an atom encoder, FD chart; groups with
                                    # a measured map, energies/fd_coordinates.py::MIRROR_MAPS): a training-mode step's
                                    # frame is improper with probability 1/2: the molecule is reflected, X -> diag(-1,
                                    # 1, 1) X, before its frame rotation (identity unless rotate_frames), the encoder
                                    # reads the reflected atoms (the parity rides in the condition after the quaternion)
                                    # and the flow models the row's mirror image (fd_coordinates.py::mirror_state, then
                                    # the rotation); same condition, same log Z(c). Eval mode presents the standard
                                    # frame; train.py::Modeller.density_readouts logs <set>_mirror_shift
    canonical_frame='none',         # 'inertial' / 'learned' (molecule route, atom_tokens 'split' or 'split_pooled', FD
                                    # chart, no K-cut group): the split encoder computes a proper frame F from the atoms it
                                    # is shown (heavy-atom principal axes, signed toward the farthest heavy atom;
                                    # 'learned' adds weighted displacement vectors from the invariant trunk, starting at
                                    # the inertial frame), its point stream reads the atoms in that frame, and the flow
                                    # models the orientation rows re-expressed for it (R -> R F, Haar log-Jacobian); the
                                    # presented frame then cancels, so rotate_frames leaves log q unchanged
                                    # (models/spline_flow.py::ConditionalLatentFlow.set_row_frame). 'none' = off
    orient_loss_weight=1.0,         # the MLE term (bwd/replay `mle`) per row is -(log q(x_C | c) + w log q(x_O | x_C, c))
                                    # with w this: x_O the FD orientation rows (energies/fd_coordinates.py::frame_rows),
                                    # x_C every other row. 1 = -log q. bwd/mle still logs -log q, bwd/mle_orient
                                    # -log q(x_O | x_C, c). Needs a conditional policy on the FD chart with every
                                    # block in the chart's own order (n_blocks 1, or block_orders id,id,...)
    orient_grad_balance='off',      # 'norm' / 'pcgrad' (same route): an MLE step's gradient is rho g_O/|g_O| + g_C/|g_C|,
                                    # g_O and g_C the gradients of the batch-mean -log q(x_O | x_C, c) and
                                    # -log q(x_C | c) on every parameter; 'pcgrad' first removes from each unit gradient
                                    # its component along the other when they conflict (cos < 0)
                                    # (gflownet_losses.py::combine_block_grads; train.py::Modeller.step_loss)
    orient_grad_rho=1.0,            # rho above
    fourier_k=0,                    # > 0 (transformer conditioner): the conditioner also reads sin and cos of
                                    # 2^j pi x, j = 1..fourier_k, of every row (energies/prior_flow.py::_Block.add_fourier),
                                    # their value-projection rows starting at zero; a weights-only warm start from a
                                    # checkpoint with fewer takes this run's value and those rows at zero
                                    # (checkpointing.py::Checkpointer._grown_feature_state)
    fourier_init='zero',            # the added value-projection rows of a fresh build: 'zero' (the conditioner starts as
                                    # the one without them) or 'normal' (N(0, 1/2), the raw rows' initialisation)
)
ROW_TOKENS = ('plain', 'typed', 'prefix')
CHIRAL_CHANNELS = 8
#: sym_ops: 'pooled' and 'tokens' are built; 'tokens_dynamic' (op tokens in the cross-attention memory, static or
#: refreshed per completed block; docs/design/conditional_ar_architecture.md §5.2) are designed and not built
SYM_OPS = ('none', 'pooled', 'tokens', 'tokens_dynamic')
#: (e_g width, hidden width) of a new e_g encoder: models/sym_ops.py::pretrain's defaults, so a fresh and a pretrained
#: encoder have one shape
SYM_OPS_SHAPE = (64, 256)
#: the molecule scalars of nf mol_scalars: log MolData.mol_volume, log MolData.radius, and the log square roots of the
#: heavy-atom gyration tensor's eigenvalues, largest first (invariant to rotation and reflection)
MOL_SCALARS = ('log_volume', 'log_radius', 'log_extent_1', 'log_extent_2', 'log_extent_3')
NF_ALL_DEFAULTS = {**NF_DEFAULTS, **NF_PENDING_DEFAULTS}
ATOM_TOKEN_MODES = (False, True, 'split', 'split_pooled', 'scalars')
# as inn_modeller.py::UNCONDITIONAL_DEFAULTS and ::Z1_ORDER: the unconditional route's defaults for the 'auto' settings
UNCONDITIONAL_DEFAULTS = dict(bounded_rows='linear', min_bin_height=1e-7, tied_derivatives=True, tied_factor=2.0)
Z1_ORDER = '8.11.10.9.7.6.5.4.3.2.1.0'   # pose first (centroid z, orientation, centroid y, x, then the cell)


def resolve_flow_settings(s: dict, conditional: bool, live_rows=None) -> dict:
    """An unset setting takes UNCONDITIONAL_DEFAULTS on both routes (owner, 2026-11-03: the conditional spline is the
    unconditional one unless there is a reason; inn_modeller.py::resolve_auto_options still leaves them off on its
    conditional route); block_orders 'auto' is 'id' (the chart's own row order, cell block first) on an unconditional
    one-block flow, else the alternating orders, whose first block is also the stored order. Z1_ORDER, the pose-first
    order inn_modeller.py's 'auto' still gives the Z' = 1 latent, is taken only when named. live_rows is not read."""
    s = dict(s)
    for key in ('bounded_rows', 'min_bin_height', 'block_orders'):
        if s[key] == 'none':
            s[key] = None
    if s['bounded_rows'] == 'auto':   # both flows: every row the policy writes lies in [-1, 1] (latent and FD chart)
        s['bounded_rows'] = UNCONDITIONAL_DEFAULTS['bounded_rows']
    if s['min_bin_height'] == 'auto':
        s['min_bin_height'] = UNCONDITIONAL_DEFAULTS['min_bin_height']
    if s['tied_derivatives'] is None:
        s['tied_derivatives'] = UNCONDITIONAL_DEFAULTS['tied_derivatives']
    if s['tied_factor'] is None:
        s['tied_factor'] = 2.0
    if s['block_orders'] == 'auto':   # the chart's own order: the cell block first (owner, 2026-11-04)
        s['block_orders'] = 'id' if not conditional and int(s['n_blocks']) == 1 else None
    if s['sym_ops'] in (None, False, 0, 'off'):   # YAML reads a bare `off` as false
        s['sym_ops'] = 'none'
    return s


# settings that set the flow's arithmetic precision and no parameter: a resume takes them from the run's config
# (checkpointing.py::Checkpointer._gfn_config_from)
PRECISION_ONLY_KEYS = ('tf_fp32',)
# settings that change what a training step presents (the molecule in a random frame) and no parameter's shape: a
# weights-only warm start takes them from the run's config; the condition scaler (c_mu, c_sd), which spans the frame
# columns, is re-laid for them on load (checkpointing.py::Checkpointer._reframed_state)
FRAME_ONLY_KEYS = ('rotate_frames', 'mirror_frames')
# settings that shape the MLE term's gradient and no parameter: a resume and a weights-only warm start both take them
# from the run's config (checkpointing.py::Checkpointer._gfn_config_from)
LOSS_ONLY_KEYS = ('orient_loss_weight', 'orient_grad_balance', 'orient_grad_rho')
# settings that ADD conditioner inputs whose weights start at zero: a weights-only warm start takes them from the run's
# config and pads the checkpoint's weights for them (checkpointing.py::Checkpointer._grown_feature_state); a full resume
# still compares them
GROWN_FEATURE_KEYS = ('fourier_k', 'fourier_init')
# the parser lives with the loader's rule (no torch): config_invariants.py::nf_orient_split_is_well_formed
from config_invariants import orient_split_active, orient_split_problems  # noqa: E402


def resolve_policy_entry(policy, gfn_config: dict):
    """A gfn_config's `policy` entry with its nf settings as NFPolicy resolves them: NF_DEFAULTS under the entry's
    settings, then resolve_flow_settings on gfn_config's route (conditional) and live rows (range(dim) less
    dead_latent_rows, none when hold_dead_latent_rows is false, as models/gfn.py::GFN reads them). None and an SDE
    entry are returned as given. Resolving a resolved entry returns it unchanged."""
    if policy is None or policy.get('kind', 'sde') != 'nf':
        return policy
    held = gfn_config.get('hold_dead_latent_rows', True)
    dead = {int(r) for r in (gfn_config.get('dead_latent_rows') or ())} if held else set()
    live = [i for i in range(int(gfn_config['dim'])) if i not in dead]
    nf = resolve_flow_settings({**NF_ALL_DEFAULTS, **dict(policy.get('nf') or {})}, bool(gfn_config.get('conditional')),
                               live)
    return {**policy, 'nf': nf}


def build_policy(gfn_config: dict):
    """The policy a gfn_config describes: models/gfn.py::GFN unless the config carries a `policy` entry whose kind is
    'nf' (train.py writes that entry only for a non-SDE policy, so an SDE gfn_config, its checkpoints and problem
    hashes are unchanged)."""
    cfg = dict(gfn_config)
    pol = cfg.pop('policy', None)
    kind = 'sde' if pol is None else pol.get('kind', 'sde')
    if kind == 'sde':
        from models.gfn import GFN
        return GFN(**cfg)
    if kind == 'nf':
        return NFPolicy(cfg, dict(pol.get('nf') or {}), seed=int(pol.get('seed', 0)),
                        fd_space_group=pol.get('fd_space_group'), fd_space_groups=pol.get('fd_space_groups'),
                        fd_group_in_condition=bool(pol.get('fd_group_in_condition', False)))
    raise ValueError(f"model kind {kind!r}: 'sde' or 'nf'")


def _mol_scalars(mol_batch, z, pos, counts):
    """[n, len(MOL_SCALARS)] float32 molecule scalars (MOL_SCALARS) of the n molecules of an atom table (z [n, a],
    pos [n, a, 3], counts [n]) whose MolData fields are on mol_batch."""
    vol, rad = getattr(mol_batch, 'mol_volume', None), getattr(mol_batch, 'radius', None)
    if vol is None or rad is None:
        raise ValueError("flow mol_scalars need each molecule's mol_volume and radius (MolData) on mol_batch")
    n, a = z.shape
    real = torch.arange(a, device=z.device)[None, :] < counts[:, None]
    heavy = real & (z > 1)
    heavy = torch.where(heavy.any(1, keepdim=True), heavy, real)   # a molecule of hydrogens only: every atom
    w = heavy.to(pos.dtype)[..., None]
    mu = (pos * w).sum(1) / w.sum(1)
    d = (pos - mu[:, None]) * w
    gyr = d.transpose(1, 2) @ d / w.sum(1)[..., None]
    ext = 0.5 * torch.log(torch.linalg.eigvalsh(gyr.double()).flip(-1).clamp_min(1e-6)).to(pos.dtype)
    v = torch.as_tensor(vol).reshape(-1).to(pos)
    r = torch.as_tensor(rad).reshape(-1).to(pos)
    return torch.cat([torch.log(v)[:, None], torch.log(r)[:, None], ext], -1).float()


class _Empty(nn.Module):
    """A parameter group with nothing in it (t_model, s_model, backward_policy of a one-step flow)."""

    def forward(self, *args, **kwargs):
        raise RuntimeError("a one-step flow policy has no time model, state model or backward policy")


class _LevelHead(nn.Module):
    """log Z(c) from the condition features get_condition_embedding returns (the head models/gfn.py calls flow_model:
    it reads a detached copy, so its regression trains the head alone)."""

    def __init__(self, sampler):
        super().__init__()
        self.head = sampler.flow.level

    def forward(self, condition_embedding):
        return self.head(condition_embedding.detach()).squeeze(-1)


class NFPolicy(nn.Module):
    GAUSS_PARAM_KEYS = ('means_f', 'logvars_f', 'diag_logvars_f', 'rho_f', 'means_b', 'logvars_b')

    @torch.no_grad()
    def shift_level(self, delta: float):
        """Add delta to log Z(c) for every condition: the conditional level head's output bias (its last layer is
        linear, so the shift is exact), or the unconditional scalar. train.py::Modeller.bootstrap_z_offset."""
        if self.conditional:
            self.sampler.flow.level.out[-1].bias.add_(float(delta))
        else:
            self.flow_model.scalar.add_(float(delta))

    def __init__(self, gfn_config: dict, flow: dict, seed: int = 0, fd_space_group=None, fd_space_groups=None,
                 fd_group_in_condition: bool = False):
        """fd_space_group: the one space group of an FD run (typed rows describe its chart). fd_space_groups: the
        space groups of a mixed-group FD run (two or more), whose state is energies/fd_coordinates.py::FDSlotLayout's
        slots: each row's pad slots are pinned at 0 with no density (spline_flow.py::_ContextFlow.set_row_live, from
        mol_batch.sg_ind) and typed rows describe each row's own group (models/fd_slot_describer.py). The policy must
        read each row's group, since a shared slot means different coordinates in different groups: flow sym_ops
        pooled, or fd_group_in_condition (the condition vector carries it: sg_conditioning). Typed rows alone do not
        (groups of one chart family share their row names)."""
        super().__init__()
        from models.gfn import GFN
        unknown = set(flow) - set(NF_ALL_DEFAULTS)
        if unknown:
            raise KeyError(f"unknown nf settings {sorted(unknown)}; known: {sorted(NF_ALL_DEFAULTS)}")
        s = {**NF_ALL_DEFAULTS, **flow}
        probe = GFN(**gfn_config)   # geometry only
        self.device = probe.device
        self.dim = int(probe.dim)
        self.conditional = bool(probe.conditional)
        self.conditions_type = probe.conditions_type
        self.conditions_dim = int(gfn_config.get('conditions_dim') or 0)   # GFN keeps it in its conditioner only
        self.register_buffer('ang_mask', probe.ang_mask.clone())
        self.ang_dim = int(probe.ang_dim)
        self.register_buffer('ang_idx', probe.ang_idx.clone())
        self.dead_rows = tuple(probe.dead_rows)
        self.register_buffer('dead_idx', probe.dead_idx.clone())
        self.register_buffer('live_idx', probe.live_idx.clone())
        self.live_dim = int(probe.live_dim)
        self.register_buffer('_dead_values', probe._dead_values.clone(), persistent=False)
        del probe
        s = resolve_flow_settings(s, self.conditional, self.live_idx.tolist())
        self.settings = s
        bad = orient_split_problems(s)
        if bad:
            raise ValueError('; '.join(bad))
        self.orient_cols = None   # orientation split: the flow positions of the FD orientation rows
        if s['atom_tokens'] not in ATOM_TOKEN_MODES:
            raise ValueError(f"flow atom_tokens {s['atom_tokens']!r}: one of {ATOM_TOKEN_MODES}")
        if s['atom_tokens'] and not (self.conditional and self.conditions_type == 'molecule'):
            raise ValueError("flow atom_tokens reads the molecule from mol_batch: it needs molecule conditioning")
        describer = None
        self.fd_slots = None
        self.orientation_rows = None   # rotate_frames: the FD orientation rows (theta, phi, r) a frame re-expresses
        self.mirror_maps = None        # mirror_frames: fd_coordinates.py::mirror_rows of the run's groups
        self._one_group = None         # mirror_frames on a one-group FD state: that group
        self._frame_groups = None      # mirror_frames on a mixed-group state: the last _context call's row groups
        if fd_space_groups is not None and len(set(int(g) for g in fd_space_groups)) > 1:
            from energies.fd_coordinates import FDSlotLayout
            self.fd_slots = FDSlotLayout(fd_space_groups)
            if self.fd_slots.dim != self.dim or self.dead_rows:
                raise ValueError(f"fd_space_groups {list(self.fd_slots.groups)}: the slot layout has "
                                 f"{self.fd_slots.dim} rows, the policy {self.dim} ({len(self.dead_rows)} dead)")
            if not (self.conditional and s['atom_tokens']):
                raise NotImplementedError("a mixed-group FD state needs a conditional policy on the molecule route "
                                          "(atom_tokens): each row's space group is read from mol_batch")
            if s['sym_ops'] in (None, False, 0, 'off', 'none') and not fd_group_in_condition:
                raise ValueError(f"fd_space_groups {list(self.fd_slots.groups)}: the policy must read each row's "
                                 f"space group (flow sym_ops pooled, or a space-group condition column: "
                                 f"sg_conditioning); without it the flow learns one blend over the groups")
        if s['row_tokens'] not in ROW_TOKENS:
            raise ValueError(f"flow row_tokens {s['row_tokens']!r}: one of {ROW_TOKENS}")
        if s['sym_ops'] not in SYM_OPS:
            raise ValueError(f"flow sym_ops {s['sym_ops']!r}: one of {SYM_OPS}")
        if s['sym_ops'] == 'tokens_dynamic':
            raise NotImplementedError(f"flow sym_ops {s['sym_ops']!r}: per-block op tokens are designed (docs/design/"
                                      f"conditional_ar_architecture.md §5.2) and not built; 'pooled' and 'tokens' "
                                      f"are")
        e_g = s['sym_ops'] in ('pooled', 'tokens')
        if s['row_tokens'] != 'plain' and self.fd_slots is not None:
            from models.fd_slot_describer import SlotRowDescriber
            describer = SlotRowDescriber(self.fd_slots, prefix=s['row_tokens'] == 'prefix')
        elif s['row_tokens'] != 'plain':
            # the policy entry names the chart's space group (train.py::Modeller._build_gfn_config on crystal_fd)
            if fd_space_group is None:
                raise ValueError(f"flow row_tokens {s['row_tokens']!r} describes crystal_fd's chart rows: it "
                                 f"needs energy_config.crystal_coordinates fd")
            if self.conditional and not s['atom_tokens']:
                raise NotImplementedError(f"flow row_tokens {s['row_tokens']!r} on a conditional policy needs the "
                                          f"molecule route (atom_tokens): the vector route carries no molecule radius")
            from models.fd_row_describer import FDRowDescriber
            describer = FDRowDescriber(int(fd_space_group), prefix=s['row_tokens'] == 'prefix')
            if describer.dim != self.dim or self.dead_rows:
                raise ValueError(f"flow row_tokens: sg {int(fd_space_group)}'s chart has {describer.dim} rows, the "
                                 f"policy {self.dim} ({len(self.dead_rows)} dead)")

        wrap_mask = self.ang_mask.cpu().tolist()
        transformer = ((s['tf_width'], s['tf_layers'], s['tf_heads'], s['tf_norm'])
                       if s['conditioner'] == 'transformer' else None)
        shape = (s['n_blocks'], s['n_bins'], (s['hidden'],) * s['hidden_layers'], s['bound'])
        bounded = []
        if s['bounded_rows'] == 'linear':
            dead = set(int(r) for r in self.dead_rows)
            bounded = [i for i in range(self.dim) if i not in dead and not wrap_mask[i]]
        elif s['bounded_rows'] is not None:
            bounded = [int(r) for r in str(s['bounded_rows']).split(',')]
        orders = str(s['block_orders']).split(',') if s['block_orders'] is not None else None
        half_rows = [int(r) for r in str(s['fold_half_rows']).split(',')] if s['fold_half_rows'] else []
        if s['mix_k'] and s['tied_derivatives']:
            raise NotImplementedError("flow tied_derivatives with mix_k")
        if not self.conditional and (s['mol_scalars'] or s['sym_ops'] != 'none' or s['sym_ops_init']):
            raise ValueError("flow mol_scalars and sym_ops are read beside the condition's molecule: they need a "
                             "conditional policy on the molecule route")
        if self.conditional:
            if half_rows or s['mix_k']:
                raise NotImplementedError("flow fold_half_rows and mix_k are built for unconditional policies only "
                                          "(as inn_modeller.py)")
            if s['sym_ops_init'] and not e_g:
                raise ValueError("flow sym_ops_init loads e_g's encoder: it needs sym_ops pooled or tokens")
            if s['sym_ops'] == 'tokens' and s['atom_tokens'] in ('split_pooled', 'scalars'):
                raise ValueError(f"flow sym_ops tokens join the cross-attention memory: atom_tokens "
                                 f"{s['atom_tokens']} has none")
            sym_w, sym_h = SYM_OPS_SHAPE
            if s['sym_ops_init']:
                from models.sym_ops import encoder_shape
                sym_w, sym_h = encoder_shape(s['sym_ops_init'])
            atoms = (dict(node_dim=s['atom_node_dim'], convs=s['atom_convs'], cutoff=s['atom_cutoff'],
                          radial=s['atom_radial'],
                          encoder=('split' if str(s['atom_tokens']).startswith('split') else
                                   'none' if s['atom_tokens'] == 'scalars' else 'xyz'),
                          cross=s['atom_tokens'] not in ('split_pooled', 'scalars'),
                          mol_scalars=len(MOL_SCALARS) if s['mol_scalars'] else 0,
                          sym_ops=sym_w if e_g else 0, sym_hidden=sym_h, sym_tokens=s['sym_ops'] == 'tokens',
                          bottleneck=int(s['cond_bottleneck'] or 0), bottleneck_noise=float(s['cond_noise'] or 0.0))
                     if s['atom_tokens'] else None)
            if (s['cond_bottleneck'] or s['cond_noise']) and (atoms is None or atoms['encoder'] == 'none'):
                raise ValueError("flow cond_bottleneck and cond_noise squeeze the pooled molecule vectors: they need "
                                 "atom_tokens True, 'split' or 'split_pooled'")
            if float(s['cond_noise'] or 0.0) > 0 and not int(s['cond_bottleneck'] or 0):
                raise ValueError("flow cond_noise is added to the tanh-bounded bottleneck: it needs cond_bottleneck > 0 "
                                 "(unbounded vectors could outgrow any noise)")
            canon = s['canonical_frame']
            if canon not in CANONICAL_FRAMES:
                raise ValueError(f"flow canonical_frame {canon!r}: one of {CANONICAL_FRAMES}")
            if canon != 'none' and (atoms is None or atoms['encoder'] != 'split'):
                raise ValueError(f"flow canonical_frame {canon!r} is computed by the split encoder: it needs atom_tokens "
                                 f"'split' or 'split_pooled'")
            if atoms is not None and atoms['encoder'] == 'split':
                atoms['point_convs'] = s['atom_point_convs']
                atoms['chirality'] = CHIRAL_CHANNELS if s['atom_chirality'] else 0
                atoms['canonical'] = canon
            elif s['atom_point_convs'] is not None:
                raise ValueError("flow atom_point_convs sets the split encoder's point stream: it needs atom_tokens "
                                 "'split' or 'split_pooled'")
            if s['mol_scalars'] and atoms is None:
                raise ValueError("flow mol_scalars are read beside the molecule's atoms: they need atom_tokens")
            if e_g and atoms is None:
                raise ValueError("flow sym_ops are read beside the molecule's atoms: they need atom_tokens")
            if self.conditions_type == 'molecule' and atoms is None:
                raise NotImplementedError("molecule conditioning on the flow policy needs flow atom_tokens true")
            if self._framed:
                from energies.fd_coordinates import frame_rows, mirror_rows
                which = 'rotate_frames' if s['rotate_frames'] else 'mirror_frames'
                if atoms is None or atoms['encoder'] == 'none':
                    raise ValueError(f"flow {which} present the atoms an encoder reads in a frame: they need "
                                     f"atom_tokens True, 'split' or 'split_pooled'")
                groups = (self.fd_slots.groups if self.fd_slots is not None
                          else [fd_space_group] if fd_space_group is not None else None)
                if groups is None:
                    raise NotImplementedError(f"flow {which} re-express the FD chart's rows: they need "
                                              f"energy_config.crystal_coordinates fd")
                self.orientation_rows = frame_rows(groups)   # raises for the K-cut groups (6-9)
                if s['mirror_frames']:
                    self.mirror_maps = mirror_rows(groups)   # raises for a group without a measured map
                    self._one_group = None if self.fd_slots is not None else int(groups[0])
            # molecule mode: the row id, then the condition vector's columns (temperature, space group, Z')
            cond_dim = (1 + self._frame_cols + self.conditions_dim if atoms is not None
                        else self.conditions_dim)   # the row id (and the frame), then the columns
            self.sampler = ConditionalLatentFlow(self.dim, wrap_mask, self.dead_rows, cond_dim, s['context_dim'],
                                                 s['context_hidden'], *shape, seed=int(seed),
                                                 transformer=transformer, atoms=atoms, bounded_rows=bounded,
                                                 describer=describer, mlp_ratio=int(s['tf_mlp_ratio']),
                                                 level_hidden=int(s['level_hidden']),
                                                 frames=self._framed, mirror=bool(s['mirror_frames']),
                                                 block_orders=orders)
            if canon != 'none':
                from energies.fd_coordinates import frame_rows
                groups = (self.fd_slots.groups if self.fd_slots is not None
                          else [fd_space_group] if fd_space_group is not None else None)
                if groups is None:
                    raise NotImplementedError("flow canonical_frame re-expresses the FD chart's orientation rows: it "
                                              "needs energy_config.crystal_coordinates fd")
                if self.orientation_rows is None:
                    self.orientation_rows = frame_rows(groups)   # raises for the K-cut groups (6-9)
                self.sampler.set_row_frame(self.orientation_rows)
            if orient_split_active(s):
                from energies.fd_coordinates import frame_rows
                groups = (self.fd_slots.groups if self.fd_slots is not None
                          else [fd_space_group] if fd_space_group is not None else None)
                if groups is None:
                    raise NotImplementedError("flow orient_loss_weight / orient_grad_balance split the FD chart's "
                                              "orientation rows: they need energy_config.crystal_coordinates fd")
                live = self.live_idx.tolist()
                if any(o != list(range(len(live))) for o in self.sampler.flow.orders):
                    raise NotImplementedError("flow orient_loss_weight / orient_grad_balance: a row's log-derivative "
                                              "is its conditional only when every block is in the chart's own order "
                                              "(n_blocks 1, or block_orders id,id,...)")
                self.orient_cols = [live.index(r) for r in frame_rows(groups)]
                if self.orient_cols != list(range(len(live) - len(self.orient_cols), len(live))):
                    raise NotImplementedError(f"flow orientation split: the orientation rows {self.orient_cols} "
                                              f"must be the last rows of the chart's order")
            self.flow_model = _LevelHead(self.sampler)
            blocks = self.sampler.flow.blocks
            embed = nn.ModuleDict({'context': self.sampler.flow.context})
            if atoms is not None and atoms['encoder'] != 'none':
                embed['atom_encoder'] = self.sampler.flow.atom_encoder
            for name in ('bn_s', 'bn_p'):   # cond_bottleneck's projections train with the condition's encoders
                if hasattr(self.sampler.flow, name):
                    embed[name] = getattr(self.sampler.flow, name)
            if getattr(self.sampler.flow, 'n_sym', 0):   # e_g's encoder trains with the condition's other encoders
                embed['sym_encoder'] = self.sampler.flow.sym_encoder
                if s['sym_ops_init']:
                    from models.sym_ops import load_encoder_into
                    load_encoder_into(self.sampler.flow.sym_encoder, s['sym_ops_init'])
            self.conditions_embedding_model = embed
        else:
            if orient_split_active(s):
                raise NotImplementedError("flow orient_loss_weight / orient_grad_balance are built for the "
                                          "conditional route's flow (ConditionalLatentFlow.log_prob rows)")
            self.sampler = LatentFlow(self.dim, wrap_mask, self.dead_rows, *shape, seed=int(seed),
                                      transformer=transformer, block_orders=orders, half_rows=half_rows,
                                      bounded_rows=bounded, mix_k=int(s['mix_k']), describer=describer,
                                      mlp_ratio=int(s['tf_mlp_ratio']))
            self._mol_radius = self._mol_volume = None   # typed rows: the one molecule's, from the first batch
            self.flow_model = LearnableScalar(0.0)
            blocks = self.sampler.flow.blocks
            self.conditions_embedding_model = _Empty()
        self.forward_policy = blocks
        self.t_model, self.s_model, self.backward_policy = _Empty(), _Empty(), _Empty()

        if s['min_bin_height'] is not None:
            h0 = float(s['min_bin_height'])
            if not 0.0 < h0 < 1.0 / s['n_bins']:
                raise ValueError(f"flow min_bin_height {h0:g} must lie in (0, 1/n_bins)")
            for blk in blocks:
                rows = blk.unit_base_rows() if s['min_bin_height_rows'] == 'uniform' else torch.ones_like(blk.is_wrap)
                floor = torch.where(rows, torch.full_like(blk.bound, h0), torch.full_like(blk.bound, 1e-3))
                # a buffer, so it follows the policy's .to(device) (a plain attribute stayed on the CPU); not
                # persistent: it is rebuilt from the settings, so checkpoints are unchanged
                if 'min_height' in blk.__dict__:
                    delattr(blk, 'min_height')
                blk.register_buffer('min_height', floor, persistent=False)
        if s['tied_derivatives']:
            for blk in blocks:
                blk.tied = float(s['tied_factor'])
        if s['tf_fp32'] and transformer is not None:
            self.sampler.set_bf16(False)
        if int(s['fourier_k']):
            if transformer is None:
                raise ValueError("flow fourier_k needs the transformer conditioner (conditioner: transformer)")
            if s['fourier_init'] not in ('zero', 'normal'):
                raise ValueError(f"flow fourier_init {s['fourier_init']!r}: 'zero' or 'normal'")
            for blk in blocks:
                blk.add_fourier(int(s['fourier_k']))
                blk.made.grow_features(blk.feat_dim.tolist(), init=s['fourier_init'])

        # the trainer's switches and stashes, as GFN has them
        self.full_flow = False
        self.force_on = self.force_fwd_on = self.force_bwd_on = self.features_on = False
        self.pb_frozen = False
        self._pb_frozen = None
        self._stash_live_branches = False
        self._live_fwd = self._live_bwd = self._live_replay = None
        self._z_cal_embedding = None
        self._pathwise_grads = None  # {branch: pathwise_term's gradients}, written by the losses, read by step_loss
        self._split_orient = False   # mle_orient_split armed the next backward/replay step to score x_O apart
        self._orient_log_q = None    # that step's [n] log q(x_O | x_C, c) (take_orient_log_q)
        self._mle_parts = None       # (loss, L_C, L_O) of a balanced MLE step (get_gfn_backward_loss -> step_loss)
        self._force_stats = self._reward_grad_stats = self._path_grad_stats = self._replay_force_stats = None
        self.path_grad_scale_live = False
        self.traj_checkpoint, self.traj_checkpoint_modes = False, None   # runtime flags train.py sets on every build
        self.register_buffer('scalers_fitted', torch.tensor(False))   # persistent: a restored checkpoint keeps its own
        self._standard_frames = False   # standard_frames(): training mode presents the standard frame
        self.to(self.device)

    # -- data-dependent set-up the trainer calls once the prior is loaded ------------------------------------------

    @torch.no_grad()
    def fit_data_scalers(self, latents, conditions=None):
        """Standardise the flow's linear rows on the training latents [N, dim] and its condition input on the
        training condition vectors [M, conditions_dim]: the whole vector in vector mode, the columns beside the
        molecule in molecule mode."""
        self.sampler.flow.set_scaler(latents.to(self.device, torch.float32)[:, self.live_idx])
        # conditions_dim 0 (the molecule alone): condition_samples' one-column zero placeholder is no column, as
        # _context reads it
        if self.conditional and self.conditions_dim > 0 and conditions is not None and conditions.shape[-1] > 0:
            c = conditions.to(self.device, torch.float32)
            if self.settings['atom_tokens']:   # column 0 is the row id (and 1-4 the frame), never standardised
                c = torch.cat([torch.zeros_like(c[:, :1]).expand(-1, self._lead_columns()), c], -1)
            self.sampler.flow.set_condition_scaler(c)
        self.scalers_fitted.fill_(True)

    # -- the condition -------------------------------------------------------------------------------------------

    @property
    def _framed(self):
        """rotate_frames or mirror_frames: the condition carries each row's frame."""
        return bool(self.settings.get('rotate_frames')) or bool(self.settings.get('mirror_frames'))

    @contextlib.contextmanager
    def standard_frames(self):
        """Inside, a training-mode call presents the standard frame (_frames gives None), as eval mode does, and
        every other training-mode behaviour is kept. For the eval draws (train.py::Modeller.fwd_eval_sampling), which
        run in training mode: under rotate_frames / mirror_frames they would otherwise be drawn in random frames."""
        prev, self._standard_frames = self._standard_frames, True
        try:
            yield
        finally:
            self._standard_frames = prev

    @contextlib.contextmanager
    def clean_condition(self):
        """Inside, a training-mode call reads the condition without cond_noise. For every draw and readout that is not
        the MLE training loss: the forward draw encodes the condition twice (to sample x, then to score log q), which
        fresh noise would make two different conditions, and the evaluations run in training mode."""
        flow = self.sampler.flow
        prev, flow.condition_noise_off = getattr(flow, 'condition_noise_off', False), True
        try:
            yield
        finally:
            flow.condition_noise_off = prev

    @property
    def _frame_cols(self):
        """Condition columns after the row id that are its frame: the quaternion, then (mirror_frames) the parity."""
        return 4 * int(self._framed) + int(bool(self.settings.get('mirror_frames')))

    def _lead_columns(self):
        """Columns of the molecule-mode condition before the condition vector: the row id, and the frame."""
        return 1 + self._frame_cols

    def _frames(self, n):
        """Training mode with rotate_frames or mirror_frames: n frames, [n, 4] unit quaternions (w, x, y, z), uniform
        on SO(3) under rotate_frames and the identity otherwise, with mirror_frames a fifth column, the parity, -1
        with probability 1/2; else None."""
        if not (self._framed and self.training) or self._standard_frames:
            return None
        if self.settings.get('rotate_frames'):
            q = torch.randn(n, 4, device=self.device, dtype=torch.float64)
            q = q / q.norm(dim=1, keepdim=True)
            q = torch.where(q[:, :1] < 0, -q, q)
        else:
            q = torch.zeros(n, 4, device=self.device, dtype=torch.float64)
            q[:, 0] = 1.0
        if self.settings.get('mirror_frames'):
            parity = torch.where(torch.rand(n, device=self.device) < 0.5, -1.0, 1.0).to(torch.float64)
            q = torch.cat([q, parity[:, None]], 1)
        return q

    def _present(self, x, q, inverse=False):
        """(x re-expressed for frame q (standard -> presented; inverse: presented -> standard), log |dx'/dx|). A
        frame of parity -1 (mirror_frames, q's fifth column) presents the reflected molecule: the row's mirror image
        (fd_coordinates.py::mirror_state, an involution) and then the rotation; inverse undoes the rotation first."""
        from energies.fd_coordinates import mirror_state, rotate_orientation
        from models.spline_flow import quat_to_rotmat
        q = q.to(self.device, torch.float64)
        rotate = bool(self.settings.get('rotate_frames'))
        mirrored = (torch.nonzero(q[:, 4] < 0).flatten() if q.shape[1] > 4
                    else torch.zeros(0, dtype=torch.long, device=self.device))

        def mirror(v):
            if not mirrored.numel():
                return v, None
            out = v.clone()
            part, lj_m = mirror_state(v[mirrored], self._row_groups_for(mirrored), self.mirror_maps,
                                      self.orientation_rows)
            out[mirrored] = part
            full = torch.zeros(v.shape[0], dtype=v.dtype, device=v.device)
            full[mirrored] = lj_m.to(v.dtype)
            return out, full

        def turn(v):
            if not rotate:
                return v, None
            R0 = quat_to_rotmat(q[:, :4])
            return rotate_orientation(v, R0.transpose(1, 2) if inverse else R0, rows=self.orientation_rows)

        lj = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
        for step in ((turn, mirror) if inverse else (mirror, turn)):
            x, l_ = step(x)
            if l_ is not None:
                lj = lj + l_.to(lj.dtype)
        return self._wrap_ang(x), lj

    def _row_groups_for(self, rows):
        """[k] space groups of the rows ``rows`` of the last _context call (mirror_frames)."""
        if self._one_group is not None:
            return torch.full((rows.numel(),), self._one_group, dtype=torch.long, device=self.device)
        if self._frame_groups is None:
            raise RuntimeError("mirror_frames on a mixed-group state: no row groups (mol_batch.sg_ind) were set")
        return self._frame_groups.to(self.device)[rows]

    def _context(self, condition, mol_batch, n, frames=None):
        """The flow's condition input for n rows: the condition vector (vector mode), or row indices into an atom
        table set from mol_batch's molecules (molecule mode, one graph per row) followed by the condition vector's
        columns, standardised (temperature, space group, Z': the encoder reads the molecule, these pass through)."""
        if not self.conditional:
            if getattr(self.sampler, 'describer', None) is not None:
                r, m = self._unconditional_molecule(mol_batch)
                self.sampler.set_row_radius(r.expand(n), None if m is None else m.expand(n, -1))
            return None
        if not self.settings['atom_tokens']:
            return condition.to(self.device, torch.float32)
        if int(mol_batch.num_graphs) != n:
            raise ValueError(f"molecule mode needs one graph per row: {int(mol_batch.num_graphs)} graphs, {n} rows")
        table = self._molecule_table(mol_batch, n)
        if table is not None:   # one atom-table row per distinct molecule, the condition id each row's molecule
            key, row_mol, table_first, z, pos, counts, mol_in = table
            self.sampler.flow.set_atom_table(z, pos, counts, key=key)
        else:
            z, pos, counts = self._row_atom_table(mol_batch, n)
            row_mol = mol_in = table_first = None
            self.sampler.flow.set_atom_table(z, pos, counts)
        if self.settings['mol_scalars']:
            self.sampler.flow.set_mol_scalars(_mol_scalars(mol_batch, z, pos, counts).to(self.device))
        if self.settings['sym_ops'] in ('pooled', 'tokens'):
            sg = getattr(mol_batch, 'sg_ind', None)
            if sg is None:
                raise ValueError("flow sym_ops need each row's space group (sg_ind on mol_batch)")
            self.sampler.flow.set_row_groups(torch.as_tensor(sg).reshape(-1).long())
        if self.fd_slots is not None:   # each row's pads, by the row's own group (a scramble moves conditions only)
            sg = getattr(mol_batch, 'sg_ind', None)
            if sg is None:
                raise ValueError("a mixed-group FD state needs each row's space group (sg_ind on mol_batch)")
            sg = torch.as_tensor(sg).reshape(-1).long()
            self._frame_groups = sg
            self.sampler.flow.set_row_live(self.fd_slots.live_mask(sg).to(self.device))
            if self.sampler.flow.describer is not None:
                self.sampler.flow.describer.set_row_groups(sg)
        if self.sampler.flow.describer is not None:
            radius = getattr(mol_batch, 'radius', None)
            if radius is None:
                raise ValueError("flow row_tokens typed/prefix need each molecule's radius (MolData.radius) on "
                                 "mol_batch")
            mol = None
            if self.sampler.flow.describer.prefix:
                volume = getattr(mol_batch, 'mol_volume', None)
                if volume is None:
                    raise ValueError("flow row_tokens prefix needs each molecule's volume (MolData.mol_volume) on "
                                     "mol_batch")
                from models.fd_row_describer import mol_inputs
                mol = mol_inputs(volume, z, pos, counts).to(self.device) if mol_in is None else mol_in
            # by condition id (ConditionalLatentFlow.row_extra reads row_radius[cid]): per graph, or per molecule
            radius = torch.as_tensor(radius).reshape(-1).to(self.device, torch.float64)
            if table is not None:
                radius = radius[table_first]
            self.sampler.flow.set_row_radius(radius, mol)
        ids = (torch.arange(n, device=self.device, dtype=torch.float32) if row_mol is None
               else row_mol.to(torch.float32))[:, None]
        if self._framed:   # the frame each row's molecule is presented in (identity: standard)
            ident = [1.0, 0.0, 0.0, 0.0] + [1.0] * int(bool(self.settings.get('mirror_frames')))
            q = (torch.tensor(ident, device=self.device).expand(n, len(ident)) if frames is None
                 else frames.to(self.device, torch.float32))
            if q.shape[1] != len(ident):
                raise ValueError(f"frames of {q.shape[1]} columns; this policy's frames have {len(ident)} "
                                 f"(quaternion, then parity under mirror_frames)")
            ids = torch.cat([ids, q], -1)
        if self.conditions_dim == 0:
            return ids
        if condition is None or condition.shape[-1] != self.conditions_dim:
            raise ValueError(f"molecule mode with {self.conditions_dim} condition columns (temperature, space group, "
                             f"Z') needs them passed: got {None if condition is None else tuple(condition.shape)}")
        f = self.sampler.flow   # standardised here, not in the flow, which inn_modeller also drives raw
        lead = self._lead_columns()
        rest = (condition.to(self.device, torch.float32) - f.c_mu[lead:]) / f.c_sd[lead:]
        return torch.cat([ids, rest], -1)

    def _row_atom_table(self, mol_batch, n):
        """(z [n, a] long, pos [n, a, 3], counts [n]) of mol_batch's n graphs, one atom-table row per graph."""
        ptr = mol_batch.ptr.to(self.device)
        nodes = mol_batch.batch.to(self.device)
        counts = torch.diff(ptr)
        a = int(counts.max())
        idx = torch.arange(nodes.numel(), device=self.device) - ptr[nodes]
        z = torch.zeros(n, a, dtype=torch.long, device=self.device)
        pos = torch.zeros(n, a, 3, device=self.device)
        z[nodes, idx] = mol_batch.z.long().to(self.device).flatten()
        pos[nodes, idx] = mol_batch.pos.float().to(self.device)
        return z, pos, counts

    #: per-molecule atom tables kept by molecule set (_molecule_table)
    MOLECULE_TABLE_CACHE = 8
    #: Angstrom: rows of one identifier agree this closely or keep their own atom-table rows (the norbornane P-1
    #: prior's rows of one molecule differ by up to 5e-5 A, float noise from the crystal builds)
    MOLECULE_TABLE_POS_TOL = 1e-3

    def _molecule_table(self, mol_batch, n):
        """One atom-table row per DISTINCT molecule of the n rows, keyed by the rows' identifiers (host strings):
        (key, row_mol [n] long, first row of each molecule [u], z [u, a], pos [u, a, 3], counts [u], prefix molecule
        inputs [u, 3] or None), each
        molecule's atoms from its first row, kept per molecule set so a known set costs no device work. None, and the
        caller keeps one table row per graph, where rows are not interchangeable by molecule: no identifiers, flow
        frames (each row's atoms rotate into its own frame), molecule scalars, or a space-group embedding (the flow
        reads it by condition id)."""
        ids = getattr(mol_batch, 'identifier', None)
        f = self.sampler.flow
        if (ids is None or isinstance(ids, (str, bytes)) or len(ids) != n or getattr(f, 'frames', False)
                or self.settings['mol_scalars'] or self.settings['sym_ops'] != 'none'
                or getattr(self, '_molecule_table_off', False)):
            return None
        ids = [str(k) for k in ids]
        first = {}
        for i, k in enumerate(ids):
            first.setdefault(k, i)
        keys = tuple(sorted(first))
        slot = {k: j for j, k in enumerate(keys)}
        row_mol = torch.tensor([slot[k] for k in ids], dtype=torch.long, device=self.device)
        cache = self.__dict__.setdefault('_molecule_tables', {})
        ck = (keys, str(self.device))
        hit = cache.get(ck)
        if hit is None:
            rows = torch.tensor([first[k] for k in keys], dtype=torch.long)
            z_all, pos_all, counts_all = self._row_atom_table(mol_batch, n)
            r = rows.to(self.device)
            z, pos, counts = z_all[r], pos_all[r], counts_all[r]
            if bool((counts == 0).any()):
                raise ValueError("molecule mode: a molecule with no atoms in mol_batch")
            # rows of one identifier must carry one molecule (rigid conformer); a prior whose crystals each carry
            # their own conformer keeps one table row per graph for the rest of the run
            same = (torch.equal(z_all, z[row_mol]) and torch.equal(counts_all, counts[row_mol])
                    and float((pos_all - pos[row_mol]).abs().max()) <= self.MOLECULE_TABLE_POS_TOL)
            if not same:
                self._molecule_table_off = True
                print("nf policy: rows sharing an identifier carry different atoms (beyond "
                      f"{self.MOLECULE_TABLE_POS_TOL} A); one atom-table row per graph from here on", flush=True)
                return None
            mol_in = None
            describer = getattr(f, 'describer', None)
            if describer is not None and describer.prefix:
                volume = getattr(mol_batch, 'mol_volume', None)
                if volume is None:
                    raise ValueError("flow row_tokens prefix needs each molecule's volume (MolData.mol_volume) on "
                                     "mol_batch")
                from models.fd_row_describer import mol_inputs
                vol = torch.as_tensor(volume).reshape(-1)[rows.to(torch.as_tensor(volume).device)]
                mol_in = mol_inputs(vol, z, pos, counts).to(self.device)
            if len(cache) >= self.MOLECULE_TABLE_CACHE:
                cache.pop(next(iter(cache)))
            hit = cache[ck] = (z, pos, counts, mol_in)
        z, pos, counts, mol_in = hit
        # each molecule's first row in THIS batch (its radius is read per molecule, by condition id)
        table_first = torch.tensor([first[k] for k in keys], dtype=torch.long, device=self.device)
        return keys, row_mol, table_first, z, pos, counts, mol_in

    def _unconditional_molecule(self, mol_batch):
        """Typed rows on an unconditional policy: the one molecule's radius [] (Angstrom) and, with prefix features,
        its molecule inputs [3] (models/fd_row_describer.py::mol_inputs; else None), float64, read from mol_batch
        (radius; mol_volume, z, pos) when the call carries them (every row must agree with the values first seen) and
        the held values otherwise."""
        prefix = self.sampler.describer.prefix
        for name, attr in (('radius', '_mol_radius'), ('mol_volume', '_mol_volume')):
            if name == 'mol_volume' and not prefix:
                continue
            val = getattr(mol_batch, name, None) if mol_batch is not None else None
            if val is not None and name == 'mol_volume':
                if getattr(mol_batch, 'pos', None) is None:
                    raise ValueError("flow row_tokens prefix needs the molecule's atoms (z, pos) on mol_batch")
                from models.fd_row_describer import mol_inputs
                ptr = mol_batch.ptr.to(self.device)
                nodes = mol_batch.batch.to(self.device)
                counts = torch.diff(ptr)
                idx = torch.arange(nodes.numel(), device=self.device) - ptr[nodes]
                zz = torch.zeros(int(counts.numel()), int(counts.max()), dtype=torch.long, device=self.device)
                pp = torch.zeros(*zz.shape, 3, dtype=torch.float64, device=self.device)
                zz[nodes, idx] = mol_batch.z.long().to(self.device).flatten()
                pp[nodes, idx] = mol_batch.pos.double().to(self.device)
                val = mol_inputs(val, zz, pp, counts)
            if val is not None:
                v = torch.as_tensor(val).to(self.device, torch.float64)
                v = v.reshape(-1) if name == 'radius' else v.reshape(-1, 3)
                if getattr(self, attr) is None:
                    setattr(self, attr, v[0].clone())
                if not bool(torch.allclose(v, getattr(self, attr).expand_as(v), rtol=1e-6, atol=1e-5)):
                    raise ValueError(f"flow typed_rows on an unconditional policy: the batch's molecule {name}s "
                                     f"differ from the one molecule's (an unconditional run has one molecule)")
            if getattr(self, attr) is None:
                raise ValueError(f"flow typed_rows needs the molecule's {name} (MolData.{name} on mol_batch) on the "
                                 f"first call")
        return self._mol_radius, (self._mol_volume if prefix else None)

    def get_condition_embedding(self, condition, mol_batch):
        """The level head's input features for these conditions (what flow_model reads)."""
        n = int(condition.shape[0]) if condition is not None and torch.is_tensor(condition) else int(mol_batch.num_graphs)
        return self.sampler.flow.context_input(self._context(condition, mol_batch, n))[1]

    def _scramble(self, c, n, k):
        """train.py's scramble_conditions on a one-step flow: the condition rows permuted tile-wise (tile size k), so
        likelihood training learns the unconditional mixture; as GFN._maybe_scramble_condition_embedding, the
        condition's encoder is not trained through the scrambled rows (_one_step detaches the context when k > 0)."""
        if k <= 0 or c is None:
            return c
        if n % k:
            raise ValueError(f"batch size {n} not divisible by scramble tile size {k}")
        perm = torch.randperm(n // k, device=c.device)
        return c.reshape(n // k, k, -1)[perm].reshape(n, -1)

    # -- geometry helpers --------------------------------------------------------------------------------------------

    def _wrap_ang(self, state):
        if self.ang_dim == 0:
            return state
        x = state.index_select(1, self.ang_idx)
        return state.index_copy(1, self.ang_idx, torch.remainder(x + 1.0, 2.0) - 1.0)

    def _pin_dead(self, state):
        if self.dead_idx.numel() == 0:
            return state
        vals = (self._dead_values.index_select(0, self.dead_idx).to(state.dtype)
                .unsqueeze(0).expand(state.shape[0], -1).contiguous())
        return state.index_copy(1, self.dead_idx, vals)

    def _mean_over_live(self, t):
        return t.mean(-1) if self.dead_idx.numel() == 0 else t.index_select(-1, self.live_idx).mean(-1)

    # -- the trajectory interface ---------------------------------------------------------------------------------

    def _one_step(self, s0, x, c, freeze_policy, return_gauss_params, scrambled: bool = False, x_model=None,
                  log_jac=None, split: bool = False):
        """x: the standard-frame state; x_model: what the flow scores (x re-expressed for the row's frame under
        rotate_frames, else x), log_jac: log |d x_model / d x|, so log q(x) = log q_flow(x_model) + log_jac. split
        (armed by mle_orient_split): also keep log q(x_O | x_C, c) for take_orient_log_q; log q is computed as
        without."""
        n = x.shape[0]
        xm = x if x_model is None else x_model
        log_q_o = None
        with (torch.no_grad() if freeze_policy else contextlib.nullcontext()):
            if split:
                log_q, log_q_o = self.sampler.log_prob(xm, c, detach_context=scrambled, rows=self.orient_cols)
            else:
                log_q = (self.sampler.log_prob(xm, c, detach_context=scrambled) if self.conditional
                         else self.sampler.log_prob(xm))
        if log_jac is not None:
            log_q = log_q + log_jac.to(log_q.dtype)
            if log_q_o is not None:   # a frame's map moves the orientation rows alone (fd_coordinates.py::
                log_q_o = log_q_o + log_jac.to(log_q_o.dtype)   # _orientation_map; mirror_state's flip: unit)
        if freeze_policy:
            log_q = log_q.detach()
            log_q_o = None if log_q_o is None else log_q_o.detach()
        self._orient_log_q = log_q_o
        states = torch.stack([s0.to(x.dtype), x], 1)
        log_pfs = log_q.reshape(n, 1)
        log_pbs = torch.zeros_like(log_pfs)
        log_flow = torch.zeros(n, 2, device=x.device, dtype=log_q.dtype)
        log_flow[:, 0] = self.sampler.level(c) if self.conditional else self.flow_model()
        if self.conditional:
            self._z_cal_embedding = self.sampler.flow.context_input(c)[1].detach()
        if return_gauss_params:
            gp = {k: torch.zeros(n, 1, device=x.device) for k in self.GAUSS_PARAM_KEYS}
            return states, log_pfs, log_pbs, log_flow, gp
        return states, log_pfs, log_pbs, log_flow

    def mle_orient_split(self):
        """(orientation weight, balance, rho) of the MLE term (nf orient_loss_weight / orient_grad_balance /
        orient_grad_rho), or None: -log q unsplit. A non-None result arms the next get_traj_bwd / get_traj_replay call
        to score the orientation rows apart (take_orient_log_q). Read by gflownet_losses.py::get_gfn_backward_loss
        before its trajectory call."""
        if self.orient_cols is None:
            return None
        self._split_orient = True
        s = self.settings
        b = s['orient_grad_balance'] if s['orient_grad_balance'] not in (None, False) else 'off'
        return float(s['orient_loss_weight']), b, float(s['orient_grad_rho'])

    def take_orient_log_q(self, n: int):
        """The armed backward/replay step's [n] log q(x_O | x_C, c) of its rows (with its gradient and the frame map's
        log-Jacobian); cleared on read."""
        t, self._orient_log_q = self._orient_log_q, None
        if t is None or t.shape[0] != n:
            raise RuntimeError(f"take_orient_log_q({n}): no armed backward/replay step left one "
                               f"({None if t is None else tuple(t.shape)})")
        return t

    def _refuse_framed(self, what):
        if self._framed or (self.settings.get('canonical_frame') or 'none') != 'none':
            raise NotImplementedError(f"{what} with rotate_frames / mirror_frames / canonical_frame: the score and "
                                      f"the draw are taken in the standard frame only")

    def score(self, x, condition, mol_batch):
        """d log q(x | c) / d x [N, dim] at standard-frame states x (the trainer's latents; angles wrapped and dead
        rows pinned before scoring, so a dead row's entry is 0), with the graph kept (create_graph): a loss on it
        trains the policy (score matching, gflownet_losses.py::score_matching_rows). The attention runs on the math
        SDPA kernel, the only one with a double backward."""
        from torch.nn.attention import SDPBackend, sdpa_kernel
        self._refuse_framed('score')
        dt = torch.float64 if x.dtype == torch.float64 else torch.float32   # the trainer's states are float32
        x = x.detach().to(self.device, dt).requires_grad_(True)
        with torch.enable_grad(), sdpa_kernel([SDPBackend.MATH]), self._layers_stored():
            xs = self._pin_dead(self._wrap_ang(x))
            if self.conditional:
                log_q = self.sampler.log_prob(xs, self._context(condition, mol_batch, x.shape[0]))
            else:
                log_q = self.sampler.log_prob(xs)
            g, = torch.autograd.grad(log_q.sum(), x, create_graph=True)
        return g

    @contextlib.contextmanager
    def _layers_stored(self):
        """The transformer conditioners' layers keep their activations (no checkpointing) inside the block. score()'s
        graph is backpropagated after the block exits, where a recomputed layer would run a different SDPA kernel."""
        mades = [m for m in self.sampler.modules() if hasattr(m, 'checkpoint_layers')]
        old = [m.checkpoint_layers for m in mades]
        for m in mades:
            m.checkpoint_layers = False
        try:
            yield
        finally:
            for m, o in zip(mades, old):
                m.checkpoint_layers = o

    def pathwise_draw(self, condition, mol_batch, x=None, base_cap: float = 0.0, base_stats=None):
        """A reparameterised draw for the pathwise term (gflownet_losses.py::pathwise_term): (x' [n, dim] carrying
        dx'/dtheta, the derivative of x' = T_theta(z) at its base point z held fixed, by the implicit function theorem
        (ConditionalLatentFlow.implicit_draw; angles wrapped, dead rows pinned), log q(x' | c) [n] and d log q / d x at
        x' [n, dim], both detached and taken at fixed parameters: the sticking-the-landing parts). x None: a fresh draw,
        sample()'s (on-policy). x [n, dim], standard-frame stored rows: x' is x itself (wrapped, pinned), z its base
        point. base_cap / base_stats: ConditionalLatentFlow.implicit_draw's cap on each row's base-space force in a
        backward through x'. One noise-free condition (clean_condition). Conditional route, standard frame."""
        if not self.conditional:
            raise NotImplementedError("a pathwise draw on the unconditional route")
        self._refuse_framed('a pathwise draw')
        n = int(condition.shape[0])
        with self.clean_condition():
            c = self._context(condition, mol_batch, n)
            with torch.no_grad():
                if x is None:
                    x = self.sampler.sample(n, c)
                xs = self._pin_dead(self._wrap_ang(x.detach().to(self.device, torch.float32)))
            x_live = self.sampler.implicit_draw(xs, c, base_cap=base_cap, base_stats=base_stats)
            leaf = x_live.detach().clone().requires_grad_(True)
            with torch.enable_grad():
                log_q = self.sampler.log_prob(leaf, c)
                g_q, = torch.autograd.grad(log_q.sum(), leaf)
        return x_live, log_q.detach(), g_q.detach()

    @torch.no_grad()
    def log_density(self, x, condition, mol_batch, frames=None):
        """Exact log q(x | c) of terminal states x [N, dim] (the trainer's latents), as the backward step scores
        them: angles wrapped and dead rows pinned first. Read by train.py::Modeller.density_readouts. frames
        (rotate_frames): [N, 4] quaternions, each row scored with its molecule presented in its frame (the row
        re-expressed for it, plus the map's log-Jacobian); None: the standard frame."""
        n = x.shape[0]
        x = self._pin_dead(self._wrap_ang(x.detach().to(self.device, torch.float32)))
        c = self._context(condition, mol_batch, n, frames=frames)
        if not self.conditional:
            return self.sampler.log_prob(x)
        if frames is None:
            return self.sampler.log_prob(x, c)
        xm, lj = self._present(x, frames.to(self.device, torch.float64))
        return self.sampler.log_prob(xm, c) + lj.to(torch.float32)

    def get_traj_fwd(self, initial_state, discretizer, exploration_std, condition, mol_batch,
                     return_gauss_params: bool = False, detach_traj: bool = True, freeze_policy: bool = False,
                     path_grad_last_k: int = 0, state_grad_hook=None, drift_context=None):
        """The draw and its log q read one noise-free condition (clean_condition)."""
        with self.clean_condition():
            return self._traj_fwd(initial_state, condition, mol_batch, return_gauss_params, detach_traj, freeze_policy,
                                  path_grad_last_k, exploration_std)

    def _traj_fwd(self, initial_state, condition, mol_batch, return_gauss_params, detach_traj, freeze_policy,
                  path_grad_last_k, exploration_std):
        if not detach_traj or path_grad_last_k > 0:
            raise NotImplementedError("a gradient through the trajectory's states (traj_grads, path_grad_last_k) on "
                                      "the flow policy: use fwd_loss_coeffs.pathwise")
        if exploration_std:
            raise NotImplementedError("exploration noise on the flow policy")
        n = initial_state.shape[0]
        q = self._frames(n) if self.conditional else None
        c = self._context(condition, mol_batch, n, frames=q)
        with torch.no_grad():
            x = self.sampler.sample(n, c) if self.conditional else self.sampler.sample(n)
        x = self._pin_dead(self._wrap_ang(x.to(torch.float32)))
        if q is None:
            return self._one_step(initial_state, x, c, freeze_policy, return_gauss_params)
        xs, lj_back = self._present(x, q, inverse=True)   # the draw, presented -> standard
        return self._one_step(initial_state, xs, c, freeze_policy, return_gauss_params, x_model=x,
                              log_jac=-lj_back)

    def get_traj_bwd(self, terminal_state, discretizer, condition, mol_batch, return_gauss_params: bool = False,
                     detach_traj: bool = False, freeze_policy: bool = False, scramble_condition_tiles: int = 0,
                     drift_context=None):
        n = terminal_state.shape[0]
        x = self._pin_dead(self._wrap_ang(terminal_state.detach().to(self.device, torch.float32)))
        q = self._frames(n) if self.conditional else None
        if q is not None and scramble_condition_tiles > 0:
            raise NotImplementedError("rotate_frames with scramble_conditions: the frame belongs to the row's state")
        c = self._scramble(self._context(condition, mol_batch, n, frames=q), n, scramble_condition_tiles)
        s0 = torch.zeros_like(x)
        xm, lj = self._present(x, q) if q is not None else (None, None)
        split, self._split_orient = self._split_orient, False
        return self._one_step(s0, x, c, freeze_policy, return_gauss_params, scrambled=scramble_condition_tiles > 0,
                              x_model=xm, log_jac=lj, split=split)

    def get_traj_replay(self, trajectory, discretizer, condition, mol_batch, return_gauss_params: bool = False,
                        freeze_policy: bool = False, scramble_condition_tiles: int = 0, resample_last_k: int = 0,
                        state_grad_hook=None, implied_noise_last_k: int = 0, drift_context=None, state_forces=None):
        if resample_last_k or implied_noise_last_k or state_forces is not None:
            raise NotImplementedError("replay-tail re-propagation does not apply to a one-step flow policy")
        n = trajectory.shape[0]
        x = self._pin_dead(self._wrap_ang(trajectory[:, -1].detach().to(self.device, torch.float32)))
        q = self._frames(n) if self.conditional else None
        if q is not None and scramble_condition_tiles > 0:
            raise NotImplementedError("rotate_frames with scramble_conditions: the frame belongs to the row's state")
        c = self._scramble(self._context(condition, mol_batch, n, frames=q), n, scramble_condition_tiles)
        xm, lj = self._present(x, q) if q is not None else (None, None)
        split, self._split_orient = self._split_orient, False
        return self._one_step(trajectory[:, 0].detach().to(self.device, torch.float32), x, c, freeze_policy,
                              return_gauss_params, scrambled=scramble_condition_tiles > 0, x_model=xm, log_jac=lj,
                              split=split)

    # -- P_B snapshots and the SDE-only calls ------------------------------------------------------------------------

    def freeze_backward_policy(self, source_state=None):
        """P_B is fixed (log P_B = 0): nothing to freeze."""
        return None

    def unfreeze_backward_policy(self):
        return None

    def install_pb_snapshot(self, frozen):
        return None

    def pb_snapshot_state(self):
        return None

    def install_drift_force(self, provider):
        """train.py installs its drift-force provider on every build; a one-step flow has no drift to force."""
        if provider is not None:
            raise NotImplementedError("a drift force on the flow policy (force terms and state features are SDE-only)")

    def compile_step_kernels(self):
        raise NotImplementedError("compile_policy step kernels are SDE-only")

    def _no_force(self, *args, **kwargs):
        raise NotImplementedError("force terms are SDE-only: a flow policy never has force_on")

    accum_var = force_gate_values = force_nonfinite_rows = restart_force_gates = _no_force
    force_drift_t_min = float('inf')

    def last_step_mean_shift(self, *args, **kwargs):
        raise NotImplementedError("stored-force replay does not apply to a one-step flow policy")

    def bwd_propagate(self, *args, **kwargs):
        raise NotImplementedError("a one-step flow policy has no backward SDE")
