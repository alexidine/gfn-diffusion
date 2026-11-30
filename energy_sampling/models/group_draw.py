"""The space-group step under option A (docs/design/conditional_ar_architecture.md §5.7).

The level head learns log Z(m, g) with g given, from e_g (nf sym_ops pooled or tokens) or the space-group condition
column (sg_conditioning). The space-group distribution of a molecule is then its levels over the allowed groups,

    p(g | m) = softmax_{g in G_m} L(m, g),        log q(x, g | m) = log p(g | m) + log q(x | g, m),

read detached: a TB residual of a drawn (g, x) is L(m, g) + log q(x | g, m) - log R(x; g, m), the residual of the
forced draw of that g, so drawing g changes which (m, g) pairs train, never the loss. While the flow is unconverged
the level sits near log Z(m, g) - KL_g, so reported space-group weights come from importance sampling within each
group (group_weights_is), not from the head.

- ``level_group_logits(policy, condition_of, mol_batch, groups)``: [n, G] L(m, g) of each row under each candidate g.
- ``draw_groups(logits, groups, uniform_frac, allowed)``: g per row from (1 - eps) p + eps Uniform(G_m), with log p(g | m).
- ``group_weights_is(log_w, group_index, n_groups)``: per-group importance-sampling log Z_g and their normalised
  weights, with each group's effective sample size.
- ``corrected_group_logits(logits, groups, kappa_angle, kappa_length)``: the levels with each free cell coordinate's
  thermal width removed, so groups of different lattice families sit on one scale (docs/wiki/space-group-levels.md).

The allowed set G_m is every candidate unless ``allowed`` [n, G] says otherwise; no per-molecule rule (Sohncke groups
for an enantiopure chiral molecule, enantiomorph closure) is applied here (owner, 2026-11-04: left for now).
"""
import math

import torch


@torch.no_grad()
def level_group_logits(policy, condition_of, mol_batch, groups):
    """[n, G] float32: the policy's level L(m, g) of each of mol_batch's n rows with its space group set to each
    candidate g in `groups`. condition_of(g) -> (mol_batch_g, condition_g): the rows conditioned under g alone (the
    trainer passes energy_function.condition_samples with the rows' own temperatures and Z' and sg_inds = g)."""
    cols = []
    for g in groups:
        mb, cond = condition_of(int(g))
        cols.append(policy.flow_model(policy.get_condition_embedding(cond, mb)).reshape(-1).float())
    return torch.stack(cols, -1)


@torch.no_grad()
def draw_groups(logits, groups, uniform_frac=0.0, allowed=None, generator=None):
    """(g [n] long, log p(g | m) [n] float64 under the head alone, p [n, G] float64 the head's distribution).

    g is drawn from (1 - uniform_frac) p + uniform_frac Uniform(G_m), p = softmax over the allowed groups of logits
    [n, G]; the uniform share keeps every allowed group drawn whatever the head says. allowed [n, G] bool (None =
    every group); a row with no allowed group raises."""
    logits = logits.double()
    n, k = logits.shape
    if len(groups) != k:
        raise ValueError(f"{len(groups)} groups for {k} logit columns")
    if not 0.0 <= float(uniform_frac) <= 1.0:
        raise ValueError(f"uniform_frac {uniform_frac} outside [0, 1]")
    allowed = torch.ones_like(logits, dtype=torch.bool) if allowed is None else allowed.to(logits.device).bool()
    if not bool(allowed.any(-1).all()):
        raise ValueError("a row with no allowed space group")
    logp = torch.log_softmax(logits.masked_fill(~allowed, -math.inf), -1)
    p = logp.exp()
    uni = allowed.double() / allowed.sum(-1, keepdim=True)
    mix = (1.0 - float(uniform_frac)) * p + float(uniform_frac) * uni
    pick = torch.multinomial(mix, 1, generator=generator).squeeze(-1)
    g = torch.as_tensor(list(groups), dtype=torch.long, device=logits.device)[pick]
    return g, logp.gather(-1, pick[:, None]).squeeze(-1), p


@torch.no_grad()
def group_weights_is(log_w, group_index, n_groups):
    """Per-group importance sampling of draws x ~ q(x | g, m) for one molecule: log_w [N] = log R(x; g, m) -
    log q(x | g, m), group_index [N] in [0, n_groups). Returns (log Z_g [G] float64, the normalised weights
    Z_g / sum Z [G], ESS_g [G] = (sum w)^2 / sum w^2 per group). A group with no draw has log Z -inf, weight 0, ESS 0."""
    log_w = torch.as_tensor(log_w, dtype=torch.float64).reshape(-1)
    gi = torch.as_tensor(group_index, dtype=torch.long, device=log_w.device).reshape(-1)
    log_z = torch.full((n_groups,), -math.inf, dtype=torch.float64, device=log_w.device)
    ess = torch.zeros(n_groups, dtype=torch.float64, device=log_w.device)
    for k in range(n_groups):
        lw = log_w[gi == k]
        if lw.numel() == 0:
            continue
        log_z[k] = torch.logsumexp(lw, 0) - math.log(lw.numel())
        ess[k] = torch.exp(2 * torch.logsumexp(lw, 0) - torch.logsumexp(2 * lw, 0))
    finite = torch.isfinite(log_z)
    weights = torch.zeros_like(log_z)
    if bool(finite.any()):
        weights[finite] = torch.softmax(log_z[finite], 0)
    return log_z, weights, ess


#: (free log lengths, free angles) of each lattice family under the cell reference measure the FD chart integrates
#: over (mxtaltools crystal_fd/measure.py, 'latent_v1_lebesgue'), keyed by mxtaltools LATTICE_TYPE (trigonal and R
#: groups are 'hexagonal', on hexagonal axes).
FREE_CELL_COORDS = {'triclinic': (3, 3), 'monoclinic': (3, 1), 'orthorhombic': (3, 0), 'tetragonal': (2, 0),
                    'hexagonal': (2, 0), 'cubic': (1, 0)}


def free_cell_coords(sg) -> tuple:
    """(free log lengths, free angles) of space group sg's cell."""
    from mxtaltools.constants.space_group_info import LATTICE_TYPE
    return FREE_CELL_COORDS[LATTICE_TYPE[int(sg)]]


def cell_coord_kappa(stiffness, temperature):
    """kappa = 0.5 log(k / (2 pi T)) [nats]: minus the log of the thermal width sqrt(2 pi T / k) of one cell coordinate
    whose energy curvature is k (energy per coordinate unit squared, the unit the reference measure uses: log length,
    or radian). Elementwise over a tensor or array of k."""
    k = torch.as_tensor(stiffness, dtype=torch.float64)
    return 0.5 * torch.log(k / (2 * math.pi * float(temperature)))


def cell_width_offsets(groups, kappa_angle, kappa_length=0.0):
    """[G] float64: n_angles(g) kappa_angle + n_lengths(g) kappa_length, the log of the thermal cell volume each
    group's level carries and corrected_group_logits removes."""
    counts = [free_cell_coords(g) for g in groups]
    return torch.tensor([n_len * float(kappa_length) + n_ang * float(kappa_angle) for n_len, n_ang in counts],
                        dtype=torch.float64)


def corrected_group_logits(logits, groups, kappa_angle, kappa_length=0.0):
    """[..., G] float64: the levels L(m, g) + cell_width_offsets(groups, kappa_angle, kappa_length).

    L(m, g) integrates over the cell's free coordinates (3 + 3 triclinic, 3 + 1 monoclinic, 3 + 0 orthorhombic, ...),
    so it carries their units and a level difference between families moves with them (radians to degrees adds
    log(180 / pi) per free angle). Removing each free coordinate's thermal width sqrt(2 pi T / k) leaves the pose
    integral at the optimal cell, which has none: kappa = cell_coord_kappa(k, T), one value per coordinate kind
    (docs/wiki/space-group-levels.md). Groups with the same number of free lengths (sg 1-74) differ only through
    n_angles, so kappa_length then moves every logit of a row equally and leaves softmax unchanged."""
    lg = torch.as_tensor(logits, dtype=torch.float64)
    if lg.shape[-1] != len(groups):
        raise ValueError(f"{len(groups)} groups for {lg.shape[-1]} logit columns")
    return lg + cell_width_offsets(groups, kappa_angle, kappa_length).to(lg.device)
