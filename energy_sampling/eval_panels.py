"""The one rule that picks every stored-crystal eval list (the backward eval sets eval_bwd_train, eval_bwd_heldout,
eval_bwd_test; Modeller._eval_panels), so a held-out set and the training set compare like with like.

panel_rows, over the rows of one set (rows already inside the run's load windows):
  1. eligibility (when molecules are given): a molecule's rows enter only if it has a row with a finite energy in
     every space group of the set, so every list holds molecules seen in all its groups;
  2. every space group gets the same number of rows, quota = min(max_rows // n_groups, the smallest group's count),
     drawn uniformly at random (seeded) from the group's eligible rows.
A uniform draw keeps the set's full energy range (owner, 2026-12-12).

heldout_rows picks the held-out crystals of training molecules a store-file run removes from training:
build_noised_prior.heldout_mask's rule (each row but its condition's lowest held out with probability frac),
vectorised for a store of tens of millions of rows."""
import torch

#: the share of each condition's rows held out of training (build_noised_prior.HELDOUT_FRAC_CONDITIONAL)
HELDOUT_FRAC = 0.05


def heldout_rows(condition, energy, frac, seed):
    """[n] bool: rows held out, each with probability frac (seeded), never a condition's lowest-energy row (non-finite
    energies count as highest); all False with fewer than two conditions (an unconditional set holds nothing out)."""
    c = torch.as_tensor(condition).detach().long().flatten().cpu()
    e = torch.as_tensor(energy).detach().double().flatten().cpu()
    n = c.numel()
    if n == 0 or torch.unique(c).numel() < 2 or not frac > 0:
        return torch.zeros(n, dtype=torch.bool)
    e = torch.where(torch.isfinite(e), e, torch.full_like(e, float('inf')))
    order = torch.argsort(e, stable=True)
    first = torch.full((int(c.max()) + 1,), n, dtype=torch.long).scatter_reduce(
        0, c[order], torch.arange(n), reduce='amin', include_self=True)
    lowest = torch.zeros(n, dtype=torch.bool)
    lowest[order[first[first < n]]] = True
    draw = torch.rand(n, generator=torch.Generator().manual_seed(int(seed)), dtype=torch.float64) < float(frac)
    return draw & ~lowest


def panel_rows(energy, sg, max_rows, seed, molecule=None):
    """(sorted row indices, summary dict) of the rule above. energy: [n] seed energies (non-finite rows are never
    picked), read only for finiteness and the summary; sg: [n] integer space-group labels; molecule: [n] integer
    molecule labels for the eligibility step (None: every row is eligible)."""
    e = torch.as_tensor(energy).detach().double().flatten().cpu()
    s = torch.as_tensor(sg).detach().long().flatten().cpu()
    ok = torch.isfinite(e)
    n_mol = None
    if molecule is not None and bool(ok.any()):
        m = torch.unique(torch.as_tensor(molecule).detach().long().flatten().cpu(), return_inverse=True)[1]
        g = torch.unique(s, return_inverse=True)[1]
        has = torch.zeros(int(m.max()) + 1, int(g.max()) + 1, dtype=torch.bool)
        has[m[ok], g[ok]] = True
        n_groups = int(torch.unique(g[ok]).numel())
        full = has.sum(1) == n_groups
        ok = ok & full[m]
        n_mol = int(full.sum())
    if not bool(ok.any()):
        return torch.zeros(0, dtype=torch.long), {'rows': 0}
    groups = torch.unique(s[ok]).tolist()
    counts = {g: int((ok & (s == g)).sum()) for g in groups}
    quota = max(1, min(int(max_rows) // max(1, len(groups)), min(counts.values())))
    gen = torch.Generator().manual_seed(int(seed))
    out = []
    for g in groups:
        rows = torch.nonzero(ok & (s == g)).flatten()
        out.append(rows[torch.randperm(rows.numel(), generator=gen)[:quota]])
    rows = torch.cat(out).sort().values
    return rows, {'rows': int(rows.numel()), 'per_group': quota, 'groups': groups,
                  'limiting_group': min(counts, key=counts.get), 'available': counts,
                  'mean_energy': float(e[rows].mean()), 'eligible_molecules': n_mol}
