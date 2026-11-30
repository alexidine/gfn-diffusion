# Exp-6 calibration: fit exp-6 to MACE-CSP and evaluate it as the generation energy (protocol, 2026-11-30)

Status: **protocol agreed with the owner 2026-11-30; packaged for the cluster (`configs/exp6cal_nov30/`, data folder
`exp6_calibration_nov30`); the local run was stopped as too slow (owner) after the held-out exp-6 searches and
relaxations, all 104 fit searches and 61 fit relaxations, which the cluster run reuses.**
Supersedes the 2026-11-24 plan, whose held-out comparison against full MLIP searches is dropped (its prototype,
2026-11-25, is in `D:/crystal_datasets/exp6_calibration_proto_nov25`). Owner decisions are marked (owner); everything
else is a working choice.

**Roles.** MACE-CSP-25.2 L + D3(BJ, PBE) is the reference energy (owner); every reported energy and structure is
MACE-CSP's. Exp-6 generates structures (owner: millions of crystals). So the exp-6 question is not "is it accurate" but
"does it keep MACE-CSP's basins", which the evaluation measures directly.

## Functional form

Per-type exp-6, E_ij(r) = A_ij exp(−B_ij r) − C_ij / r⁶, continued linearly below the inner inflection of its
repulsive branch (no short-range hole; `exp6_ff.py::exp6_pair_energy`), FIT typing and combining rules
(A_ij = √(A_i A_j), B_ij = (B_i + B_j)/2, C_ij = √(C_i C_j)), plus MMFF94 point charges times one fitted scale
(owner: this form and a simple charge model). Fitted: (A, B, C) for C, H on C, H on N, H on O, N, O, F and the charge
scale, 22 numbers; Cl and S stay at FIT. Known limit: point charges carry no directionality, so hydrogen-bond
geometry is approximate (owner: acceptable for now).

## Data (`eval/exp6_calibration/collect.py`)

| set | source | count | conformer | space groups |
|---|---|---|---|---|
| fit | pool v1 `train`, 5–16 heavy atoms, neutral | 104 | RDKit ETKDG + MMFF94, rigid | the 26 groups of the Day 1,000-landscape study, in turn (owner) |
| held-out | pool v1 `heldout_scaffold`, same filters | 104 (owner; the first 26 kept, the draw extended) | same | same |

Per molecule: an exp-6 (FIT + MMFF) search, 40 starts, every state recorded; then every distinct exp-6 minimum within
10 kJ/mol of the search's lowest relaxed and polished by MACE-CSP (owner: relax all low exp-6 minima rather than run
MLIP searches). Frames: the exp-6 search's states picked by farthest-point sampling in the symmetry-aware FD
distance, 30 over everything within 80 kJ/mol of its lowest (walls, compressed states) and 30 within 20 kJ/mol
(owner: thin by geometry, a low-energy pool plus an anything-goes pool; emphasis via the loss weight), and the minima of both runs, each labelled with MACE-CSP energy and gradient in the 12 cell parameters, FIT exp-6 the same, and the shortest
intermolecular contact (frames below 1.2 Å are MLIP holes and are dropped).

## Fit (`eval/exp6_calibration/fit.py`)

Within each molecule (its constant offset cancels): squared energy residual plus 0.1 × normalised gradient residual,
both weighted by max(exp(−ΔE/10 kJ/mol), 0.1) (the floor keeps the wall frames in play), ΔE above the molecule's lowest MACE-CSP frame; gradients compared on
the cell coordinates the space group leaves free. Adam, learning rate ramped over 300 steps. Moves from FIT are bounded
(A and C within a factor e, B within 0.5 Å⁻¹, charge scale within e^0.5); a type whose step would leave any pair
without a repulsive wall or a well (the checks a parameter set must pass) is held for that step. 15% of the fit
molecules validate; the kept step has the lowest validation RMS below 10 kJ/mol (FIT included). Output: a parameter
file the search reads directly (`exp6_params/1`, MXtalTools 3b8b7ef2).

## Running it (`configs/exp6cal_nov30/`, `eval/exp6_calibration/task.py`)

Selection, conformers and the known-crystal seeds are made locally (they need pool v1 and the CSD Python API); the run
settings are in the data folder's `settings.json`. `submit_all.sh` chains three cluster stages, each item resumable:
(1) `manifest_data.txt`, one item per molecule (exp-6 search, MACE-CSP relaxations, frames, labels; 208 items),
4 A100s x 4 workers sharing each card; (2) `fit.sbatch`: merge the frames, fit, baseline errors; (3)
`manifest_eval.txt`: the 104 held-out round trips and 50 known crystals. Rates measured locally at the 40% share:
2-18 GPU-min per molecule, mostly MACE-CSP relaxations; about 38 GPU-h in all (an estimate, +-50%).

## Evaluation (`eval/exp6_calibration/evaluate.py`, `mace_day_check.py`)

1. **Baseline errors, held-out molecules.** Per molecule, FIT and tuned: RMS energy error below 10 kJ/mol and over all
   frames, and the median cosine between exp-6 and MACE-CSP gradients. Figure: parity, pooled.
2. **Round trip, held-out molecules.** Every distinct MACE-CSP minimum within 10 kJ/mol: relax under exp-6, then under
   MACE-CSP; kept if it returns to the same basin (symmetry-aware FD < 0.05 Å). Kept means an exp-6 search that
   reaches the basin recovers it.
3. **Known crystals.** 50 experimental CSD structures (Z′ = 1, ordered, R ≤ 10%) of Day-set molecules (none is in
   pool v1, so none was fitted; `structures.py`): relaxed from experiment by MACE-CSP, FIT and tuned (volume change),
   and the MACE-CSP-relaxed structure round-tripped as in 2.
4. **MACE-CSP defence.** (a) Its energies on the Day group's structures against their DFT-corrected energies
   (B86bPBE+XDM via their NNP), FIT+DMA as the reference model, 20 molecules in the NNP's training set; (b) the
   within-molecule agreement with UMA-m and the cross-molecule smoothness of
   `docs/results/mace-csp-transfer-2026-11-23.md`, drawn as figures.

Proposed pass criteria (not yet owner-agreed): tuned beats FIT on held-out RMS below 10 kJ/mol; round trip keeps at
least 90% of held-out MACE-CSP minima and every molecule's lowest; at least 90% of known crystals kept.

## Not covered

Z′ > 1; flexible conformers; molecules outside pool v1's chemistry (C, H, N, O, F); whether the tuned field's
recall advantage, if any, survives a full search (the dropped comparison).
