# Toy convergence ladder: a solvable conditional target for learning to train

*Status: plan, adopted by the owner 2026-11-30 (this note records the agreed design; it carries no code authority).
Owner of the work: a dedicated session. Measurements land under `docs/results/` or `docs/research/`, not here.*

## Why

The crystal TB runs cool the policy too slowly and overfit or forget modes before converging, and every cluster
round trip costs 1-2 days on a now-contested queue. A solvable conditional toy with exact answers lets loss, gradient,
architecture and schedule ideas be screened locally in 5-10 minutes per model, with only survivors sent to the
cluster. The aim is a systematic ladder from ultra-simple to crystal-like difficulty, not one more toy.

What the crystal work has already shown (2026-11-29/30; one seed each, cluster arms `overfit_nov29`, `overfit_nov30`,
`pool4_nov29`), which the toy should be able to reproduce before it is trusted:

- **Overfit floor** (a fresh flow fitted to 50 conditions' stored rows by condition-grouped bwd VarGrad alone): the
  floor sits in the steep, high-energy rows far from each basin's minimum; it grows faster than log R's spread (end
  loss as a share of untrained: 8% at half the spread, 12% at the reference, 15% at double); dropping rows above 5 kT
  lowers it most and stops held-out damage. Batch 400 (vs 100), a held-then-decayed LR, and Fourier input features with
  random-initialised weights lower it; spline bins, free knot derivatives, depth and a lower final LR do not.
- **TB entry** (pooled VarGrad from an MLE checkpoint): gains come while the ramping LR is below ~5e-6 and partly
  reverse once it reaches its target (2.5e-5); 4x that LR loses the most. Being tested on the cluster (`pool4_lr_nov30`).
- **Capacity** (how many conditions one flow can serve) is being tested on the cluster (`overfit_cap_nov30`).

## Target

N-dimensional state, each dimension bounded (a box) or circular, conditioned on a continuous vector c of dimension
d_c (no space-group analogue yet):

    E(x | c) = -T log sum_m w_m(c) N(x; mu_m(c), sigma_m^2)      (wrapped normals on circular dims)

- mu_m(c): smooth random functions of c (e.g. random Fourier features of c); their frequency is the **condition
  smoothness** dial.
- **Dials:** M modes (ruggedness), sigma (sharpness: the log R contrast inside a mode), N, d_c, condition smoothness,
  mode weights' spread.
- **Exact:** log Z(c), samples from p(x | c), and each mode's mass. Keep box modes away from the edges (or truncate
  and normalise numerically) so the closed form holds. Rougher landscapes (added ripples) lose exactness: hard end only.

## Prior (owner's recipe)

1. N_c conditions (some held out entirely).
2. M_s samples per condition, drawn from the true density.
3. Noised (kicks).
4. These are the anchors: the stored rows MLE trains on and TB's stored share draws from.

Dials: N_c, M_s, noise scale.

## Protocol

MLE on the anchors until a trigger (held-out NLL stops improving), then TB with the real losses. Every change of LR
ramps (never a jump).

## Model and training knobs

Conditional autoregressive spline flow on the N dims, condition = the vector c, conditioner = an FC (MADE-style)
network; no prefixes, no atom encoder. Knobs: width and depth, bins, LR schedule, batch, loss choice (condition-grouped
VarGrad, pooled VarGrad with a stored share, TB with a learned level), stored share, MLE trigger.

## Fidelity rule (learned from the summer toy)

`bench/surfaces.py::EquilibrationGame` (2026-08) looked like the real stage but was not: its coupling and buffer roles
were missing (memory/history: equilibration toy fidelity gap). So the toy **imports the real pieces** rather than
re-implementing them: the spline flow (`models/spline_flow.py::ConditionalLatentFlow` or the `energies/prior_flow.py`
blocks with `_MADE` / `_ContextMADE`), the losses (`gflownet_losses.py::condition_grouped_empirical_z`,
`::pooled_condition_vargrad`), the stored-share mixing and the LR schedule shapes, inside a thin fast loop instead of
`train.py`. Any winner gets one confirmation run through `train.py` with a toy energy before it goes to the cluster.

## Readouts (curves and end values)

- KL(p || q) per condition (exact samples from p).
- Mass on each true mode, split into modes the prior covered and modes it did not: mode forgetting vs discovery.
- log Z(c) error (the level head or the VarGrad centre against the closed form).
- The same on held-out conditions.
- Wall time and steps to a target KL.

## Ladder

Each rung must converge (KL below a set bar) in under 10 minutes on the local GPU, or be explained, before the next:

0. 1-D, one mode, d_c = 1: must converge almost exactly (the harness check).
1. More modes (M = 2, 4, 8).
2. Sharper modes (sigma down: more contrast, the crystal floor's regime).
3. More dimensions (N = 2, 4, 8, 12; mixed bounded and circular).
4. Higher d_c and rougher conditioning (less smooth mu_m(c)).
5. Fewer, noisier anchors (N_c, M_s down; noise up).

On each rung, vary one knob at a time against that rung's control.

## Compute rules

Local GPU is shared: cap at 40% of its memory, run several small toys at once rather than one large one. Checkpoints,
if any, go under `D:/crystal_datasets/local_runs/<battery>/`, never the C: scratchpad. Ask the owner before anything
long or compute-heavy.
