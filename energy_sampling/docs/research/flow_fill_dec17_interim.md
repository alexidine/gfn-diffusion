# Fill kernels on the many-basin toy with its real flow: interim read (2026-12-17)

*Observation, not policy. One seed, MLE fits only; the grid is incomplete (6 of 20 runs; 5 finished, 1 cut off).
Battery: `D:/crystal_datasets/local_runs/flow_fill_dec17/` (README there holds the design, the predictions written
before results, and the review log). Harness: `analysis/basin_fill/flow_fill.py` (commits 9940e65d, c1c62f60, local).
Background and earlier results: `docs/design/store_sensor_kernel_dec17.md`.*

## 1. What the grid asks

Which local kernel fills thermal basins fastest per energy call, when the model is the production spline flow shared
across many basins? Agreed stopping rule: if plain MALA comes within 0.05 of the best model-informed kernel on outer-band
coverage at 64 and 256 calls per basin, under both fits, adopt MALA, keep the curvature-ratio readings as a diagnostic,
and move on to the conditional problem.

**Target.** H3-24: 24 circular coordinates, 72 basins (6 majors x 4 metas x 3 nested minima), per-axis widths 1-25
sigma_min. The basins are strongly anisotropic, up to 25:1 in width (625:1 in curvature).

**Start.**
- Store: each basin minimum (the search-minimum analogue) plus 64 production-law noisings of it (log-uniform radius
  0.19-7.7 sigma_min).
- Model: the toy's own MLE phase on those noisings.
- This reproduces the production island: 99.9% of the starting rows sit in each basin's innermost energy quarter.

**Loop.** Each round gives every basin 4 children, drawn from parents chosen uniformly among that basin's rows. A child
above anchor + 25 kT is paid for and discarded. The flow then takes 25 Adam steps on the store, by MLE or by TB
log-variance. The budget is 256 calls per basin. Every proposed point costs one call. The parent's energy and force
are free (paid when it was stored), as is the starting store (identical for all arms).

**Kernels.**

| name | what it does |
|---|---|
| prod | production two-point ray (toy `curv_kick`): random x direction, trial at 0.19-7.7 sigma_min, second point on the same ray at r2 = sqrt(2 eps / kappa) with kappa the curvature the trial measured (parent's slope removed) and eps ~ chi2_24 / 2; 2 calls per ray |
| mala | MALA proposal on R in x, identity metric, step adapted per basin to 57% acceptance; every in-window child breeds |
| lat | random latent kick x' = f(z + l u), step adapted per basin |
| lgrad | normalised latent residual gradient x' = f(z + l g/abs(g)), g = (dz/dx)^-T (grad log R - grad log q) |
| lgrad2 | lgrad's trial, then prod's second-point rule along the straight x chord through it; logs the curvature ratio lambda per ray |

**Readout.** Coverage of each basin's energy quartile (q1 inner ... q4 outer), counted only from store rows in that
same quartile, pooled over the 72 basins. 1 means as good as 256 exact draws per basin.

## 2. Before any result: review and calibration

An adversarial review of the harness confirmed one invalidating defect and five biasing ones, all fixed before the grid:
- **Invalidating: coverage scoring.** Each band was scored by store rows of any energy, so a store at half the thermal
  width beat an exact store in every band. Now each band is scored only by rows in that band.
- MALA alone bred only from accepted children.
- The gradient kernels' step rule pushed past the residual's peak.
- lgrad2's second point assumed a quadratic profile along the latent ray, where the energy is not quadratic.
- The lambda readout counted negative curvatures as islands.
- bf16 layers made the flow's forward and inverse maps disagree.

Exact-store calibration (truth draws fixed; 3 store seeds per size):

| exact draws per basin | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| outer-quarter coverage, pooled | 0.09 | 0.18 | 0.34 | 0.61 | 1.00 |

The spread between store seeds is at most 0.01 at every size, so differences of a few hundredths are resolvable and the
0.05 margin is meaningful.

## 3. Results so far (seed 0, MLE fits)

Outer-quarter coverage (q4, pooled over 72 basins) and the share of calls above the window. One seed; read the exact
row as the reference:

| kernel | q4 at 64 calls/basin | q4 at 128 | q4 at 256 | wasted calls | rows in inner quarter at 256 |
|---|---|---|---|---|---|
| exact draws (reference) | 0.34 | 0.61 | 1.00 | - | 25% |
| prod | 0.20 | 0.35 | 0.58 | 9% | 59% |
| lgrad2 | 0.13 | 0.22 | 0.37 | 14% | not tabulated |
| mala | 0.00 | 0.02 | 0.08 | 0% | 92% |
| lat | 0.01 | 0.03 | 0.06 | 6% | 97% |
| lgrad | 0.02 | 0.03 | 0.05 | 6% | 97% |

prod refit by TB (partial, cut off by the freeze): 0.18 at 64 and 0.34 at 128, the same as under MLE, as predicted for a
kernel that never reads q. No basin's model mass drained in any MLE run (q mass / p mass < 0.1). The TB start had 10
drained basins before any fill.

**Island sensor** (lgrad2, rays with both curvatures positive): median lambda 0.07 at 64 calls, rising to 0.11 at 256.
It reads the store as an island throughout and creeps up as basins fill. The energy curvature was non-positive on 10% of
rays and q's curvature on about 50%: q's one-sided curvature along a chord is noisy.

Against the predictions written before the run:
- prod beat its prediction (0.58 against 0.3-0.5).
- mala and lat fell below theirs (lat 0.06 against 0.2-0.4).
- lgrad2 did not beat prod, as had been predicted.

## 4. What the numbers mean (mechanisms)

**Why the production kick wins: per-ray length from measured curvature.** The second point's distance comes from the
curvature along that particular ray. A ray along a soft axis gets a long step and a ray along a stiff axis a short one,
so the kick sizes each direction from its measured curvature without any metric. On 25:1 basins this is what matters.

**Why MALA failed here when it won in the single-basin toy.** It is working as designed: its step settled at 1.3-1.5
sigma_min with 59% acceptance. That step is set by the stiffest axes, about 1 sigma_min wide, while the widest axes are
up to 25 sigma_min. MALA also gets very few successive steps. Parents are drawn uniformly from a growing store that
starts with 65 rows per basin, so a row's expected depth (steps from the starting store) is about
ln((65 + 256) / 65), roughly 1.6, not 64. (Correction 2026-12-17, from an outside review: the first version of this note
assumed 64 generations. The depth estimate is analytic; parent links are not logged.) A diffusive kernel can make only
one or two steps from the core. A kernel that reaches the thermal shell in one jump can fill it, and prod's second
point does exactly that. The single-basin MALA was a different arm:
- its step shape was q's covariance, i.e. preconditioned;
- its basins were milder, about 6:1 in width.

Here no global metric exists: one covariance across 72 basins on a torus is meaningless. "MALA is trash" therefore
means unpreconditioned MALA on harsh anisotropy. The design note should have flagged this as a different arm. A
diagnostic arm with each basin's exact widths as MALA's metric (an oracle) would show whether the metric is its only
problem.

**Why the latent kernels cannot get out.** The flow maps latent volume to q-mass: a latent region of volume v carries
q-mass v. Under MLE, q's mass outside the island is tiny, so the outside is a tiny sliver of latent space, and random or
gradient latent steps land in proportion to latent volume. lat's step grew to its bound (half the latent cube) at 54%
acceptance, and 97% of its children still landed in the inner quarter: large latent jumps just move to another part of
the island. lgrad only adds a direction; it cannot change where the latent volume sits. lgrad2's gain over lgrad
(0.37 against 0.05) comes entirely from prod's second-point rule. Its latent-gradient trial direction does worse than
prod's random x direction (0.37 against 0.58).

## 5. Discussion: helping the latent methods get outside

No latent re-parametrisation fixes the volume argument: q itself has to know the outside exists. The only free
information about the outside is the force at each stored row. If q is too sharp, its slope at a flank row is too steep,
and score matching on stored forces (a fit term |grad log q - grad log R|^2) corrects exactly that, widening q along the
soft directions at no energy calls. The latent kernels would then inherit a physically shaped q. This connects to:
- test B (score matching sped the energy-fit bootstrap by about 20% in calls to half-fill);
- the owner's 2026-12-17 direction that a real exp-6 store is rebuilt with local physical forces on every anchor.

Proposed arm, not yet run: fit "MLE + score matching on stored forces", with lat, lgrad, lgrad2 and prod as the
control. Prediction: the latent kernels improve substantially, possibly past prod. A second readout is whether score
matching alone shrinks the islands in q's per-basin mass and width, which bears on why it never visibly helped in
production.

A later option needs temperature conditioning: map an anchor through z at temperature T and back out at a hotter T',
x' = f_T'(f_T^-1(x) + dz). The flow then expands the basin along the directions it has learned are soft (close to
temperature-steerable flows, Dibak et al. 2022). It only works if q has learned how basins widen with T, which TB with
temperature conditioning teaches and MLE does not. The toy has no temperature conditioning.

## 6. Status

- The machine hard-froze at about 13:50 and rebooted at 14:04. Windows logged an unclean shutdown and no driver error.
  The grid was the only heavy GPU job, and its fill loop had no GPU duty cap. The harness now sleeps after each round so
  that work is at most 50% of wall time.
- Remaining: 14 runs (prod under TB rerun from scratch, the other TB arms, all of seed 1) plus the seed-1 model start,
  about 3 hours at the cap.
- Optional additions: the MLE + score-matching fit (4 runs per seed) and the exact-width MALA diagnostic (2 runs).
- Nothing is running; resuming waits on the owner.
