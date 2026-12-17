# Store sensor and local noise kernel: where the work stands (2026-12-17)

*Status: narrative summary and proposal, not policy. Numbers are observations from toy runs (records named below), each on
1-3 seeds. Owner remarks are quoted with dates. Companion notes: `docs/design/store_walker_selection.md` (method selection,
2026-12-16), `docs/wiki/row-store.md` (what the store code does; Owner choices).*

## 1. Why this work exists

The Boltzmann sampler is a conditional normalizing flow q(x) with an exact density. On-policy trajectory balance (TB) or
reverse-KL training collapses onto a few modes, so coverage is carried by a **store** of high-reward states that must be
built and actively managed. For unconditional problems the store can be brute-forced over the whole support (with
noising still added against overfit). For conditional problems it cannot: the conditional support has to come from a
network of samples across conditions, with maybe one to four stored anchors per thermal basin, and the basins themselves
are often not sharply defined.

The failure this work targets is the **probability island**: the store's rows sit in a small part of a thermal basin, and
q becomes sharp there. It happens two ways:

- *Overfitting*: MLE (or TB) fits the stored points too tightly. The TB form: the residual is driven to zero on the
  stored rows while the surroundings stay badly miscalibrated.
- *Correct fit to concentrated data*: the fit is honest, but the data occupy only part of the basin. Equally harmful.

If the island is sharp enough, the basin as a whole can get vanishing probability under q, and then nothing on-policy
ever revisits it. Raw draws from q cannot thermalize what q never samples, so some deliberate local supersampling is
always needed.

The owner's goals (restated 2026-12-17):

- **G1, a sensor** that says which anchors are islands, under MLE or TB, and that fires in both cases above.
- **G2, an efficient local kernel**: noising draws that are not wasted, with steps shaped by the local, anisotropic and
  anharmonic geometry. In high dimension that probably needs gradients of E or of q.
- **G3, a way to put samples into an island's surroundings** (local noising, widened draws, anchored latent draws).
- **G4, management**: with sensor and kernel, monitor and certify every anchor, individually and in aggregate.

The constraint is cost in energy calls (an ML potential in production; exp-6 stands in today). The owner's standing
rules: no long Monte Carlo chains on every anchor, though short append-only walkers are allowed (2026-12-16); exploration
of a whole condition is a separate problem from filling one basin around its anchors (2026-12-16); islands must be large
enough in the first place "to not be ignored or overfit (and then ignored)" (2026-12-16).

## 2. The first sensor: the fresh-child deficit (`toy_ladder`, Dec 15-16)

**Idea.** Every newly kicked row x comes with its energy, so d = log R(x) - log q(x) is free. Average d per basin (an
exponential moving average) and compare each basin with the condition's median. A basin whose fresh children score high
d (R above q) is one q underweights. `fresh_boost` then sends extra kicks there.

**Result** (H3-24, the 24-D many-basin toy, one seed per arm; batteries `toy_ladder_fs_dec16` and `toy_ladder_fp_dec16`):

- On a store whose basins were mis-weighted, the sensor ranked starved basins well (Spearman +0.62 to +0.80).
- With a narrow kick it **inverted** (Spearman -0.17 to -0.65).
- Reading the same sensor on separate probe rows at the full kick width, with training unchanged, restored it (+0.31 to
  +0.52). So the inversion was the sensor's own kernel, not the idea.
- Boosting kicks toward flagged basins helped on the mis-weighted store (2 drained basins against 7 at step 11,000),
  harmed with the narrow kick (26 against 18-19), and on a healthy store spent 28% more calls on noise.
- A code-level cause of the narrow failure: the second point of the production three-point kick is capped at 3 sigma
  (`CURV_CAP`), against a 24-D thermal radius of about 4.9 sigma.

**Why it can invert** (derived afterwards). For a kick of width sigma, the expected reading is
d(anchor) + (sigma^2 / 2) * trace(curvature of log q - curvature of log R). The first term is the anchor's level (q's
offset there), which training largely removes; the second is the island signal, and it only dominates when the kick is
wide. A narrow kick reads mostly level and noise.

## 3. Zero-call sensors from stored forces

Two identities hold under the true density p and can be checked on stored rows without new calls: the mean force is
zero, and per direction the virial ratio is 1 (configurational temperature, Rugh 1997). On the single-basin toy they
detected a half-filled basin (z about 2.7 at 256 rows; cosine 0.65-0.74 toward the empty side) and an over-narrow store
(virial 0.46-0.48 for a 0.7x store), but failed on the funnel. They need rows assigned to basins, no crossings, and many
rows per basin. Owner (2026-12-16): "slightly scared". Kept as readouts only. Separately, the owner decided on
2026-12-14 that no stored force feeds the production kick for now, after exp-6's hard cutoff left autograd slopes off
by a median 0.2-4% (wiki `row-store.md`).

## 4. Kernels on single basins (`analysis/basin_fill`, Dec 16-17)

**Harness.** Single 12-D basins with exact log Z and exact draws: isotropic, anisotropic (stiff/soft curvature ratio
40), banana, crystal-like (walls, softened, sheared), a side lobe 5 sd out, and a funnel. The window is floor + 10 kT.
q is a 4-component Gaussian mixture refit each round. Children are promoted to parents. Readouts are model-free against
exact truth: **outer** = share of the basin's outer energy quarter lying within the covering radius of a full-budget
exact store, divided by that store's share (1 = as good as 1,024 exact draws); **waste** = share of calls landing above
the window. Records: `D:/crystal_datasets/local_runs/basin_fill_dec16/README.md` (predictions written before results).

**q fit by MLE on the store** (owner correction 2026-12-16: "I meant you to update the model with MLE only"). 1,024
calls, 3 seeds, ranges across shapes:

| kernel | outer (1 = exact) | waste |
|---|---|---|
| isotropic / three-point kick | 0.33-0.48 | 24-32% |
| draws from q | 0.10-0.23 | low |
| latent pCN (mixture component frame, Metropolis on R/q) | 0.03-0.07 (widened 0.06-0.11) | low, acceptance 80% |
| deterministic residual drift, eta S (grad log R - grad log q), S = q's global covariance | 0.14-0.18 | 15-22% |
| MALA on R | 0.44-0.80 | 3-12% |
| exact-Hessian Newton step (oracle) | aniso ~1.0; crystal 0.60-0.65; funnel 0.04-0.13 | 6-7%; 37-40%; 98-99% |

Lessons:

- **Anything shaped by an MLE q concentrates.** q copies the store's narrowness, so q-shaped steps stay inside the
  island. Plain isotropic kicks beat every q-shaped step.
- **Gradients of the energy are what helped.** MALA was the best practical kernel. Adding a store-density bias to
  Langevin (well-tempered metadynamics / OPES-explore in form) traded reach for waste: the bias acts as heat, not as
  direction.
- **The Hessian oracle is not the target.** It is near-exact on harmonic shapes and wasteful on walls and funnels; MALA
  nearly matches it on crystal at a quarter of the waste and beats it on the funnel.
- **Choosing parents by q failed.** Weighting parents by R/q hurt (outer down 0.05-0.15). Ranking parents by score
  mismatch |grad log R - grad log q| was neutral, under both MLE and energy-trained q.
- **No practical kernel found the side lobe.** That is exploration, not filling.

**q fit on energies** (TB-like log-variance plus on-policy draws). Here q's own draws nearly matched exact stores
(set-aside grid g2). Adding score matching on forces (test B, g11) cut calls to half-fill by about 20% and raised
final outer from 0.68-0.90 to 0.87-0.97, but those arms also spend on-policy calls; at equal total calls they roughly
tie MALA. The owner notes that score matching has never visibly helped in production; candidate reasons are exp-6 force
errors near the cutoff, the difficulty of fitting a flow's second-order shape, and scores being blind to basin weights.

## 5. The one-line theory that organizes all of this

Take one direction through an anchor. q has width sigma_q along it; the energy allows width sigma_E. Define
**lambda = sigma_q^2 / sigma_E^2** (energy curvature / kT, divided by q's curvature).

- lambda < 1: q is narrower than the energy allows. **Island direction.**
- lambda about 1: calibrated.
- lambda > 1: q is too wide; kicks along it waste calls on walls.

In latent units s (physical offset sigma_q * s): log q = -s^2/2, log R = -lambda s^2/2, so the residual
r = log R - log q = (1 - lambda) s^2 / 2 and its latent gradient is **g_z = (1 - lambda) s**. Consequences:

- **Both island cases are the same statement** (lambda < 1), whether from overfit or from concentrated data, because
  lambda compares q with the energy, not with the data. One sensor can serve both.
- **First-order signals are blind at the anchor.** At s = 0 the residual gradient is zero. Score mismatch only informs
  from parents already off-centre, which is why mismatch-ranked parents were neutral.
- **The island signal is second order**, and the production three-point kick already measures it. With energies at the
  anchor and at the trial and mirror points a +/- r u, the symmetric difference
  [d(a + ru) + d(a - ru) - 2 d(a)] / r^2 = curvature of q minus curvature of E/kT along u. Level and slope cancel, so it
  cannot invert the way the fresh-child reading did. The q side costs no energy calls.
- **Read the worst direction, not the average.** A noised anchor in a stretched basin can be too wide along stiff
  directions and an island along soft ones; an average cancels them.

## 6. The kernel hierarchy (owner, 2026-12-17)

1. **Dumb kernel**: isotropic direction, lognormal length. Inefficient, since the potential is strongly anisotropic and
   anharmonic.
2. **Latent preconditioned kick**: z = f^-1(x), u uniform on the sphere, x' = f(z + l u). The flow acts as a nonlinear
   preconditioner capturing some of the local physical covariance; the step size can be tuned empirically.
   This is neural-transport MCMC (NeuTra, Hoffman et al. 2019; transport-map MCMC, Parno and Marzouk 2018; flow-assisted
   MCMC, Gabrie, Rotskoff and Vanden-Eijnden 2022).
3. **Latent residual gradient**: g_z = J^T [-beta grad E - grad log q], x' = f(z + l g_z / |g_z|), locally a step along
   J J^T grad r. It targets directions of growing relative under-representation, with random latent kicks as the
   fallback where the gradient vanishes.

How the theory above bears on them:

- Rung 2 moves sigma_q * l physically along each direction, so it is short exactly in island directions; one global
  l cannot fix that without overshooting the stiff ones. Expected good under an energy-trained q (lambda about 1),
  poor under an MLE q. Our nearest test (latent pCN under MLE) gave 0.03-0.07.
- Rung 3 has the right sign (outward for lambda < 1, inward for lambda > 1) but is zero at the island centre, inherits
  rung 2's short physical step, and, deterministic, sends repeat draws of one parent to one point. The owner notes the
  last only bites when the same parent is redrawn before q is updated, or several children are drawn from it at once,
  which can happen (for example when a sensor keeps choosing the same worst anchor). Our nearest test (global-covariance
  drift, no noise) gave 0.14-0.18 at 15-22% waste.
- **Adaptive step sizing is the missing piece** (owner, 2026-12-17: "somehow adaptive step sizing is going to be
  necessary for these to pay off"). The proposed rung 4 sets the length per direction from the measured curvature:
  x' = f(z + l u / sqrt(lambda_u)), with u from rung 3 where g_z is not small, random otherwise.

## 7. What sensing costs

The owner is wary of energy calls spent on sensing (2026-12-17). Ways the cost can be made small or zero:

- **The rays are the kicks.** Trial, mirror and second points are stored rows. Sensing costs extra only where they land
  above the window, which the waste readout counts.
- **One stored force per anchor turns every child into a free curvature read.** With the anchor's slope known, a single
  child along u gives the curvature along u from two energies (anchor and child). This needs forces trustworthy enough;
  the 2026-12-14 no-force decision was made under the hard-cutoff exp-6 energy, and the exp-6 envelope now being adopted
  may change that measurement. Owner (2026-12-17): "there is a real world version of this where we have physical grads
  on all anchors". With an anchor force the ray also needs no mirror point (the two-point form), so the free kick
  direction can be chosen purely as a good kick. Owner (2026-12-17): "on real exp6 we would rebuild the store with
  smooth cutoffs and local physical forces", so the grid may include force-based arms.
- **Caveat on "the rays are the kicks"** (owner, 2026-12-17): it holds only "to the extent that the ray states are also
  good kicks". The mirror point is forced to the opposite side of the anchor, so near a wall it is the likely waste.
- **Adaptive step sizing from children's energies alone**, as in adaptive MCMC (Haario et al. 2001; Andrieu and Thoms
  2008): per anchor, raise or lower the latent step until children land in a target energy band above the anchor.
  No extra calls, but it adapts one length per anchor, not per direction.

## 8. Toy-to-production analogy and the next grid

| feature | production (conditional crystal) | single-basin toy | many-basin toy (`toy_ladder`) |
|---|---|---|---|
| dimension | about 12 for rigid Z' = 1, fewer in high symmetry | 12 | 24 |
| anchors per basin at start | 1-4 | 16-256 | many |
| q | one conditional flow shared across conditions; MLE on pre-built noised rows, then TB | a per-basin mixture, refit | one flow over all basins, store-trained |
| basin weights compete | yes | no | yes |
| landscape | exp-6: hard walls, soft cell/rotation, angles | smooth analytic shapes | Gaussian-like basins |
| exact truth | no | yes | yes |

Production entries are from the code and wiki, not measured here.

Owner remarks (2026-12-17): starting from 1-4 anchors per basin is "something like a worst case scenario, as the real
model will have information from neighboring basins & conditions through weight sharing. Still, I think this is a fair
test". On budget: "we don't have to be quite so strict here. In any case, how many calls it takes for the store and/or
model to fill the thermal mass, maybe at different energy bands, is useful info".

Proposed design (not yet agreed):

- `basin_fill` stays the fast mechanism check (does each rung escape a planted island at all, with exact readouts);
  `toy_ladder` becomes the deciding harness (real flow, store, many basins, the production kick code).
- Start from 1-4 anchors per basin, with the MLE q trained on pre-built noised rows around them.
- Readout: calls to fill the thermal mass, per energy band above the floor; plus per-basin mass error and drained-basin
  count; plus whether the lambda reading ranks planted islands.
- Every arm pays its calls, sensing included; model evaluations are free.
- Arms: rung 1; rung 2 with fixed and with adaptive length; rung 3 with and without noise; rung 4; MALA as reference;
  each under MLE q and TB q.
- Predictions before any run: rung 2 good under TB q, poor under MLE q but less poor than in `basin_fill`; rung 3 helps
  only from off-centre parents; rungs with adaptive length beat rung 1 at 16-64 calls per basin; nothing finds unseeded
  basins.

Open: whether exp-6 basins carry shallow sub-minima (roughness) worth adding to the toy shapes; which noising width
makes the MLE island (production's current width is the default).

## 9. Pointers

- Code: `analysis/basin_fill/` (harness, `fill.py`; tests `test_basin_fill.py`), `analysis/toy_ladder/run.py`
  (`fresh_sense`, `fresh_boost`, `fresh_probe_hi`).
- Run records: `D:/crystal_datasets/local_runs/basin_fill_dec16/README.md`; the fresh-child batteries
  `D:/crystal_datasets/local_runs/toy_ladder_fs_dec16` and `toy_ladder_fp_dec16`.
- Store mechanics and owner decisions: `docs/wiki/row-store.md`.
