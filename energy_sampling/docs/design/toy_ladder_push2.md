# Toy ladder, push 2: a working model of TB after MLE, and the experiments that test it

*Design note (proposal), 2026-12-01. Not policy. Evidence: battery record
`docs/results/toy-ladder-tb-diagnosis-2026-12-01.md` (dx1-dx9, code `4a3efc0c`); harness `analysis/toy_ladder/`. Numbers
marked (re-read) were computed after the record from its own logs (`D:/crystal_datasets/local_runs/toy_ladder/`) by the
plan's review (workflow push2-plan-critique, scripts under the session scratchpad); they are leads, not record values.
"S" below means supported on the record's single target family (N 4, M 4, isotropic sigma 0.02, d_c 1, smooth
conditioning, 64 conditions x 32 anchors, one MLE start per setting, 1-2 TB seeds); "H" consistent but untested; "O"
open.*

## 1. The working model

### 1.1 The gradient

Per condition c, rows x_i (q's own draws, and stored rows), u_i = log R(x_i | c) - log q(x_i | c), a level L_c in the same
units (log Z-like), huber psi with knee beta (stored rows) or beta_fwd (q's draws):

    loss_c = sum_i h(L_c - u_i),     grad_theta = sum_i psi(L_c - u_i) grad_theta log q(x_i | c)    (detached L)

Descent raises log q where u_i > L_c (q short of the level) and lowers it where u_i < L_c. For the in-graph `mean` centre
each coefficient carries an extra -psibar_c.

Split a stored row's offset d_i = L_c - u_i into (L_c - log Z) + (log q - log p)(x_i). Inside the knee:

- **Residual fitting**, (log q - log p)(x_i) grad log q: zero at q = p for any row distribution. Unbiased.
- **The lift**, (L_c - log Z) sum_i grad log q(x_i): maximum likelihood on the stored rows' own distribution rho, with
  weight -(L_c - log Z). On q's draws the same term is zero in expectation (score identity) and only adds noise.

**So the stored side pulls q towards rho, with a weight set by how far the level sits below log Z.** This one term
predicts the record's width and weight biases from the row construction alone:

| stored rows rho | where the lift pulls q | observed q width s/sigma, end (re-read, from q's median log p) |
|---|---|---|
| exact draws of p | to p (unbiased) | 1.06-1.12 |
| draws kicked by eps (2.5 sigma) | to p convolved with the kick (too wide) | 1.2-1.25; ~1.65-1.7 with knee 40 + share 0.5 |
| one row at each found mode's centre | to point masses (too narrow: d log q(mu)/d s = -N/s) | 0.84-0.86, flat from TB step ~850 (biased, not slow) |
| one row per found mode, unequal p weights | to equal mode weights | small modes (p < 5%) end at 1.2-1.7 x p's mass on centre-row arms; exact-row arms with a bound end at 0.55-2.0 x, kicked rows at 0.05-0.41 x (step A; rests on 11 condition-modes, one seed: weak) |

Centre rows do carry width information (residual N log(sigma/s) at the centre), and q's own draws see width too
(reverse-KL gradient N(s^2/sigma^2 - 1) per unit log s). Both are weak near s = sigma; the lift on centre rows is not,
and it wins.

### 1.2 The level, i.e. the size of the lift

- `fwd_mean` (the recipe): L_c = the mean u of the group's own draws, detached, so L_c - log Z = -(batch KL(q‖p)).
  Its expectation is -KL(q‖p), but the mean over 16 draws is ghost-driven: median offset 0.3-2.7 nats, 90th percentile
  10-36 nats. At TB entry 74-87% of stored rows sit past the knee (pull = the knee, 10); in the hold the expected pull
  E[clip(d)] is 1.5-4 nats against J = KL(p‖q) + KL(q‖p) = 5-7. 18-35% of groups carry a ghost and those carry most
  of the lift (re-read, dx7 S_B_fwdknee2_exact).
- On q's own draws, knee 2 against that ghost-dragged mean is a saturated sign split (bulk raised, tail lowered) for
  most of the run, not a ranking; it becomes VarGrad only once most draws fall inside the knee.
- `mean` (the reference): L_c = the pooled mean in the graph; with 16 draws + 4 stored rows, stored rows sit 0.8 of the
  gap from it, plus the common -psibar from clipped tails. A normalized flow has no "lift without transfer"; the
  difference from `fwd_mean` is the offset size and the -psibar coupling.
- `loss tb` (per-row TB): the head is trained by the TB huber loss itself, so it settles at a robust location of the
  pooled u, below log Z by about q's median residual: a smaller, tail-insensitive lift, not zero and not random. Its
  error was 8 nats at TB entry, 1.5-3.7 in the hold (re-read).
- An exact level L = log Z still lifts exact stored rows by KL(p‖q) on average; only L = log Z + KL(p‖q) gives no
  systematic lift.

### 1.3 Where rows sit, and the starts

In N isotropic dimensions, exact draws sit (N/2) chi-square-scaled below their mode's peak (mean N/2, median ~0.42 N),
a kicked exact draw (N/2)(1 + eps^2/sigma^2), a kicked centre (N/2)(eps/sigma)^2. In this toy every mode is isotropic,
so exact draws and harmonic (Laplace) draws at the centre coincide, and energy rise and eps/sigma are the same axis.

MLE on kicked rows fits p convolved with the kick, so every battery start enters TB **too wide**: s/sigma ~2.7 on S_B,
explaining 2.24 of its 2.54-nat MLE-end KL (with the meta pilot's 0.05 N floor). TB's first job there is narrowing.
The crystal's MLE rows are minima kicked mostly sub-thermally, so the crystal enters TB **too narrow at the minima, with
tails**. No battery start has that shape.

### 1.4 What the crystal stores today (read-only trace)

TB's stored side draws CHILD rows only: kicks of search minima (descent states), a uniform direction in the FD
identity metric (every coordinate in A) at radius 10^U(-2, -0.375) A (`train.py` ~9806-9820; `noised_prior.metric_kick`;
growth kicks via `physical_kick.kick`). Anchors (minima) are never stored rows; nothing thermal is. Measured scale
(step A, P-1 eLJ pilot, rough): an isotropic 0.39-0.42 A step matches a 12-D thermal draw in energy, so child radii are
0.026-1.08 (median 0.17) of a thermal radius; child rise P10/P50/P90 = 0 / 0.20 / 3.61 kT, 72% within 1 kT. Current
stage (pool4_nov29 pv_r25): ~1000 conditions x 2 fresh rows per step; 1000 stored children on ~500 of them, subsampled
to 667 (share 0.25); knee 40, centre `mean`; **~56% of groups hold no stored row** (2-draw VarGrad); ~4000 energy calls
per step (2000 fresh + 2000 growth kicks). `pv_r25_fwdmean` ran `fwd_mean` with knee 40 on both sides (the toy's
S_B_fwdmean); its knee share 0.012 vs 0.004 (sides mixed). mk_dev has no `pooled_beta_fwd`. Log R compression (250
nats below the prior max) is armed but inactive on these runs (active share ~1.5e-5). pool4_lr_nov30 (base = MLE LR
1.25e-4): gains at <= 0.04 x; reversible dips from ~0.06-0.2 x, scaling with LR; stepdown and decay end best. The toy's
TB LR 3e-4 is 0.3 x its MLE LR, i.e. in the crystal's dip range. Crystal basins are anisotropic; the Hessian-shaped kick
(`live_kernel 'basin'`) exists in code but is not on pv_r25's route (`live_kernel: physical`).

By section 1.1, those rows pull q towards sub-thermal blobs at minima (too narrow) and towards equal basin weights,
with a weight set by the level.

## 2. Desiderata, each with its readout

| # | desideratum | toy readout | crystal readout today |
|---|---|---|---|
| D1 | support: finite q mass on every mode (MLE; TB does not create modes) | lost modes at MLE end | eval_bwd/mle_anchors (anchored modes only) |
| D2 | weights match p, including the many small basins | mode-mass error; lost modes; q/p mass on modes with p < 1% and < 5%; deficit on the top mode | none |
| D3 | width (within-mode shape) matches p | s/sigma per coordinate class (from exact draws' residual by radius); width-implied share of KL | none |
| D4 | bounded on-policy influence | ghost share by TB step; first-side share past the knee | fwd/logw_std_within, pooled_knee_frac (mixes sides) |
| D5 | a level with a known lift | stored-row offset quantiles d = L - u; signed head error | head vs IS estimate |
| D6 | speed in energy calls | calls = fresh draws + newly scored stored rows (+ ghosts wasted) to a KL/N bar that stays crossed | MLIP calls to a held-out bar |
| D7 | conditional generalization from few conditions and few minima | held-out KL and lost modes; lost-mode runs in c | held-out conditions |

## 3. Mechanisms

| id | mechanism | status | evidence | test |
|---|---|---|---|---|
| M1 | stored rows at mode cores are the only restoring force on lost mass | S | no stored rows 174-188 lost; exact 0; core deficit vs lost Spearman 0.94 | - |
| M2 | the stored side pulls q towards the stored-row distribution with weight = the level's lift (section 1.1) | S for widths (exact/kicked/centre ordering, re-read); H for weights | table in 1.1 | E2, E3, E4 |
| M3 | the excess tail dominates loss and variance; a first-side knee bounds its gradient (not its effect on the `fwd_mean` level) | S | knee 2: 0 lost vs 23-30; tail 15-18% at TB entry, 1-2.5% late | E4 |
| M4 | at a held TB LR, KL plateaus at a noise floor | S | hold-phase KL, knee arms: 1e-4 0.35-0.43, 3e-4 0.53-0.55; tail-drop: 3e-5 0.40, 1e-4 0.33, 3e-4 0.50, 1e-3 0.94; all end 0.19-0.25 | E8 |
| M5 | kicked rows hurt only where the lift and LR are large: at LR <= 1e-4 or 4x256 they lose <= 3 | S | dx2, dx3 | - |
| M6 | the size and tail of the lift, not its presence, decides mode loss vs over-pull | H | `fwd_mean` (mean lift) works; `loss tb` (median lift, 8-nat head error early) and `mean` (0.8 x gap, -psibar) lose modes with kicked rows | E4 |
| M7 | MLE's kick sets TB's starting width; starts too wide and too narrow need different things from TB | H | sigma 0.05 starts with ~1 sigma kicks end better (0.22 vs 0.43-0.49; one start each) | E1 |
| M8 | capacity (the 4 x 256 package) lowers the floor and speeds TB per call | S for the package; width vs depth not separated | 0.08 vs 0.21; first crossing 250 vs 750-1250 steps (one seed) | E8 |
| M9 | TB reweights from p-weighted rows; from one row per basin it is pulled towards equal basin weights | S / H | S_eq exact 0.144 -> 0.022; centre rows: small modes over-allocated (1.1 table) | E3 |
| M10 | the condition encoder patches support across conditions | S at d_c 1 | 2-of-4 anchors: 78% of uncovered mass placed at MLE | E6 |
| M11 | anchored conditions carry TB's restoring force to unanchored ones through the shared network | O | none (only anchor-free arm: no stored rows anywhere, 174-188 lost) | E6 |
| M12 | re-noised policy states can restore width but not lost mass | H (from M1) | none | E7 |
| M13 | on anisotropic basins, Hessian-shaped stored rows match exact draws; isotropic kicks at matched rise do not | O (toy cannot tell) | none | E5 |

## 4. Push 2

The recipe (exact rows, `fwd_mean`, `beta_fwd` 2) is the **oracle ceiling**: it has no crystal analogue. Each block also
carries a **crystal-shape control**: 2 fresh + 2 stored per condition, share 0.25, knee 40, centre `mean` (pv_r25), and
its twin with `fwd_mean` + `beta_fwd` 2, with stored rows built the crystal's way where the block allows. Readouts on
every arm: D1-D6, stored-row offset quantiles, calls to a KL/N bar. Seeds: 2 TB seeds (knee arms resolve ~0.05 nats
end-window KL); 3 where lost modes are the readout; a second MLE seed on the first block's key arms. Arm cost from the
battery: ~5 min per 4000-step TB arm at 3 in parallel (8.5 on 4 x 256), MLE start 1-1.5 min; arms longer than 4000
steps or at N >= 8 pass `max_minutes` explicitly.

**A. Zero compute (existing logs).** s/sigma for every dx arm; small-mode allocation from per_mode.jsonl; stored-row
offset distributions; calls-to-bar for every arm; the pool4_nov29 pv_r25 / pv_r25_fwdmean knee stats and group shapes,
and pool4_lr_nov30, on the crystal side; the crystal store's child-row energy-rise histogram.

**B. Harness code.** Score TB's own stored rows in parity/metrics (today the st_* readouts score MLE's rows); stored-row
offset quantiles and per-side knee shares; per-coordinate width by radius from exact draws; `tb_rows centres` + k kicked
copies with a kick-radius law (fixed or log-uniform); a crystal-like MLE start builder (minima kicked log-uniformly,
sub-thermal: start S_c, too narrow with tails); level options (L = log Z + kappa, group median, own-draw
log-mean-exp, head on 2 draws); per-row sigma (anisotropy) and Hessian-shaped kicks; an unanchored-condition fraction;
per-row stored weights; log R compression; the crystal-shape arm. One test per option. ~half a day, no GPU.

**E1. Starts (M7).** S_c (crystal-like, too narrow) beside S_B (too wide), and S_B-like starts with MLE kick
eps/sigma in {0.33, 1, 2.5}. Arms: oracle, crystal-shape pair, centres + kicks. Decides whether the crystal's
sub-thermal MLE kicks are a problem in themselves. ~1 h.

**E2. Stored-row width x knee (M2).** Centres + 32 kicks per centre at stored width w/sigma in {0.5, 0.75, 1, 1.25,
1.5} (w/sigma 1 must reproduce the oracle within seed spread, else pool size or weighting matters); exact rows kicked at
eps/sigma {0, 1}; crystal's log-uniform law matched to its measured rise histogram; each at stored knee 10 and 40, share
0.5, plus knee 40 at share 0.2. From S_B and S_c. Decides kick size and the knee for the crystal's stored rows, stated as
rise per degree of freedom with its knee. ~1.5 h.

**E3. Basin weights (M9).** M 16, weight_spread 4 (most basins under 1% of mass), equal anchors per basin: centre rows
windowed at 10 nats above each condition's best; the same with each row weighted by its basin's Boltzmann mass (known on
the crystal from the minimum's energy); oracle. Decides whether one-row-per-minimum stored rows need mass weights. ~45 min.

**E4. Level (M3, M6).** Exact or crystal-form rows with the first-side knee; L = log Z + kappa for kappa in {+KL(p‖q)
(no lift), 0, -1, -5}; group median; own-draw log-mean-exp; the head trained on 2 draws; `fwd_mean`. Readouts: end KL,
mass error, s/sigma, small-mode allocation, offset quantiles (lost modes read 0 on every exact-row arm, so they cannot
decide here). Decides the crystal's loss centre given that it fits a Z(c) head anyway (emp_z; level_group_logits), and
whether the recipe needs the ghost-driven lift or a steady one. ~40 min.

**E5. Anisotropic basins (M13).** Per-row sigma, stiff/soft ratio 10; exact draws, Hessian-shaped kicks, isotropic kicks
at matched median rise; s/sigma per row class. Decides isotropic vs Hessian kicks for the crystal's noised rows. ~40 min.

**E6. Conditions, minima per condition, unanchored conditions (M10, M11).** Found basins per condition {1, 2, 4} x
conditions {16, 64, 256} at fixed TB visits per condition, crystal-form rows; TB also on unanchored conditions at share
0 / 0.5 / 0.9, read separately on anchored, unanchored and held-out conditions; one extrapolation hold-out; then d_c
1/4 x smooth 1/3 (2 x 2) on a thinned grid, two target seeds. Reports each cell's TB gain over its own MLE end. Decides
how many conditions need minima when TB runs everywhere. ~2.5 h.

**E7. Re-noised policy rows at matched calls (M12).** On a start where 30-50% of conditions have no anchors: (a) anchors
dropped after MLE, stored side = previous-step draws re-kicked at ~sigma (k per condition); (b) the k calls spent as
extra fresh draws instead; (c) anchors + re-noised rows. Prediction from M1: (a) fixes width, not lost mass. Adopt only
if (a) beats (b) on unanchored conditions at equal calls. ~1 h after code.

**E8. Speed and dimension (M4, M8).** N 8 and 12 at sigma 0.02, M 8; oracle and crystal-shape pair; 4 x 64 and 2 x 256
to split capacity; LR read as hold-phase KL and as a step-down schedule (dip onset, reversibility) in multiples of the
MLE LR, including ~0.03 x; calls to KL/N bars. ~2 h.

Not planned: a score-matching loss (spline second derivative; nov19 doses hurt). Force information enters instead as
Hessian-shaped rows (E5) and as a diagnostic readout of grad log q - grad log p at shoulder rows.

**Order.** A and B first (no GPU). Then block 1 = E1 + E2 + E4 (~3 h): they decide the crystal's stored-row
construction and loss centre. Block 2 = E3 + E5 (~1.5 h). Block 3 = E6 + E7 (~3.5 h). Block 4 = E8 (~2 h). Each block is
read before the next; each needs its own go.

## 5. What each answer changes on the crystal side

- E1, E2, E5: how TB's stored rows are built (children's kick law and shape, or minima plus thermal / Hessian draws) and
  the stored knee (pooled_beta 40 today), chosen together.
- E3: whether stored rows from minima need per-basin mass weights.
- E4: the pooled centre (`mean`, `fwd_mean` + `pooled_beta_fwd`, a steady offset, or a head), given the head exists.
- E6, E7: how many conditions need search minima, and whether re-noised policy rows earn their calls.
- E8: whether capacity is the cheapest lever per MLIP call, and the shape (not the value) of the LR response.

Transfer runs only through the crystal-shape columns; the oracle sets the ceiling.
