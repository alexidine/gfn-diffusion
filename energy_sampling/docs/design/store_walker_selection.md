<!-- Status: PROPOSAL (design argument, not policy). Drafted 2026-12-16 by agents for the owner's request to define desiderata, constraints and tradeoffs before choosing a q-informed store kernel. Literature sweep, crystal-basin characterisation and constraint list were gathered by three agents, drafted, adversarially reviewed and revised; spot-checked by hand: long_ctl.yaml (window_kT 10, fwd_rollout_every 5, exp6 envelope null), pool8x6 condition count 269,796, MIPCAS anchor counts. Paper citations not web-verified. Nothing here has been run. -->

> **Owner, 2026-12-16:** decision A answered: append-only walkers do NOT fall under the 2026-12-13 rule (recorded in wiki row-store.md Owner choices). Owner also: walker and model speeds are both under our control; the noising rate may rise and be adaptive where a sensor shows missing mass, with the model saying when to stop. Decisions B and C open.
> **Owner, 2026-12-16 (scope):** keep two levels separate: *exploration* sampling applies to a whole condition (finding basins), *basin filling* applies to one or more anchor states. This note is about basin filling; both can be model-guided. Consequence: the basin deficit is measured relative to the condition median, so it reallocates within a condition and is blind to condition-wide shortfalls (for example a basin q lacks entirely); those belong to exploration.

# Selection note: a q-informed walker kernel for store coverage

**Decision summary**
1. **Recommended now: latent pCN moves (preconditioned Crank-Nicolson, a Metropolis move in the flow's latent space).** Walkers start from on-policy rows already in the store. No forces are needed, so it runs on exp-6 today. **Later: latent pCNL**, which is the owner's ∇log R − ∇log q drift plus noise and an accept test. The frozen-q deterministic drift is tested as a hypothesis only.
2. **Budget reality.** Production spends about 1-4 calls per basin per run. A walker cannot fill a basin at that rate; it can only place each call better. Stage 0 tests whether it does.
3. **Run first: stage 0.** Fixed analytic wrong q's on crystal-like toy basins, no training, CPU only. About 1-2 days of coding (potentials and harness) [A], then a few CPU-hours. It decides which 1-2 kernels enter TB and whether forces pay for themselves.
4. **Owner decision A (gates everything).** Does a walker that only appends children fall under the 2026-12-13 rule "no Monte Carlo moves on stored rows"? Recommended: no.
5. **Owner decision B.** Grant a scope exception to the one-kernel rule, so the walker serves live growth and prior construction keeps a q-free kernel? Recommended: yes.
6. **Owner decision C.** When a walker crosses into another basin: re-parent the child to the nearest anchor (recommended), reject the move, or accept it with a flag.

**Topline.** Both picks come from one off-the-shelf family: Metropolis moves in the flow's latent coordinates.
1. **Latent pCN now.** One energy call per stored child. The accept test is the weight ratio w'/w, where w = R/q.
2. **Latent pCNL later, once forces are trusted.** Its drift is exactly ∇log R − ∇log q. Noise and a restoring term are added back so that it samples instead of climbing.

By derivation, the owner's frozen-q drift climbs log w. It piles walkers onto walls where q is too narrow and collapses them onto the minimum where q is too wide. The "swarm" proposed here does not interact: about 500 walkers per paid step are spread over 269,796 conditions and share information only through q. Nothing has been run.

Source tags: [L] literature sweep; [C n] crystal-basin characterisation, item n; [K n] constraint list, item n; [R n] adversarial review, item n; [D] derived in this note; [A] assumption.

## 1. Goal

The kernel decides where the store's energy-scored children land. Off-policy TB needs those children to cover each basin's thermal support **inside the window** (p truncated at floor + 10 kT). It does not need them to carry correct weights.

The owner stated on 2026-12-14 that store noising is "anti-overfitting and support-shaping, not growth" [K7]. So the kernel is judged on two co-primary things:
- the windowed p-mass, missing from the store and from q, that it newly covers per energy call;
- the support shaping, measured by the twin overfit reading.

**Budget (corrected) [R2].**
- Today a condition gets about 111 kicks per run [K5.3].
- The draft's "5-27 basins" counted minima within 10 and 5 kJ/mol. At kT = 2.5 kJ/mol that is only 4 and 2 kT. The window is 10 kT.
- MIPCAS has 1,157 distinct anchors within 10 kT, and searches are unsaturated: 88% of the lowest minima are hit by exactly one of 100 starts.
- So the budget is about **1-4 calls per basin per run** [D]. The MIPCAS Hessian-tile fill costs 70-960 calls per basin [C10].

**On the owner's question, "∇log R − ∇log q is a good target, no?"**
1. **Yes, as the drift inside a sampler.** In the flow latent z, Langevin on p has drift J^T(∇log R − ∇log q) − z plus noise. pCNL uses exactly this, with a Metropolis test.
2. **No, as a deterministic walker against a frozen q.** Take a harmonic direction where q's sd is p's divided by s. Then log w = (s²−1)x²/2σ² [L A2]. For s > 1 (q too narrow), walkers run outward until a wall stops them. For s < 1 (q too wide), they converge on the minimum.
3. **It cannot see mass between basins.** A basin whose mass is mis-weighted is invisible to it [L A4]. The value of log w can see it.

## 2. Desiderata, ranked, with measurable criteria

Every criterion is exact on the toy (section 6). Distances are measured in each basin's p-whitened metric, not Euclidean x, which the soft axes would dominate.

1. **Deficit coverage per call (D1).**
   - Deficit region: windowed p outside q's 90% highest-density region.
   - Coverage: the deficit's windowed-p mass lying within whitened radius r = 0.5 thermal sd per axis of some row [A].
   - Report the calls needed to reach 50% coverage, censored at the budget (not reached = budget).
   - Also report the mean whitened distance from a windowed-p draw to its nearest row, divided by the same distance for an exact-p store of equal size (R3). R3 is not a ceiling for D1, because a kernel that targets the deficit should beat it.
2. **Window waste (D2).** The share of calls landing above floor + 10 kT or off the chart, **minus R3's share in the same cell** [R3].
   - p's own mass above the window is about 7% (d = 12, minimum at the floor), 45% (d = 12, minimum 4 kT up) and 83% (d = 27).
   - R1 is measured in every toy cell. The production figure of 8% from the dec14 smoke [C5] is context only.
3. **Robustness (D3).** The worst/best ratio of D1, reported **separately** across landscape factors (width ratio 15 vs 40; harmonic vs crystal-like; d 12 vs 27; bounded rows) and across q-error types [R23].
4. **Fit to budget and store (D4).** Pass/fail on each of:
   - useful at 2-4 calls per basin per run;
   - about 500 calls per paid step in one serial batch;
   - appends only, so stored rows never move (CrystalStore invariants I2, I10);
   - every proposal is a usable TB row;
   - the measured **basin-exit rate per move** is low enough that I2's parent link stays meaningful [R8].
5. **Works without forces (D5).** It runs on exp-6 now. The gain from forces is measured per call against the force-call premium.
6. **Allocation between basins (D6).** With two basins mis-weighted 10:1, the total-variation (TV) distance between each basin's share of calls and its p-mass.
7. **Self-termination (D7).** On a landscape with half the basins fitted and half in deficit, the share of calls landing in the fitted ones [R6]. Growth always spends its owed calls, so a pure q = p control cannot test this. Reference: the fresh-child sensor wasted about 28% of calls on noise.
8. **Support shaping and effective rows (D8)** [R7].
   - Effective independent rows per call, corrected for autocorrelation: eight rows from one walker are worth fewer than eight independent kicks.
   - The twin overfit reading, co-primary in stage 1.
9. **Simplicity (D9).** Knob count, whether per-basin adaptation is needed, and whether the kernel has a q-free form.

## 3. Hard constraints and open owner decisions

**Hard constraints:**
1. **No Monte Carlo moves on stored rows** (owner, 2026-12-13, wiki row-store.md). Walkers append children and never replace slots in place [K1, K4.4].
2. **One kernel for every energy-scored child except MLE** (owner, 2026-12-14). This covers prior construction, live noising and the twin readout [K2]. Prior construction has no q.
3. **No gradients on exp-6 for now** (owner, 2026-12-14). `envelope: null` is set in long_ctl.yaml [K3].
4. **The second point stays under the window** (owner, 2026-12-14) [K4]. A child above the frozen floor + 10 kT is stored undrawn, so its call is wasted.
5. **Growth kicks are paid on rollout steps only**, and their count is not coupled to the cadence (owner, 2026-12-13) [K6]. At `fwd_rollout_every: 5`, about 500 calls are owed per paid step (166 rays) [R9].
6. **Model-in-the-loop data is flagged.** It crosses the "search defines support" default, open since 2026-11-04 [K11]. The model is not the walker for mode discovery (owner, 2026-12-10) [K12].
7. **Anchors are never touched, and every child's parent is an anchor** [K15, K3.4].
8. **Loop components need a short real run** at production-shaped parameters (AGENTS.md) [K16].

**Open owner decisions.** Each leads with the recommended answer.
1. **Does an append-only walker, paying the same calls as today, fall under the 2026-12-13 rule?**
   - Recommended: no. Stored rows never move, and the cost per call equals the curvature kick's.
   - If yes, only the curvature kick and tempered draws remain, and this note stops.
2. **Should the one-kernel rule get a scope exception?**
   - Recommended: yes. The walker serves live growth and twins; prior construction keeps a q-free kernel.
   - This is an exception, not compliance [R17]. A q-informed kernel's row distribution moves with q, while the owner's rationale is that the distribution defining the store stays consistent.
   - The alternative (pCN against the dec09 n·kT Gaussian reference) is unimplemented. Being isotropic, at stiff/soft ratios of 15-40 it either wastes calls on the stiff axes or crawls along the soft ones.
3. **What happens when a walker crosses into another basin?**
   - Recommended: re-parent the child to the nearest anchor. This needs no rule change.
   - Alternatives: reject the crossing, or accept it with a flag. Both are owner calls. Stage 0 measures how often it happens.
4. **Forces on exp-6.** Recommended: re-incorporate them only if stage 0 shows pCNL beating pCN per call by more than the force premium. That premium is measured, together with the envelope slope error, in stage 0b. Otherwise pCNL waits for MLIPs.
5. **Model-in-the-loop growth.** Recommended: accept, flagged. A q-informed kernel is model-in-the-loop by definition.

## 4. Tradeoffs

1. **Gradients vs none.**
   - Gradient methods (pCNL, MALA, the owner's drift, FAB) step further per call.
   - On exp-6 a finite-difference gradient costs d + 1 = 10-13 calls forward or 18-24 central. The live d is 9-12 by space group [R20].
   - A directional slope costs 2 calls per direction.
   - pCN, tempered draws and GF-SVGD need no gradients.
2. **Population vs per-anchor.**
   - At 1-4 calls per basin per run, no basin can afford a chain.
   - A "swarm" is about 500 short-lived, non-interacting walkers per paid step, each a few moves long.
   - SVGD and multi-stage SMC need many interacting particles per basin. That budget does not exist.
3. **Deterministic drift vs noise and an accept test.**
   - Drift self-terminates where q fits, but climbs log w elsewhere [D].
   - Noise plus Metropolis samples p, and the accept test doubles as a wall guard [L A6].
4. **q-informed vs q-blind.**
   - q-informed kernels inherit q's stiff-axis scale, so they waste little where q got those axes right.
   - They also inherit q's blind spots, such as a missing basin or a mis-rotated frame.
   - q-blind kernels (curvature kick, Hessian kick) spend equally where q already fits.
5. **Exact invariance vs coverage.**
   - TB needs only (x, log R), so rejected proposals are kept as rows [L A6].
   - The accept test matters only because it steers where the next call lands.
6. **Correlation vs reach.** Chains reach further than independent kicks but give fewer effective rows per call (D8).
7. **Tuning burden.**
   - pCN: one knob, the step β, drawn log-uniform per proposal, mirroring the curvature kick's trial radius.
   - pCNL: adds a gradient step.
   - SMC: stages and resampling temperature.
   - SVGD: bandwidth and step.

## 5. Candidates

T and T⁻¹ are the flow's latent map and its inverse. T⁻¹ is already used wherever TB evaluates log q of a stored row; its cost is still to be confirmed.

1. **C1: latent pCN walkers.** Cotter, Roberts, Stuart & White 2013 (Stat Sci); Parno & Marzouk 2018; Hoffman et al. 2019 (NeuTra) [L B4].
   - Move: z' = √(1−β²)z + βξ, accepted with min(1, w(x')/w(x)).
   - Every proposal is stored.
   - **Seeds:** stored on-policy rows of the same condition. They sit in q's typical set, carry log R, and log q is recomputed under the current q [R1].
2. **C2: latent pCNL.** Same reference, pCN with the gradient drift.
   - Its drift is the owner's ∇log R − ∇log q pulled back to the latent. pCN supplies the restoring force −z and the noise.
   - Variant C2d: the slope only along the proposal direction, at 2 calls [R16].
3. **C3: resample-move.** Gilks & Berzuini 2001 (JRSS-B) [L B7].
   - Seeds are drawn by w^γ **within one condition**, from its stored on-policy rows (about 445 per condition per run), then moved with C1 moves.
   - Resampling across conditions would track error in Z(c), not the deficit [R10].
   - In practice C3 is C1 with a different seed rule.
4. **C4: tempered latent draws**, z ~ N(0, τ²I) with τ > 1 (Noé et al. 2019) [L B5].
   - The τ = 1 draws are already in every store, free.
   - This is the no-machinery baseline every walker must beat.
5. **C5: the owner's frozen-q drift** (Wasserstein gradient flow / score-difference flow) [L B1]. Tested as a hypothesis, not a candidate for adoption.
6. **C6: GF-SVGD with q as the surrogate** [L B2].
7. **References and rivals [R12]:**
   - R1: today's curvature kick, with the trial range at the production ratio of 0.3-1.3× each basin's thermal radius;
   - R1w: R1 with a wider trial range [A: 0.3-3×];
   - R2: exact-Hessian thermal kicks (`hess`), the dec13 one-knob candidate fix;
   - R3: a store of exact p-draws (`exact`);
   - R4: probe children plus sensor steering.
8. **Excluded:**
   - FAB: needs forces, and p²/q is improper when q is more than √2 too narrow [L A7];
   - multi-stage SMC: weights degenerate at d ≥ 12, and stages need tuning;
   - emcee and the ensemble Kalman sampler: redundant with q;
   - multiple-try Metropolis: saves no calls;
   - Bayesian optimisation and delayed acceptance: deferred to the MLIP era [L B8-B12].

*Predicted score of each kernel against the section-2 desiderata, 2 = meets, 1 = partial, 0 = fails. Every cell is a mechanism prediction [D] at 2-4 calls per basin per run, for stage 0 to confirm; none is measured. "Pending" means the D7 mixed-landscape test decides it [R6]. Robustness is predicted across landscape factors only.*

| kernel | D1 deficit coverage per call | D2 excess window waste | D3 robustness | D4 budget/store fit | D5 no forces | D6 between-basin allocation | D7 calls kept off fitted basins | D8 effective rows per call | D9 simplicity |
|---|---|---|---|---|---|---|---|---|---|
| C1 latent pCN | 1 (s = 1.5); 0 (s = 3: needs about (3/β)² ≈ 100 moves) | 2 | 1 | 2 | 2 | 0 | 0 pending | 1 | 2 |
| C2 latent pCNL | 2 (one drift step reaches s = 3) | 2 | 1 | 2 with MLIP; 0 on exp-6 now | 0 | 0 | 0 pending | 1 | 1 |
| C3 resample-move | 2 where q has edge mass | 2 | 1 | 2 | 2 | 2 if q has some mass in the starved basin | 1 | 1 | 1 |
| C4 tempered draws (τ > 1) | 1 | 0 (+24 points at τ 1.2) | 0 | 2 | 2 | 0 | 0 | 2 | 2 |
| C5 frozen-q drift | 0 | 0 | 0 | 1 | 0 | 0 | 0 pending | 1 | 1 |
| C6 GF-SVGD | 1 | 1 | 0 | 0 | 2 | 1 | 1 | 1 | 0 |
| R1 curvature kick | 1 (straight rays miss curved valleys) | 2 | 1 | 2 | 2 | 0 | 0 | 2 | 2 |
| R2 Hessian thermal kick | 1 (Laplace mass about 2 nats short [C4]) | 2 | 1 | toy only | — | 0 | 0 | 2 | 2 |

**Why tempered draws waste calls [D].**
- A harmonic d = 12 basin's thermal energy is χ²₁₂/2, so it sits 6 ± 2.4 kT above the minimum [C9]. Inflating the latent by τ multiplies that by τ².
- At τ = 1.2, about 31% of draws land above 10 kT, against R3's 7%: an excess of 24 points.
- At d = 27, p itself is mostly above the window, so the coverage target is the windowed p.

**Recommendation.**

1. **C1 latent pCN, with the C3 seed rule as a stage-0 factor (uniform vs w^γ within the condition).** C1 alone pairs good waste, budget fit and no forces. The seed rule decides whether it also fixes allocation (D6).
   - **Walker state:** (condition, parent anchor, x, log R(x)). z is recomputed as T⁻¹(x) under the current q at every move, which is the "one small step per TB round" interleaving [L A3].
   - **Resume:** walkers are reseeded on resume, not checkpointed [R21].
   - **Seeds:** stored on-policy rows (free).
   - **Parent:** the nearest anchor in the condition's whitened metric, found with a per-condition KD-tree. The same lookup implements re-parenting after a basin crossing (decision 3).
   - **Payment:** about 500 walkers × 1 move per paid step = about 500 calls in one serial batch. The payment rule is unchanged [R9].
   - **Storage:** every proposal is appended. One above the window is stored undrawn and rejected.
   - **Lifetime and termination proof:** a walker lives L moves [A: L = 4], then reseeds. An off-chart proposal counts as a move, so a walker stuck at a chart face still terminates [R19].
   - **Step:** β is log-uniform in [0.1, 0.5] [A]. A small latent step can still cross the flow's stretched region between modes [R8], so the basin-exit rate is measured, not assumed.
   - **Twin:** a second independent proposal from the same walker state in the same step. It costs one call, is held out of training, and is counted in the equal-call budget [R18].
   - **Code seam:** check that T(z') always lands on the certified chart.
2. **C2 pCNL, as the upgrade.** Same loop; the proposal adds ½δ·∇_z log w. Adopt it only when its calls-to-coverage beat C1's by more than the measured force premium.
3. **C3 is not a separate build.** It is C1's w^γ seed arm. It enters stage 1 under the gate in section 6.

## 6. Evaluation protocol on crystal-like basins

**Toy basin family [C14-C17].**
- d = 12, with d = 27 as the stress case.
- Widths log-spaced, with stiff/soft ratio 15 or 40.
- Rotation tuned so total correlation is about 2.6 nats.
- **Banana shear** on the two softest axes [A; R13].
  - Calibrated on in-basin members at 0.25 kT: 19% inside the 50% ellipsoid.
  - The 1-kT figures (7%, and "0.5 d² 17-22") are excluded. At 1 kT, 79% of members had left their basin, and all of these figures come from the eLJ soft-wall reward that the owner ruled the wrong currency.
  - Also match "soft axes 1.3-3.6× stiffer at 2-3 sd".
- **Walls:** a one-sided exponential wall on the 1-3 stiffest axes, with about 3% of harmonic thermal draws above 30 kT. One cell adds a wall on a rotated or soft direction, for example cell compression [R24].
- **Softening:** log-cosh on the middle axes, 0.71-1.0 of harmonic at 3 sd.
- **Check:** log(true mass / Laplace mass) ≈ +2 nats.

**What `analysis/toy_ladder/target.py` and `run.py` already provide:**
- `hier` (majors/metas/nests, `ratio`, `vol`, `turn`, `b_major`/`b_meta`/`b_nest`);
- `aniso`, `rot`, `width_mult`, `fold`;
- kick laws `gauss`/`hess`/`loguni`/`curv`;
- the exact-draw store, `fresh_probe_hi`, and exact KL.

**What must be added:**
1. **Separable non-Gaussian basin potentials** in the basin frame. Each needs exact Z by 1-D quadrature, inverse-CDF sampling, an analytic score, and the **exact transport map** (per-axis inverse CDF, then undo the shear). The map gives a true q = p control on crystal-like basins [R4]. `hier` currently refuses bounded rows and has only Gaussian components.
2. **Stage-0 harness:**
   - an analytic q built from that map;
   - corruption operators;
   - each method as a function (q, budget, generator) → rows;
   - free q-draws given to every arm, at 4 per budgeted call [R11];
   - anchors placed by netting descent trajectories at the production net-to-thermal-radius ratio of about 1.7, not at true minima [R11];
   - a window-truncation model;
   - a gradient-noise model.
3. **Stage 1:** tb_kick_law `pcn`/`pcnl` in run.py, with walker state persisting across steps.

**Stage-0 factors.** Full factorial on the core factors; single cells for the extras.
- Width ratio {15, 40}, shape {harmonic, crystal-like}, d {12, 27}.
- **q error:**
  - none (exact map);
  - too narrow on the soft axes, s = 1.5 and s = 3;
  - too wide, 1.5;
  - shifted 1 sd along the softest axis;
  - mis-rotated, 30° in the soft plane [A];
  - missing the banana arm (Gaussian q);
  - **natural q**: fit to a store of narrow children, reproducing H3-24's "too narrow on 16 of 24 axes";
  - two basins mis-weighted 10:1;
  - the mixed half-fitted, half-deficit landscape (D7).
- **Forces** (gradient methods only): none; exact; noisy; directional (C2d). The noisy arm uses the error distribution measured in stage 0b. Until then, a placeholder: lognormal with median 2% and 1% of rows at 100% or more.
- **Budget per basin:** {2, 4, 8} calls, with 32 as a stress cell [R2].
- **Walker length:** L {1, 4}.
- **Single cells:** bounded rows reflected at the chart faces [R19]; a soft-direction wall.

**Held fixed:**
- T = 1;
- window = floor + 10 kT, with the minimum at the floor, plus one cell with the minimum 4 kT up;
- equal kick calls across arms, with free q-draws not counted (as in production) [R10].

**Metrics (exact on the toy):**
- D1 coverage and censored calls-to-50%; whitened nearest-row distance ratio;
- D2 excess waste over R3;
- effective rows per call;
- basin-exit rate per move;
- TV allocation error (10:1 test);
- fitted-basin call share (mixed landscape).

**Seeds and tests.**
- **Stage 0:** 20 seeds per cell. Each seed draws the target, the q corruption and the anchors, shared across methods.
  - Comparisons use a paired 95% CI on the per-seed difference [R22].
- **Stage 1** [R14]:
  - Run a pilot first: R1 vs R1 on 8 paired seeds, to estimate σ. The drained count is averaged over the last k evals, because single evals swing by ±5.
  - Check that R1's baseline drained count leaves room for Δ = 3 (H3-24 ranged 5-46 across settings).
  - Sample size: n = 2(z_α + 0.84)²σ²/Δ², with z_α set by Holm across arms.
  - With 5 arms and σ = 2, the strictest test (two-sided α = 0.01) needs about 11 unpaired seeds for Δ = 3. Pairing only tightens this.

**Stage 0: fixed wrong q's, no training.** Predictions to freeze before running [D]:
1. **C5** on s = 3 puts more than 50% of its calls above the window once its horizon exceeds about κ steps (κ = stiff/soft curvature ratio). On too-wide q it collapses onto the minimum. It is blind to the 10:1 test.
2. **C1** at s = 1.5, 4 calls per basin: beats R1 on D1 only modestly, because its proposals reach about 1.2-1.3 q-sd per soft axis from typical-set seeds. At s = 3 it fails within budget.
3. **C2 with exact forces** is the only walker that reaches the s = 3 deficit within budget: 1.5-3× fewer calls than C1 at s = 1.5. Placeholder-noisy gradients lose about 1% of calls to rejections. C2d is about equal to R1.
4. **C4 at τ = 1.2, d = 12:** about 24 points of excess waste.
5. **R1** misses most of the banana arm: a straight ray across the curved valley finds it stiffer than harmonic along the line.
6. **Only the w^γ seed rule** reduces the 10:1 allocation error.
7. **Latent methods lose the most** under mis-rotation and natural q, where they inherit the wrong frame.

**Success for a method:**
- at 4 calls per basin, crystal-like shape, d = 12, for s = 1.5, the missing arm and natural q;
- censored calls-to-50% at most half of R1's, with the paired CI excluding 0;
- excess waste no higher than R1's in the same cell.

**Kill (delete the mechanism) if any of:**
- no advantage over C4 or R1w (paired CI includes 0);
- excess waste more than 2× R1's;
- basin-exit rate above 10% per move [A] with no workable parent rule.

**Gates into stage 1:**
- **C3 seed rule:** enters if it cuts the 10:1 TV error (paired CI excludes 0) with D1 at 4 calls within 10% of the best walker [A].
- **C2 on exp-6:** enters only if its per-call gain over C1 exceeds the force premium measured in stage 0b.

**Stage 0b: measure the exp-6 envelope slopes.**
- Autograd vs finite-difference slopes on stored crystal rows with the envelope on, plus the wall-time cost of autograd.
- The measured error distribution is fed into stage 0's noisy-force arm. There is no separate pass bar [R16].

**Stage 1: TB in the loop** (toy_ladder run.py, crystal-like landscape built on `hier`).
- **Arms:** R1, R3, R1w, R2, R4, C4, the stage-0 survivors, and C5 in its interleaved form (one step per TB round, so the owner's version is tested fairly).
  - Arms that stage 0 kills are dropped, leaving about 5-10.
- Equal calls; 2 landscapes × 8 paired seeds.
- **Success:** at least 3 fewer drained basins than R1 (averaged over the last k evals, Holm-corrected), and lower KL(p‖q).
- **Co-primary:** the twin overfit reading is no worse, paired CI.
- **Kill:** no difference beyond noise, or KL worse.
- Every walker lives a fixed L moves, so there is no open-ended wait.

**Stage 2:** one production-shaped crystal smoke under 20 minutes (AGENTS.md loop rule), then an equal-call A/B against the curvature kick on the cluster. This needs an owner go.

## 7. Cost and the decision each stage feeds

*Rough cost per stage. The stage-1 per-run time of about 60 minutes comes from 72-basin H3-24 runs: 45-100 min on the cluster (dec10) and 20-90 min locally at one job [R15]. Stage 0 and 0b figures are assumptions.*

| stage | compute (CPU-h or GPU-h; wall time) | decision it feeds |
|---|---|---|
| 0: fixed q, no training | a few CPU-h within the 3-process cap [A], after about 1-2 days of coding [A] | which 1-2 kernels enter TB; the seed rule; whether forces could pay |
| 0b: envelope slopes | under 1 CPU-h; about 1k-10k exp-6 energy+force calls [A] | the noisy-force arm's error model; whether pCNL can run on exp-6 |
| 1a: σ pilot, R1 vs R1 | 16 runs ≈ 16 GPU-h | the seed count for stage 1 |
| 1: TB toy | 5-10 arms × 2 landscapes × 8 seeds = 80-160 runs ≈ 80-160 GPU-h; several days locally at 2 jobs | whether the walker replaces the curvature kick as the growth law |
| 2: crystal smoke + A/B | one smoke under 20 min, then a cluster A/B (not costed) | production adoption |

**Verified by:**
- the draft's and review's read-only checks of `analysis/toy_ladder/target.py`, `run.py`, `configs/exp6_dec11/long_ctl.yaml` (`envelope: null`, `window_kT` 10), `make.py`, the `crystal_store.py` invariants, and wiki `row-store.md` and `prior-buffer.md`;
- this revision checked only `fwd_rollout_every: 5` across `configs/exp6_dec11/`.

No runs, no edits, no GPU. Citations (Cotter et al. 2013 Stat Sci; Gilks & Berzuini 2001 JRSS-B) are checked from memory only, not on the web.

**Open items:**
1. The owner answers decisions 1-3 in section 3. Decision 1 gates everything.
2. If adopted, record the owner's 2026-12-16 comments in the Owner choices section of wiki row-store.md: the swarm "might be very powerful indeed", and forces can be re-incorporated "if the payoff is big enough".
3. Confirm the cost of T⁻¹, that T(z') always lands on the certified chart, and whether stored on-policy rows carry an anchor id. If they do not, a per-condition KD-tree lookup is needed.
4. Measure the MLIP force-call premium.
5. Check in stage 1 that the twin rule still lets the readout separate kernel drift from overfit.
6. The 1-4 calls per basin estimate rests on the MIPCAS anchor count. Confirm it on the coumarin and long-run conditions.