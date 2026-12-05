# Segment-wise route losses and path-space coverage for the start-conditioned half-bridge (design memo)

**Status:** proposal, not policy. **Date:** 2026-12-04. **Scope:** the half-bridge toys of `neural_sde_enhanced_sampling.md` §3.19 (ladder branch O, Table 10). Nothing here touches crystal code or `mk_dev.yaml`. No training was run for this memo, and nothing in it is approved.

**Sources.** Five independent analyses of 2026-12-04 in `energy_sampling/SCRATCH/nsde_design_dec04/` (local, git-ignored; scripts and JSON in each role's subfolder): `theory.md`, `partition.md` (learnability of G), `coverage.md` (segment sources), `critic.md`, `tests.md` (test programme); plus two verification checks of this memo (`verify_math/check_ou.py`, `memo_verifier/ring_tied_check.py`). Observations come from the battery record `docs/results/nsde-half-bridge-toys-2026-12-03.md`; literature from `SCRATCH/lit/reports/Path coverage in learned transition samplers.md` unless linked. All checks are CPU grid, closed-form or small Monte Carlo computations on 1D or 2D toys, mostly one seed.

**Labels** (as in the design note): PROVED (derivation plus a numerical check; "PROVED, algebra" marks an exact identity whose derivation is in the cited analysis and needs no numerical check), DERIVED (argument only), CONJECTURE, LITERATURE (mostly read through abstracts or a summariser), OBSERVATION (battery record).

**Terms** (defined once).
- *Channel*: the routes between two basins through one pass. *Split*: the share of B-landing paths in each channel.
- $\log w=\log P_{\rm phys}-\log P_F$ over a path or a piece of one. It needs only the states, their stored forces and $u$.
- *Route penalty*: the existing term $\mathrm{mean}\,(\log w-g_\psi(x_T))^2$ over on-policy and data paths (`analysis/nsde_toys/half_bridge_1d.py`).
- $G(x,t;A)$: a learned scalar standing in for $\log h$. *Segment residual*: $r=\log w_{\rm seg}+G(x_{t_2},t_2)-G(x_{t_1},t_1)$. *Tied*: $u=\sigma^2\nabla G$.
- *Same-σ*: increments whose noise covariance is $\sigma^2dt$ on the trainer's dt, whatever their drift.
- *Composite path*: a full path from $A$, built by joining a helper bridge inside basin $A$ to a physical shot through a pass.
- *Collapsed object*: physics killed on a cut through channel 2 and conditioned to a Boltzmann endpoint.

## 1. Summary

1. **Problem.** The current losses (Var δ at $c=\infty$ plus the route penalty) are exactly zero at a forward that never uses some channel, if the helper's data paths avoid it too. Their gradient toward that channel needs a sampled path through it, and on-policy that signal decays exponentially as the collapse deepens.
2. **Mechanism.** The exact Euler–Maruyama (EM) minimum-bias kernel gives $\log w_{\rm seg}+\log h(\text{end})-\log h(\text{start})=0$ on any pair of states, from any source. The trainer's fixed-variance forward reaches that kernel only to an $O(dt)$ floor, and there the residual stays near zero only on same-σ sources. Anchored at $T$ by the existing $g$ and tied to the drift, a learned $G\approx\log h$ would let a short physical shot through a pass correct a channel weight without a whole route from $A$.
3. **Main risk.** Segments consume route data; they do not find it. A segment that does not connect an anchored basin to the pass is satisfied by plain physics, and short segments pull $G$ toward flat.
4. **First step.** No training. Build the 2D finite-horizon ground truth with the collapsed object, and measure at the collapsed state the signal per force call that each consumer gets: composite paths in the existing route penalty, tied segments of several lengths, and forward-rolled controls.
5. **Not known.** Whether the current recipe collapses at all, since every trained toy so far has had one channel. Also unknown: whether segments beat composites per force call, whether the exponential random horizon helps, and the underdamped (crystal) form of the identity.

## 2. The problem: path-space coverage

**The collapsed fixed point** [DERIVED, `tests.md` §3.1; the killed object and its bias cost are computed on the grid (`tests.md` Table 1); its near-zero loss on its own forward and data paths was measured in Stage 0c, `docs/results/nsde-stage0-exact-2d-2026-12-05.md` Table 4]. Take a forward whose endpoint is $\pi$ but which routes only through channel 1, with physical bridges inside it. Let $m(y)$ be the share of physical paths from $A$ ending at $y$ that used channel 1. Then
$$P_F(\tau)=P_{\rm phys}(\tau\mid A)\,\mathbf 1_{\rm ch1}(\tau)\,\frac{\pi(x_T)}{p_T(x_T\mid A)\,m(x_T)},\qquad \log w=\log p_T(x_T\mid A)+\log m(x_T)-\log\pi(x_T).$$
- $\log w$ depends on the endpoint only, so $g$ absorbs it and the route penalty is zero.
- If the helper's bridges are the same channel-1 physical bridges ($P_B=B_{\rm phys}\mathbf 1_{\rm ch1}/m$), then $\delta=-\log Z_U$ on every path and Var δ = 0.
- The helper's maximum-likelihood refit returns exactly that helper (design note Table 5c, H1), and the data paths it noises stay in channel 1.

The whole loop therefore has an exact fixed point with a Boltzmann endpoint.

**Value against gradient.**
- By the chain rule, the collapse costs an extra $\mathbb E_\pi[-\log m(x_T)]$ in bias [DERIVED]: 0.051 nats in the two-channel ring (33% of the exact cost) and 0.152 nats in the three-hole at $T=5$ (8%) [values PROVED on the grid, `tests.md` Table 1]. In value, the objective ranks the collapse below the truth.
- The gradient that would act on that ranking needs a sampled channel-2 path. In an exact two-channel family (a 16-state discrete ring, `coverage.md` §6b), the on-policy signal per path falls from 0.100 to 3.7e-3 to 8.7e-8 as the suppression $\kappa_{\rm ring}$ goes 1, 4, 16. A 30-step physical shot through the suppressed pass, scored with a free $G$, gives 10, 40 and 160 [PROVED, exact dynamic programming, `coverage.md` Table 2].
- Such a path carries a mean residual of at least $\log(1/\epsilon)$, where ε is the forward's channel-2 odds relative to physics [PROVED, algebra (Jensen; `coverage.md` §6a)].

**The bare OU pin's round-1 data paths do not supply channels.** In 2D they cross the barrier within 0.01–0.02 time units of leaving $A$.
- In the three-hole ($T=5$) they use the off-line channel in 0.7% of paths, against 21.6% for the exact half-bridge.
- In the ring they cross the central maximum, 16.5 kT above $A$, instead of either 7 kT pass [PROVED by Monte Carlo, `tests.md` Table 2].
- The Brownian pin's round-1 paths match the split instead (0.243 ± 0.014 against 0.216 in the three-hole at $T=5$; 0.494 against 0.500 in the ring) and cross late (0.1–0.9% early). But their median highest energy is about 19 kT above $A$ in the three-hole (direct pass 7.8 kT) and 24 kT in the ring (central maximum 16.5 kT): channel mix without physical routes [PROVED by Monte Carlo, same table].
- This is round-1 evidence, before any helper refit; the OU pin is the recipe's default.
- In 1D the teleport follows the only route [DERIVED]. With helper refits the record saw no harm there, but a pin never refit did large harm (w6 `R2_norefit`: B fraction 0.31 against π(B) = 0.085, KL 0.24–0.25 nats) [OBSERVATION].

**Reference.** Score against the exact finite-horizon split, not the stationary one. At β = 3 the three-hole's off-line channel carries 8.7%, 21.6% and 30.5% of the exact B-landing paths at $T$ = 2, 5 and 10, against 40.1% stationary [PROVED on the grid].

**Unknown.** Every trained toy in the record (1D, the 2D rotated well, the d-dim wells) has one channel. A smooth network at finite dt also leaks some paths, so training would meet a near-zero rather than an exact one.

## 3. The mechanism

**3.1 The identity.**
- **Continuous time** [DERIVED]. On paths of any drift $b+u_b$ with noise σ, Itô's formula gives
$$r=\int\Big[R_G+\frac{v\cdot(\bar u-u_b)}{\sigma^2}\Big]dt-\frac1\sigma\int v\cdot dW,\qquad v=u-\sigma^2\nabla G,\ \ \bar u=\tfrac12(u+\sigma^2\nabla G),\ \ R_G=\frac{(\partial_t+L)e^G}{e^G}.$$
  The zero set is $\{u=\sigma^2\nabla G,\ R_G=0\}$ wherever segments go, whatever the behaviour drift.
- **EM chain** [PROVED]. The discrete minimum-bias kernel is $Q_k(y\mid x)=p_k(y\mid x)\,h_{k+1}(y)/h_k(x)$, with $h_N=\pi/p_N(\cdot\mid A)$ (the chain's own $N$-step density) and $h_0(A)=1$. The identity $\log Q_k-\log p_k=\log h_{k+1}(y)-\log h_k(x)$ holds for every pair of states: residuals were 1.5e-14 to 9.5e-12 on five sources, including hot physics at $\sigma_b=2\sigma$, deterministic descent and iid scattered points (`theory.md` Table A). At $Q_k$ no restriction on the source is needed.
- **Floor** [PROVED on OU]. Write $\Lambda_k:=-\nabla^2\log h_{k+1}$. $Q_k$ has covariance $\sigma^2dt(I+\sigma^2dt\,\Lambda_k)^{-1}$, so the trainer's fixed-variance forward cannot reach it. At best (tied drift $\sigma^2\nabla\log h$) it stops at the design note's kernel-mismatch floor, a per-step residual variance of $\tfrac12\sigma^4dt^2\lVert\Lambda_k\rVert_F^2$ (1D: $\tfrac12\sigma^4dt^2\Lambda_k^2$).

**3.2 The anchor** [PROVED, algebra].
- **Anchor.** The code's endpoint function is $g_\psi=-G(\cdot,T)+G(A,0)$. Set $G(\cdot,T;A):=-g_\psi$ and $G(A,0;A):=0$. The route penalty is then the $[0,T]$ segment, and segment residuals over any partition of a path telescope to it.
- **TB split.** The $a=1$ TB residual splits as $\delta=-r_{\rm full}+e(x_N)+\eta(\tau)$: route error plus endpoint-anchor error plus helper bridge error.
- **The helper's role** [PROVED on OU, exact routes assumed]. With routes enforced, the helper only moves the endpoint. Balancing on-policy and data paths per endpoint makes that effect third order: with helper $k'/k=0.5$, the endpoint KL falls from 2.3e-4 to 1.6e-7 nats.
- $c=\infty$ every round keeps $G$'s target fixed [DERIVED].

**3.3 For the fixed-variance forward, only same-σ increments are valid** [PROVED three times, independently, for the trainer's class: step variance $\sigma^2dt$, tied drift $\sigma^2\nabla\log h$].
- For noise $\sigma_b\ne\sigma$, the drift part gains $\tfrac12(\sigma_b^2-\sigma^2)\Delta G$, and the zero then solves a different PDE.
- This is a property of the fixed-variance class, not of the exact kernel $Q_k$, which zeroes the residual on any states (§3.1). A learned step covariance $\sigma^2dt(I+\sigma^2dt\,\Lambda_k)^{-1}$ (design note §3.18) would remove the shift and lift the restriction [DERIVED; exact on OU, where $Q_k$ is that Gaussian, `theory.md` Table A].
- The design note already prescribes same-σ, drift-scaled hot references (§3.19 item 13, from Lemma C(c, d)). Table 1 confirms the rule for segments and full paths.
- The helper's data paths are a vanishing exception: near the pin their step variance is $\tfrac{k}{k+1}\sigma^2dt$, an $O(dt\log N)$ bias (`theory.md` D6).

**Table 1.** Mean residual at the fixed-variance tied optimum ($u=\sigma^2\nabla\log h$, step variance $\sigma^2dt$), by source, in three independent checks (1e4–4e4 paths each). Heating is written as $\sigma_b^2/\sigma^2$. Compare the same-σ and other-drift columns with zero, and the noise-heated column with its prediction in brackets.

| check (analysis; unit) | same-σ source | noise-heated (prediction) | another drift at σ (pushed or force-scaled hot) |
|---|---|---|---|
| OU, $T=0.5$, dt = 0.0025 (`theory.md`; nats per unit time) | +0.001 to −0.039 (shrinks ∝ dt) | +0.550 (+0.570), $\sigma_b^2/\sigma^2=2.25$ | −0.012 (constant push) |
| O1 double well, 200-step segments from the barrier top (`coverage.md`; nats per segment) | 0.0048 ± 0.0005 | −0.227 ± 0.003 (−0.236), $\sigma_b^2/\sigma^2=2.25$ | 0.0025 ± 0.0005 (drift $-0.44U'$) |
| 6.3 kT ladder, full paths (`critic.md`; nats per path) | −0.002 | +0.616 (+0.617), $\sigma_b^2/\sigma^2=2$ | +0.001 (same hot run, re-timed) |

What follows from Table 1:
- **Hot runs.** Hot exploration is valid only with the force scaled by $\beta_{\rm hot}/\beta$ at the model's σ: equivalently, a hot run recorded with step $dt\,T_{\rm phys}/T_{\rm hot}$.
- **Seeds, not increments.** Saddle searches, NEB and hot MD may supply seed states but never increments. Underdamped positions are invalid.
- **Scope.** The rule binds full-path consumers as well, for the fixed-variance forward. The literature review's option 1 ("higher noise or temperature") needs this correction.

**3.4 The tied form** [DERIVED; consistent with Table 1].
- With $u=\sigma^2\nabla G$, $r=\int R_G\,dt$ on any same-σ behaviour: a condition on $G$ alone, with the Itô increments supplying the Laplacian. This extends Lemmas D and F of the design note to segments.
- **Discrete curl.** On the EM chain the exact drift has an $O(dt)$ curl [PROVED, 2D OU]. Dropping it costs $O(dt^2)$ in KL, below the floor [DERIVED].
- **Untied.** A window enforces the tie at weight $\tau$ and the PDE only at $\tau^2$, so short windows teach $\nabla G\approx u/\sigma^2$ and $G$ copies the forward. An untied $G$ can also absorb a few segments outright, with two free values each.

**3.5 Identifiability.**
- **Segments alone** fix only the route form: plain physics ($G=0$, $u=0$) is an exact zero [PROVED, algebra]. The endpoint comes from the anchor.
- **With the anchor**, $G$ on a covered region $C$ is pinned only up to exits [DERIVED, Feynman–Kac with exit]. An error in $h$ on $C$'s lateral boundary reaches $(x,t)$ at most as $\lvert\Delta h(x,t)\rvert\le P_{\rm phys}(\text{exit } C \text{ before } T\mid x,t)\times\sup\lvert\Delta h\rvert$ on that boundary.
  - With non-degenerate noise that exit probability is never zero. Covering the basins plus each corridor (the pass with its slopes into both basins) without gaps makes it exponentially small over high walls, not zero.
  - The two directions differ. An upward error pulls on-policy paths into the region, where the existing losses see it. A downward error (a killing wall, $G\to-\infty$) is bounded by $h$ and persists unseen: that is D2 below.
- **Degenerate zeros that remain** [DERIVED]:
  - D1, no path or segment enters a channel: the collapsed object is then an exact zero of every term.
  - D2, an uncovered gap between basin $A$ and the pass segments: $G$ keeps a killing wall in the gap.
  - Forward-rolled segments are blind at the collapsed object, even from seeds inside channel 2, because its paths never touch the cut (`tests.md` §3.3). Only physics- or same-σ hot segments that touch the cut see it.
- **Unanchored segments do not see the endpoint** [PROVED on OU]. On 10-step segments ending before $T/2$, the RMS residual is 7e-4 for the true $G$ and 6e-4 for a $G$ with the wrong terminal target. Full paths separate them: 0.17 against 1.38 nats.

**3.6 Exponential random horizon** (design note §3.18; checked only on an OU grid, which has no barrier).
- **The optimum** [DERIVED; PROVED on the OU grid for $h(A)=1$, a stop law equal to π, and a path KL equal to $\mathrm{KL}(\pi\Vert p_\gamma)$]. $h(x;A)$ solves $(\gamma-L)h=\gamma g$ with $g=\pi/p_\gamma(\cdot\mid A)$, and the stop intensity is $\kappa^*=\gamma g/h$. $G$ loses its time input.
- **Segment identity with stops** [DERIVED; not checked numerically]. The segment identity gains $\int(\kappa_F-\gamma)dt$, where $\kappa_F$ is the forward's stop intensity.
- **Costs on OU** [PROVED on the grid, in two discretisations and at two dt (`theory.md` Table E, `verify_math/check_ou.json`)].
  - 86–96% of the minimum bias goes into when to stop.
  - The stop intensity collapses at the start: $\kappa^*/\gamma\approx2\times10^{-4}$ at $A$ ($\gamma=0.5$; continuum 1.6–1.7e-4; 2.0–2.2e-4 in a scheme that stops only after a move). `theory.md`'s 3.4e-5 comes from letting the chain stop at step 0, which puts a mass $\gamma dt$ at $A$.
  - The minimum bias is 0.536 nats (0.526–0.536 across the schemes), against 0.177 for a fixed $T$ at a similar mean horizon.
- **The intractable piece remains.** It still needs $\log p_\gamma(\cdot\mid A)$, just as the fixed horizon needs $p_T$.

## 4. The per-step partition function

**4.1 Why learned intermediate flows disappoint** [LITERATURE].
- **GFlowNets and diffusion samplers.**
  - Detailed balance propagates credit slowly, and SubTB(λ) beat it on long sequences ([Madan et al. 2023](https://arxiv.org/abs/2209.12782)).
  - Time-local detailed balance plateaus, or diverges, at 100 steps ([Berner et al. 2025](https://arxiv.org/abs/2501.06148)).
  - Forward-looking SubTB gains did not reproduce ([Sendera et al. 2024](https://arxiv.org/abs/2402.05098)).
  - With the Shifted-Cosh loss on discrete bit sequences, detailed balance found all modes in 0 of 5 runs, against 4 of 5 for TB (quadratic TB: 1 of 5) ([Hu et al. 2025](https://arxiv.org/abs/2410.02596)).
- **Value learning.** Residual losses there carry a double-sampling bias (Baird 1995; from memory).
- **PDE residuals.** Moderate windows worked. The short-window limit (PINN) needs explicit second derivatives and was slower, and whole paths (BSDE) erred near boundaries ([Nüsken & Richter](https://arxiv.org/abs/2112.03749)). The closest analogue is Value Matching ([Du et al. 2026](https://arxiv.org/abs/2604.13213)): a tied log floored committor, trained off-policy on capped chunks.

**4.2 Our mechanism: an Itô curvature penalty** [PROVED on OU, and in one-parameter families on the 1D ladder].
- For a tied $G$, one EM step gives $r=dt\,R_G+\tfrac12\sigma^2dt\,(\xi^\top\nabla^2G\,\xi-\Delta G)+O(dt^{3/2})$.
- The second term has zero mean but θ-dependent variance. Squaring therefore adds a curvature penalty with relative weight $\sigma^4dt/(2\tau_w)$ over a window of $\tau_w$ time units.
- That weight does not depend on dt for single steps, and it falls as $1/l$ over $l$ steps.
- This is a candidate explanation of Lemma F's bias: the law was checked on OU and on the 1D ladder, not on Lemma F's committor family, and "worst at passes" is DERIVED (`theory.md`). It is a concrete candidate for the owner's experience with local losses.

**Table 2.** Argmin λ* of the mean squared tied residual within a one-parameter family around the exact $G$, on the 6.3 kT double well ($T=2$, dt = 2e-3, exact-process paths: 2e4 for `partition.md`, 1e4 for `critic.md`). λ = 0 is exact; λ < 0 is flatter. "none": no minimum near 0; the loss falls monotonically toward physics. The two families differ, so compare along a row. The whole-path column is the EM $O(dt)$ floor.

| family (analysis) | 1 step | 5–8 steps | 25–32 steps | 100–128 steps | 250 steps | whole path |
|---|---|---|---|---|---|---|
| pass-profile scale (`partition.md`) | −0.41 | −0.056 (8) | −0.014 (32) | −0.005 (128) | – | −0.007 |
| sharpness (`critic.md`) | none | none (5) | −0.057 (25) | −0.013 (100) | −0.0045 | +0.0017 |

- **The per-step bias does not go away.** The per-step −0.41 holds at every dt from 1e-3 to 8e-3: a 41% shrink of the pass profile, costing 0.027 nats (11% of the bias cost).
- **Remedies.**
  - Windows: at 25 steps the drift-KL cost is at most 8e-4 nats on every ladder rung.
  - The Itô control variate: it reduces the bias to $O(dt)$ [PROVED in 1D], but in $d$ dimensions it needs $d$ Hessian-vector products [DERIVED].
  - Two successors per state: free in force calls for single steps.

**4.3 What is specific to our G.**
- **Fixed target, anchored ends.** Tied at $c=\infty$, the target is fixed by physics, π, $A$ and $T$ [DERIVED]. The ends are anchored: $G(A,0)=0$ and $G(\cdot,T)=-g$ [PROVED, algebra].
- **Small on average, large in range.** $\mathbb E_Q[G(X_t,t)]=\mathrm{KL}(Q_{[0,t]}\Vert P_{{\rm phys},[0,t]})$, which is at most the bias cost [PROVED, algebra (chain rule)]: 0.25 nats on the base toy [PROVED on the grid]. Its range across space, however, is the jump between basins, about $\beta\Delta U^\ddagger-2$ nats (Table 3).
- **One moving front.** $G$ is flat over 87–92% of the target's time. All of its content is a front on the start-side face of the barrier, where the committor is about $e^{-\Delta G}$.
  - In the interior, $G$ is the log of a floored committor, and the floor is set by the problem.
  - In the last transition-path time, the front sweeps to the far face.

  [Front and sweep PROVED on grids; committor form DERIVED.]
- **SubTB without the hard part.** It is GFlowNet SubTB with the physics reversal as $P_B$ and with the extensive, start-singular $\log p_t$ cancelled out of the log-flow [PROVED, algebra].

**Table 3.** Anatomy of the exact $G$ on the 1D barrier ladder (`partition.md` Table 1; $T=2$, dt = 2e-3, start at the deep minimum). The jump is the B-minimum level of $G$ minus the A-minimum level. The front's sweep is the largest pointwise change of $G$ relative to the A level, over $x$ between the minima, from $T/2$ to $T$. Compare down the rows: the jump itself barely moves from $T/2$ to $T$ (0.08–0.15 nats), while the jump and the front's sweep grow with the barrier and the share of the bias a time-free drift loses stays at 6–8%.

| barrier (kT) | jump at $T/2$ (nats) | jump at $T$ (nats) | front's sweep, $T/2$ to $T$ (nats) | bias cost (nats) | best time-free drift, KL lost (nats; share of bias) |
|---|---|---|---|---|---|
| 6.3 | 3.96 | 4.11 | 2.5 | 0.245 | 0.020 (8%) |
| 10 | 7.92 | 8.02 | 6.4 | 0.547 | 0.046 (8%) |
| 15 | 13.19 | 13.28 | 11.6 | 0.947 | 0.065 (7%) |
| 20 | 18.42 | 18.50 | 16.7 | 1.344 | 0.078 (6%) |

**4.4 Parametrisations that reduce the burden.**

**Table 4.** Levers for $G$. None has been trained.

| lever | buys | cost | fails when | status |
|---|---|---|---|---|
| share the network: $g:=-G(\cdot,T;A)$ | basin levels for free (to 0.15 nats); the route penalty trains the anchor | none | the time input must carry the sweep (16.7 nats at 20 kT) | gain PROVED; ease CONJECTURE |
| per-basin levels + bounded logit + residual | bounded $G$; start dependence reduced to $K$ scalars (0.04–1.7% of the bias KL for in-basin starts); the two-level form recovers 91–95% | basin labels | basins merge; large $K$; starts on a face (3–6%) or in the transition region (fails) | accuracy PROVED; training CONJECTURE |
| tie $u=\sigma^2\nabla G$ | behaviour-free zero; stationary target | double backprop, 2–3× (`partition.md`) or 3–5× (`critic.md`) the network cost | short windows (Table 2) | DERIVED |
| basin-level target $h_A=\sum_b[\pi(b)/q_b(A,0)]\,q_b$ | exact cross-start sharing; known anchors; the $q_b$ are basin committors | changes the object (exact basin masses; within-basin endpoints from physics) | hard indicators give heavy tails | 0.022 nats from the full object on O1, PROVED; training CONJECTURE |

## 5. Where segments come from

**5.1 Validity** [DERIVED].
- **Free:** the drift, the source, any selection, splitting or clipping, and the start and time labels. Relabelling to another start or time is exact and costs network passes only.
- **Invalid** (for the fixed-variance forward, §3.3): noise-heated increments, underdamped positions, and step sizes that differ from the density formula's.
- **Route penalty only.** Segments and composites never enter TB or the helper refit:
  - TB's target on an off-policy path is the helper's own density, so a collapsed helper pulls toward collapse.
  - The helper's target depends on the forward's marginal, which seeded shots lack.

**Table 5.** Segment sources. Touch yield: on the ring, the probability per force call that a shot touches the blocked cut (`tests.md` Table 4; seeded shots of 0.25 time units, whole paths from $A$). Literature costs are from the review (Olsen 2004; Transition1x). Compare the yields down the column.

| source | extra force calls | covers | touch yield per call | verdict |
|---|---|---|---|---|
| windows of on-policy paths | 0 | the forward's own channels; same zero set as the full path | – | localisation only |
| windows of data paths | 0 | the helper's geometry (the OU pin teleports in 2D) | – | no coverage |
| other starts' paths, relabelled | 0 | other basins' exits | – | free, exact |
| force-scaled hot rollouts at σ | N per path | B-landing yield ×13–14 in 2D | not measured | main exploration; misses cold-favoured channels |
| physics shots from data states | L per shot | basins at any time label | 8e-6 (all-π), 6.8e-5 (product basin) | anchors basins only |
| shots from saddle search or NEB | ~300 per dimer search, ~2,700 per new saddle (525-D), ~10³ per NEB path; plus L | the passes | 6.4e-3 | the targeted source |
| whole physics paths from $A$ | N | – | 2.1e-6 | baseline |
| forward-rolled seeded segments | L | blind at the collapsed object | – | control only |

**5.2 Consumer: segments or composites?**
- **Composites.** A two-way physical shot from a pass seed has a backward half reaching some $a'$ in basin $A$. A helper bridge from $A$ to $a'$, inside basin $A$ where the OU pin is accurate, completes a full path from $A$. That path enters the existing route penalty with no $G$ [DERIVED].
- **Per-call signal, one exact family** (the 16-state discrete ring of `coverage.md` §6b, not toy R) [PROVED, exact dynamic programming]. At $\kappa_{\rm ring}=1$, per 100 force calls:
  - on-policy 0.10;
  - 30-step pass shots, free $G$: 33;
  - composites: 58. This composite joins the collapsed forward's *exact* reversal from the pass back to $A$ (an idealised helper across the barrier), not the proposed learned helper inside basin $A$;
  - the same 30-step shots scored with a tied, anchored $G$ (the collapsed forward's own $\log h$): 79 (`memo_verifier/ring_tied_check.py`);
  - force-scaled hot rollouts (β 1 against 3): 108. That lead does not transfer to 20 kT barriers (`coverage.md`).
- **Counting.** Path-length counting gives segments about a $T/(2L_{\rm commit})\approx2.5\times$ saving on O1 [DERIVED]. In the ring, idealised composites led untied short shots and trailed tied ones. The proposed composite and tied commit-length segments are untested; Stage 0c decides.
- **Spikes.** A Huber penalty at about 1 nat caps spikes of size $\log(1/\epsilon)$ without moving the zero set at $c=\infty$ [DERIVED].

**5.3 Time label, length, count, starts.**
- **Time label.** On O1, B-landing minimum-bias paths first cross over $t$ = 0.40–1.72 (5–95%), nearly flat. Draw $t_1$ uniformly on about $[0.2T,0.9T]$ [PROVED on O1].
- **Length.** Segments must relax from the pass into both basins: the commit length, about 200–250 steps (0.4–0.5 time units) on O1 [DERIVED]. That also clears the bias floor of Table 2.
- **Segments that would pass $T$** [DERIVED]. With $t_1$ up to $0.9T$, a commit-length segment can run past $T$. Truncate it at $T$ and score the piece against $G(\cdot,T)=-g$: valid and directly anchored, but shorter, which raises Table 2's $1/l$ bias. Drop pieces under about 25 steps (at 25 steps the drift-KL cost is at most 8e-4 nats). Capping $t_1$ at $T-L$ instead would lose the late labels, where the front sweeps.
- **Count** [CONJECTURE]. About 10² pass shots per channel per round, roughly 2e4 force calls against a 5.8e7 budget. Seeing the channel on-policy at ε = 1e-3 costs about 1e6–1e7 calls per sighting.
- **Starts.** Relabel rather than share. Sharing one $G$ across same-basin starts errs by up to $\sup_y\lvert\Delta\log p_T(y\mid A)\rvert$, and that bound is tight: 0.44 nats on O1 for a start 0.23 up the well [PROVED].

## 6. The case against, and the alternatives

**The critic's strongest points** (`critic.md`).
1. **Wrong diagnosis.** Coverage is supply; segments are a consumer.
   - The route penalty already accepts any same-σ path from $A$ without moving its optimum.
   - What segments add on the supply side (a pass state plus a short piece, rather than a whole route) is worth a few times in force calls at most. In the one exact family, idealised composites led untied short shots per call but trailed tied ones (§5.2).
2. **Weak anchoring.**
   - Fixed-horizon segments are anchored only at $T$. Where no chain of segments reaches an anchor, they pull toward zero bias (Table 2, "none").
   - Segments that do connect are two half-shots from a pass seed: a composite's material.
   - The relative level of the basins at an interior time arrives only by chaining back to $T$.
3. **"Any source" is false.** Table 1.
4. **The owner's experience has a mechanism (§4.2) and literature support (§4.1).** The usual reason to accept local losses, high full-path variance, is absent on in-support OU-pin certificate runs [OBSERVATION]:
   - Var δ is 0.017–0.051 nats² over the 62 1D runs, 0.024–0.163 on the 6.3–20 kT ladder (w14; the 20 kT rung budget-limited) and 0.17–0.24 at $d=32$ (w11, learned helper, exact step width).
   - Off support it is not: starts outside the training law (w12, +0.3 and −0.6) reached 5.8–32.6 nats², driven by helper error of 1.5–2.2 nats. That is the coverage-failure regime, where the steelman's helper-free routes would apply.
5. **Conflict with TB.** Where the helper's routes differ from physics, segments and TB on data paths pull apart, and the term weights become a new knob [DERIVED].
6. **Cost.** The critic expects the tie's double backprop to rival an MLIP call for crystal graph networks; the partition analysis calls it negligible. Both are DERIVED; neither is measured.

**Steelman.**
- **Helper-free routes.** Anchored segments do not use the helper, which is the accuracy floor [OBSERVATION]. That matters only if helper error blocks composites.
- **High dimension.** With the learned helper at the exact step width, Var δ rose by about 0.005–0.007 nats² per added dimension (a two-point slope the critic computed from w11 at $d=32$ and w9 at $d=2$, the latter at the Brownian-bridge width) [OBSERVATION]. Extrapolated, that is 5–7 nats² at $d\sim10^3$ [CONJECTURE], where centred windows would earn their keep. With the exact helper at the exact width, Var δ is flat in $d$ (0.0053 to 0.0065 nats² from $d=2$ to 128), so the extrapolation is about helper accuracy.
- **A time-free committor readout** (design note §3.4–3.5; Value Matching; [Mitchell & Rotskoff 2024](https://arxiv.org/abs/2408.05879)). Local losses have exact boundary anchors there, and the bias does not depend on the start. It may be the better CV object for the paths-and-CVs goal.

**Alternatives**, in the critic's order:
1. route supply fed as composites to the route penalty;
2. TPS shooting in a buffer (refinement, not discovery);
3. a per-path latent behaviour policy at σ;
4. a mixture of biases, last.

**Where the evidence leaves us.**
- **No analysis disputes the following** (the analyses that address each point in brackets):
  - route supply decides coverage (theory, coverage, critic, tests);
  - for the fixed-variance forward, only same-σ increments are valid (theory, coverage, critic, tests);
  - single-step residuals are biased (theory, partition, critic; coverage asks for at least 20–50 steps);
  - relabelling is exact (theory, coverage; partition for time labels);
  - the collapsed object is an exact zero (theory, coverage, tests);
  - segments, if used, are tied (theory, partition, coverage), windowed rather than single-step (theory, partition, coverage, critic), physics-rolled from pass seeds (theory, coverage, tests), used in the route penalty only (coverage, tests), and anchored by $g$ with the full-path terms kept (theory, partition). The critic would instead pair segments with the exponential horizon (item 2 below).
- **Disputed, with the evidence that would settle each:**
  1. *Primary consumer.* Coverage and the critic favour composites; the theory and partition analyses analysed segments only. Settled by Stage 0c's signal per force call, then by Stage 2 at matched calls.
  2. *Exponential horizon.* The theory, partition and tests analyses would defer it; the critic would use it with segments, and coverage would evaluate it first. Settled by Stage 0d: with a barrier, does the bias go into stopping, and do stop events anchor $G$ at a pass?
  3. *Cost of the tie at crystal scale.* Settled by timing one double-backprop step of the crystal policy against an MLIP call.
  4. *Composites in TB.* The critic's splices enter both terms; coverage and tests use the route penalty only. This memo takes the route penalty only (§5.1).

## 7. Proposed tests (proposal; the owner approves each stage)

**Status, 2026-12-05.** Stages 0a–0d ran (no training, owner go "keep going on any local work"). The measurements are in `docs/results/nsde-stage0-exact-2d-2026-12-05.md`, with code in `analysis/nsde_toys/ground_truth_2d.py`, `stage0.py` and `stage0d.py`. Neither Stage 0 kill condition below was met. Stages 1 and 2 have not run.

**Already done, without training:**
- Tables 1–2;
- the 2D splits, pin teleport and touch yields (`tests.md` Tables 1–4);
- the exact ring signal.

**Toys:**
- **R:** a symmetric ring with two off-line 7 kT passes; exact split 0.5; $T=2$.
- **H:** the three-hole at β = 3 and $T=5$, whose off-line channel carries 21.6%.

**Table 6.** Stages, cheapest first. Costs are from `tests.md` §6. The 2D CPU run time is estimated at 1.0–1.5× the 1D CPU runtime (w13: about 46 min per run), i.e. 50–70 min per 2D run; it has not been measured.

| stage | content | cost | decides |
|---|---|---|---|
| 0a | 2D finite-horizon solver with killed variants; validate against the separable well's 1D table, by halving grid and time steps, and by R's split (0.5 within 1e-3) | ~1 agent-day of code; seconds per solve; ~1 GB of local tables | whether anything downstream can be read |
| 0b | exact control at the training dt: split, B fraction, bias cost, Var δ | minutes of CPU | the references |
| 0c | at the exact and the collapsed drift, on four behaviours (forward from $A$; physics from saddle seeds; forward from those seeds; force-scaled hot from $A$): Var δ, route penalty, composites, and tied segments of 25, 100 and 250 steps and $T/2$, plus a gap arm | minutes of CPU | signal per force call per consumer; whether D2 bites |
| 0d (optional) | exponential-horizon resolvent on the 1D double well | seconds | whether that horizon gets an arm |
| 1 | current recipe on R and H from $u=0$; exact-helper control (H); collapsed start; collapsed start plus force-scaled hot rollouts in the route penalty only; 4 seeds | 1–2 agent-days of code; 24–28 CPU runs, 9–11 h wall at 3 at a time; minimum H-only version 12 runs, 4–5 h | whether collapse occurs and whether the recipe escapes it |
| 2 | from the collapsed start, at matched force calls: control; composites; physics-rolled tied segments; forward-rolled tied segments; data-seeded segments; untied segments; a do-no-harm arm from $u=0$ | ~20 runs, 12–14 h wall; 1–2 agent-days of code | the consumer; tie or not |

**Predicted 0c outcome** [DERIVED]. At the exact drift every entry sits at the dt floor. At the collapsed drift, forward-rolled entries sit at the floor plus leakage, while physics- and hot-rolled entries are large on the touching fraction.

**Readouts.**
- The channel split, plain and reweighted by $\exp(-\delta)$.
- Forward KL to $u^*$, which is the coverage-sensitive one, and reverse KL.
- Bias cost, which ranks routes without ground truth between forwards with correct endpoints [DERIVED].
- The data-path split per round.
- The RMS of $G-\log h$ about its best constant.
- Calls to pass.

**Criteria** (`tests.md` §5, `critic.md` §4).
- **Pass.** A seed passes if its split is within 2 combined SE of the exact split, both KLs are at most max(0.05 nats, 5% of the exact cost), and its reweighted B fraction is within 2 SE.
- **Cover and collapse.** An arm covers if at least 3 of 4 seeds pass. A seed counts as collapsed if its channel-2 share is below 25% of the exact share.
- **Stage 0 kills:**
  - segments, as the coverage consumer, if they have no per-call advantage over composites;
  - the premise, if on-policy and data paths at the collapsed drift already see the cut.
- **Stage 1 stops:**
  - If H from $u=0$ ends with reverse KL above 5× the pass mark in at least 3 of 4 seeds, fix convergence first.
  - If every seed passes and the collapsed start recovers on both toys, shrink Stage 2 to the blindness pair and the do-no-harm arm.
- **Stage 2 rules:**
  - Kill segments if they miss the split in at least 3 of 4 seeds where composites reach it, or if they need at least 2× the calls or the drift KL.
  - Drop the tie if the tied arm is worse than the untied arm at matched calls.
  - Promote segments only if composites fail and segments succeed.

## 8. Decisions for the owner

Each decision gives the recommended answer first. Nothing runs without the owner's go.

1. **Stage 0?**
   - **Yes.** It is cheap: about 1 agent-day of code, minutes of CPU and about 1 GB of local tables.
   - Without it, Stage 1 picks the consumer blind.
2. **First consumer?**
   - **Composites in the existing route penalty**, which need no $G$ and add no new zero set.
   - The one exact family does not settle the order: idealised composites led untied short shots and trailed tied ones (§5.2).
   - Segments enter only as Stage 2 arms, if Stage 0c shows them ahead.
   - Segments first would mean carrying §4's burden unproven.
   - Default: composites.
3. **If segments are built, tie them?**
   - **Yes**: one network and a behaviour-free zero.
   - Untied, the tie is stiff at short windows and $G$ copies $u$.
   - Default: tied.
4. **Budget a per-landscape saddle or NEB search (about 10³ calls each)?**
   - **Yes**: it is the only measured source in Table 5 with a useful touch yield. The touch yield of force-scaled hot rollouts was not measured; Stage 0c can measure it.
   - Without it, coverage rests on hot exploration, which misses cold-favoured channels.
   - On the toys, oracle saddle seeds stand in for the search.
5. **Horizon?**
   - **Keep the fixed $T$ with a time input**, and run Stage 0d first.
   - Switching now gives a time-free $G$, but it changes the target, and on OU most of the bias goes into stopping.
6. **Parametrisation of $G$, if segments are built?**
   - **A free $G$ first**, then per-basin levels as a second arm.
   - Levels first would tie the method to basin labels early.
7. **Object for paths and CVs?**
   - **Keep the half-bridge**, and read the basin-level target and the stopped committor off the Stage 0 grids at no extra cost.
   - A time-free committor as the primary object would be start-free, but would lose Boltzmann-endpoint transport.
8. **Stage 1 after the shutdown?**
   - **The minimum version:** three-hole only, 12 CPU runs, 4–5 h wall.
   - The full version (24–28 runs, 9–11 h) adds the ring's symmetric-collapse test.
