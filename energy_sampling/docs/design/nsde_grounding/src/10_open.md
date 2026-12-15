## 10. Open problems

Each item gives the question, why it matters, what is known and a first step. Costs are in force calls. Sources: battery record `docs/results/nsde-half-bridge-toys-2026-12-03.md`; Stage 0 record `docs/results/nsde-stage0-exact-2d-2026-12-05.md`; segment memo `docs/design/nsde_segment_losses.md`; design note `docs/design/neural_sde_enhanced_sampling.md`.

**Open problem 10.1 [OPEN] (coverage of unseen channels).**

- *Question.* With several channels from $A$ into $B$, does training collapse onto one, and does the recipe escape?
- *Why.* A forward that uses only some channels, with physical bridges inside them and the right endpoint law, is an exact zero of the log-variance loss and the route penalty, and the helper refit keeps its bridges (§6). Its only cost is extra bias, invisible without ground truth.
- *Known.* Every trained toy has had one channel (segment memo :50). The collapsed state's extra bias and how many calls each path source needs to see its wall, without training, are in §6.6–§6.7 (Proposition 6.12, Table 6.1): its own forward and data paths need at least 5.1e6 (three-hole) and 1.3e7 (ring) calls, physics pieces seeded on the wall 420–2.1e4.
- *First step.* The minimum Stage 1 (segment memo §8 item 8; `SCRATCH/nsde_design_dec04/tests.md`:319, local scratch): the recipe on the three-hole toy from $u=0$, from the collapsed start, and from the collapsed start with force-scaled hot rollouts in the route penalty; 4 seeds each, 12 CPU runs, estimated at 4–5 h.

**Open problem 10.2 [OPEN] (the helper at high barriers).**

- *Question.* How can the helper be accurate in the first rounds when barriers are high? The forward follows the current helper's bridges, so helper refits pace training (§9).
- *Known.* At a fixed 5.79e7 calls, neither 20 kT run reached KL ≤ 0.01 nats and both were still improving at the end (Observation 9.7); rounds 1–2 were lost to an overshoot driven by the bare-pin helper (Observation 9.8); without training, a helper seeded on physics paths plus pushed paths landing in $B$ had 10–16 times less error than the bare pin (Observation 9.9). Refits are warm-started and unweighted (`analysis/nsde_toys/half_bridge_1d.py`:877–886), so they may overwrite a seed. Design note D5 (fixed backward or learned helper) is still pending, and O0, the grid comparison meant to decide it, has not run (design note :80).
- *First step.* Rerun the 20 kT rung with the seeded helper and weighted refits, 2 seeds; compare calls to KL ≤ 0.01 with wave 14.

**Open problem 10.3 [OPEN] (amortisation across landscapes and system classes).**

- *Question.* Can one model serve a family of potentials, or a class of systems, more cheaply than separate models, including unseen members? This is the project's stated goal (`SCRATCH/nsde_design_dec04/why_at_all.md` §1.2, local scratch). $u^*$ depends on the whole landscape through $\varphi$, so transfer is a question of data cost.
- *Known.* Only amortisation over starts on one 1D landscape (Observation 9.6): held-out starts passed the KL mark, but the minima were 3.5–8× worse than single-start runs, and the helper error was largest at held-out starts where the OU pin's curvature $|U''(A)|$ nearly vanishes.
- *First step.* The barrier as an input (`why_at_all.md` §7.3; design note reserve test 2): one model with the barrier height $\beta\Delta U$ ($\Delta U$ as in §8.4) drawn uniformly from 6.3–15 kT minus a held-out 9–11 kT window, scored against the summed dedicated budgets; about 2 h of CPU per seed.

**Open problem 10.4 [OPEN] (the underdamped form).**

- *Question.* What is the half-bridge with momenta and noise on the momenta only? Is its target the joint law of positions and momenta, or the position marginal? Crystals need it: an overdamped reference has the same Boltzmann law but different paths, channel weights and rates.
- *Known.* The path density is tractable on momentum increments only (design note Table S2, :119); position increments are invalid for a fixed-variance forward (segment memo :83); a helper with degenerate position steps and a momentum flip is untested (design note §7, risk 12). Related published pieces: exact path-probability ratios for Langevin integrators (Kieninger & Keller 2021) and an underdamped committor control (REACT, eq (25)).
- *First step.* Design note reserve test 3: derive the form and check it against an exact phase-space grid for a 1D underdamped double well, whose solver is not built (design note :965).

**Open problem 10.5 [OPEN] (the cost of the horizon).**

- *Question.* How long must $T$ be on a real system, at $N=T/\Delta t$ calls per path, for physics to reach every relevant basin at moderate exact cost?
- *Known.* On the 1D toy the exact cost is 0.394, 0.2455 and 0.143 nats at $T=1,2,5$ (battery record, Design). For crystal transformations in supercells, about 1e6 steps per path and 6e10 calls per landscape are estimated (`why_at_all.md`:118, local scratch). An exponential random horizon of rate $\gamma$, with stop law $\bar p_\gamma(\cdot\mid A):=\int_0^\infty\gamma e^{-\gamma t}p_t(\cdot\mid A)\,\mathrm dt$, costs about what a fixed horizon costs on a barrier problem: on the 1D double well $\mathrm{KL}(\pi\,\|\,\bar p_\gamma)$ was 0.2353 and 0.1456 nats against 0.2455 and 0.1429 at fixed $T$ equal to the mean horizons 2 and 5, and only 0.048–0.075 of the path KL went into stopping (Stage 0 record, Table 6).
- *First step.* Design note reserve test 4: a small 2D particle crystal with a known shape transition and a brute-force reference.

**Open problem 10.6 [OPEN] (rates).**

- *Question.* How is a rate constant $\mathcal K_{A\to B}$ (transitions per unit time) read from trained models? A kinetic network needs rates, not only lag-$T$ transition probabilities.
- *Known.* The standard readout is the slope in $T$ of a fixed-length transition probability on the plateau $1/\nu_2\ll T\ll1/\nu_1$, from starts drawn from equilibrium in $\mathcal A$ (§7.1). The 1D toy's $T=2$ is off the plateau: $p_T(B\mid A)/T=0.00121$ against the two-state rate $\mathcal K_{A\to B}=\pi(B)\nu_1\approx0.00158$ (§7.1).
- *First step.* Without training, tabulate $p_T(B\mid A)$ over a ladder of $T$ on the 1D grids and size path counts from the estimator's variance (§7).

**Open problem 10.7 [OPEN] (where the Boltzmann samples come from).**

- *Question.* What supplies data endpoints $x_N\sim\pi$ in every basin of a real system, and how much do their errors matter? The toys draw them exactly from the grid $\pi$ (battery record, Design).
- *Known.* The $a=1$ loss needs data with full support, not $\pi$ weights (Proposition 5.10). Consistently, misweighted data endpoints left the end KL unchanged (Observation 9.4). A hot reference annealed to $\beta$ (design note §3.19 item 13) is untested. For a force-scaled hot reference (drift $(\beta_{\rm hot}/\beta)\,b$, noise $\sigma$, stationary law $\pi_{\rm hot}\propto e^{-\beta_{\rm hot}U}$) the minimum bias tends to $\mathrm{KL}(\pi\,\|\,\pi_{\rm hot})$ as $T$ grows, because the ergodic reference's endpoint law tends to $\pi_{\rm hot}$. This is $\frac{d}{2}\left(\beta_{\rm hot}/\beta-1-\ln(\beta_{\rm hot}/\beta)\right)$ for harmonic $U$ in $d$ dimensions only (design note :793–800 states it as general).
- *First step.* On the 10 kT rung, take data endpoints from a force-scaled hot run reweighted to $\beta$, and compare with wave 14 at matched calls.

**Open problem 10.8 [OPEN] (unexplained discrepancies).** Each is small, but each limits how far a reference or a readout can be trusted.

- *Three-hole bias cost.* The exact control's EM bias cost was 2.2% above the grid value at $\Delta t=5\times10^{-3}$ and 1.8% above at $2.5\times10^{-3}$, with split and $B$ fraction within 1.4 SE (Reference values 8.11). Halving $\Delta t$ shrank the excess only about 20%; the grid spacing $\Delta x=0.02$ was not varied for it. First step: redo the grid and the exact-control readout (Stage 0 part 0b) at $\Delta x=0.01$ (`analysis/nsde_toys/ground_truth_2d.py`, `stage0.py`).
- *Evaluation offset.* For 12 learned-helper runs, the trainer's evaluation put the $B$ fraction 0.0015 (SE 0.0004) below a 10× redraw of the saved models (battery record, redraw addendum). First step: rerun the evaluation with the redraw's seeds.
- *Overshoot at $\Delta t=10^{-3}$.* Two recipe runs put $B$ above the exact control's fraction (Observation 9.3). Reweighting by $e^{-\delta}$ repairs the estimate (battery record, reweighting table), not the drift. First step: compare the saved drifts with $u^*$ along exact-control paths, by region.
