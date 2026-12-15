## 9. What has been trained (observations only)

Everything here is [MEASURED]: observations on the toys of §8, not policy. Sources are the battery record `docs/results/nsde-half-bridge-toys-2026-12-03.md` (cited "record :line"), the specs `analysis/nsde_toys/batteries/w*.json`, and the biased-behaviour review in `SCRATCH/nsde_design_dec10/` (local scratch, not in the repository). Waves 1–14 (numbered batches of runs, 2026-12-02 to 12-04) launched 180 runs; each wave holds several arms (one configuration each, named in the record), mostly with 2 seeds per arm. Run files are in `SCRATCH/nsde_toys/out/<wave>/`.

**Scores** (record :20). Final readouts use $2\times10^4$ fresh forward paths per run.

- **KL to the exact drift:** $\mathrm{KL}(F_\theta\,\|\,Q^*) = \tfrac{\beta}{4}\mathbb{E}_F\sum_k|u_\theta-u^*|^2\Delta t$, in nats.
- **Helper error:** the same functional of $b^{\rm pin}+b^{\rm res}_\eta-\mathrm{rev}^*$.
- **$B$ fraction:** compared with $\pi(B)$; one run's SE is 0.0018–0.0021.
- **Training force calls:** path simulations only.

An untrained forward already scores KL 0.079–0.083 nats on every ladder rung (Table 7.3), so only marks of 0.02 nats and below separate trained runs from physics clearly. KL differences below about 0.001 nats are not resolved (record :48).

**O1 criteria**, the scorecard of the first training stage, O1 (§9.1; design note Table 10 and `scorecard.py`). Plain physics passes 3 by construction ($\log w = 0$) and 2 in expectation, about 95% of the time (record :20).

1. $B$ fraction within 2 SE of $\pi(B)$.
2. The importance-sampling estimate of $p_T(B\mid A)$ within 2 SE.
3. $\log w$ spread (its SD about the mean of 40 equal-count endpoint bins) at most twice the exact control's.
4. KL ≤ 0.05 nats (added 2026-12-02).

### 9.1 Stages and waves

**Stages** (the design note's "rungs"; unrelated to the barrier-ladder rungs of §8.4). O1 trains one fixed start on the 1D base system of §8.3, with a cap of $5\times10^7$ force calls. O2 gives the start $A$ to the forward, the helper and $g_\psi$ as an input. Not run: O3 (hot-reference anneal on H) and Stage 1 (training on R and H).

| wave | trainer | what varied | runs |
|---|---|---|---|
| w1–w2 | 1D † | steps per round, optimiser, $c$, $\lambda$, refits, data paths; Brownian pin | 34 |
| w3 | 1D | pin (Brownian / OU), exact helper; default $c$ schedule against route penalty | 14 |
| w4 / w5 | 1D | Brownian-pin / OU-pin recipe across $\Delta t$, $T$, budget, rounds, widths | 16 / 22 |
| w6 | 1D | one knob at a time on the OU-pin recipe | 22 |
| w7, w9, w11 | 2D, $d$-dim | bias direction; $d$ = 2, 8, 32; helper step width at $d = 32$ | 6, 16, 4 |
| w8 | 1D | 8 seeds: learned vs exact helper vs 4× fit paths | 24 |
| w10, w10b | 1D | shallow start; no route penalty; data $B$ share 0.02 / 0.5 | 10 |
| w12, w13 | 1D, O2 | start law on both minima; uniform law with held-out windows | 2 + 2 |
| w14 | 1D | barrier ladder | 8 |

*Waves 1–14 (record :26-36, :370-510). † Waves 1–2 ran an uncommitted predecessor of the 1D trainer, which gave identical readouts on a shared recipe (record :38). Waves 10–14 used frozen trainer copies in `SCRATCH/nsde_toys/frozen/`. Five runs of w4 and w9 ended in a traceback.*

### 9.2 The working recipe, and defaults that fail

**Observation 9.1 [MEASURED]. The trainer's default flags reproduce a failing configuration.** `half_bridge_1d.py` run without flags assembles the components that failed in waves 1–3. Set every row below explicitly.

| flag | default (`half_bridge_1d.py:623-661`) | recipe (`batteries/w5_dec02.json`) | what it sets |
|---|---|---|---|
| `--c_sched` | empty: $c=1$ in rounds 1–6, $\infty$ in round 7 (`:599-603`) | `inf` ×7 | $a = 1$ (TB) in every round |
| `--cert` | 0 | 1.0 | route-penalty weight $\lambda$ |
| `--pin` | `bb` | `ou` | helper default $b^{\rm pin}$ (OU pin with $H_A$) |
| `--noise` | `bb` | `helper` | data paths carried back by the helper |
| `--max_off` | 8192 | 2048 | data-path pool cap |
| `--fwd_steps`, `--refresh_every` | 400, 100 | 2000, 500 | forward Adam steps per round; steps between 512-path refreshes |

*Defaults against the recipe that all later waves build on. Unchanged defaults: 7 rounds; 64 on-policy and 64 data paths per step; 2,048 data paths per round; a maximum-likelihood helper refit on 4,096 fresh forward paths after rounds 1–6; $u_\theta$ an MLP of width 64 and depth 3, with SiLU and a zero output layer; Adam at learning rate $10^{-3}$. O2 adds `--start_law`, `--group 64 --k_starts 8 --center pooled` and `--eval_gts`.*

The full default set was never run. All 14 wave-1 runs without the route penalty (default $c$ schedule, or $c=3$ in rounds 1–6) ended above 0.05 nats, minimum 0.081 (record :266). The closest arm, w1 `base400`, is the defaults plus `--noise helper --max_off 2048`. It ended at KL 0.438 / 0.263 nats with $B$ fractions 0.0364 / 0.0115, against $\pi(B) = 0.0852$ (record :56). The remaining default, `--noise bb`, broke an otherwise working Brownian-pin recipe on its own: $B\le0.0014$ (w2 `cert2k_bbnoise`).

### 9.3 Scorecard

**Observation 9.2 [MEASURED]. Results by recipe family.**

| recipe family (1D; waves 1–6, 8) | runs | KL to exact drift, min / median / max (nats) | runs above 0.05 | all four O1 criteria | criterion 1 after reweighting |
|---|---|---|---|---|---|
| exact helper (grid reversal) | 12 | 0.0003 / 0.0003 / 0.0012 | 0 | 10 | 10 |
| route penalty, $c=\infty$, OU pin (the recipe) | 62 | 0.0017 / 0.0049 / 0.0118 | 0 | 35 | 59 |
| route penalty, $c=\infty$, Brownian pin | 32 | 0.0025 / 0.0219 / 0.1418 | 6 | 9 | 26 |
| default $c$ schedule, OU pin | 4 | 0.0337 / 0.0414 / 0.0479 | 0 | 2 | 4 |
| default $c$ schedule, Brownian pin (one arm $c = 3$) | 14 | 0.0808 / 0.3254 / 0.9362 | 14 | 0 | 14 |
| route penalty, helper never refit | 4 | 0.2400 to 0.7005 | 4 | 0 | 1 |
| route penalty, Brownian-bridge data paths | 2 | 0.2871 / 0.3589 / 0.4308 | 2 | 0 | 2 |

*Final readouts of every finished 1D run of waves 1–6 and 8 (record :254-263, :324-346). The 62 recipe runs span $T = 1, 2, 5$, $\Delta t = 10^{-3}$, budgets of 1/8 to 2.7× the base, and single-knob changes. The last column re-judges criterion 1 on the $e^{-\delta}$-weighted $B$ fraction of a fresh draw (§7). The exact-helper row mixes losses and pins (`J_exact` ran the default $c$ schedule, `cert_exact` the Brownian pin); the matched learned-against-exact comparison is wave 8, seeds 4–11 of each (Observation 9.3, record :175-181).*

**Observation 9.3 [MEASURED]. Endpoint mass and generality.**

- **Endpoint mass.**
    - The learned-helper runs undershoot $B$. Their pooled $\log(B/\pi(B))$ is $-0.038\pm0.015$ on the trainer's evaluation and $-0.019\pm0.014$ on a $2\times10^5$-path redraw (12 runs). The exact helper gives $-0.003\pm0.009$ and $-0.005\pm0.006$ (record :179-180, :298-299).
    - Reweighting by $e^{-\delta}$ removes the bias. Over the 62 recipe runs the mean moves from $-0.025$ to $-0.000$, at median ESS 0.975 (minimum 0.942) and $\operatorname{Var}\delta$ of 0.017–0.051 nats² (record :340, :348).
    - At $\Delta t = 10^{-3}$ the recipe overshoots: 0.0942 and 0.0901, against the exact control's $0.0853\pm0.0007$ (record :315-318).
- **Generality.**
    - $T = 1$ and $T = 5$: KL 0.002–0.007.
    - Shallow start, exact cost 3.332 nats: 0.013 with the OU pin, 0.050–0.059 with the Brownian pin (record :383-386).
    - 2D: the bias axis lies at 28.8–32.0°, against 30° exact.
    - $d = 2$, 8, 32: KL 0.005–0.006, 0.012 and 0.042–0.056. The exact helper gives 0.002 at $d = 8$ and 0.019–0.021 at $d = 32$.
    - At $d = 32$ with the exact chain step width (w11): exact helper 0.005–0.006, learned 0.039–0.045. The learned helper's error stays at 0.16–0.20 nats (record :277, :434-447).

### 9.4 Ablations

**Observation 9.4 [MEASURED]. What is load-bearing.** One change to the recipe per item.

- **Route penalty off** (w10 `nopen_ou`; record :392-396). This is the failure endpoint checks miss.
    - Routes: KL 1.894 / 2.738 nats; bias cost 2.19 / 2.94, against 0.246 exact; 74% / 91% of $B$-landing paths past $x^\ddagger$ by $t = 0.5$, against $0.069\pm0.003$.
    - Endpoints looked right after reweighting: $B$ 0.0879 / 0.0882, ESS 0.939 / 0.947. The plain $B$ fraction, 0.0973 / 0.0788, failed criterion 1, as it does in 26 of the 62 recipe runs; the IS estimate passed criterion 2 (`SCRATCH/nsde_toys/out/w10_dec03/nopen_ou_s{0,1}.json`, `final`).
    - The $\log w$ spread separated it: 2.87 / 3.52, against a floor of 0.23 / 0.25. With $\lambda = 1$ the same seeds end at 0.004 / 0.005.
- **Default $c$ schedule** (no penalty; results in Observation 9.2). Rounds 1–6 target $\rho_{1/2}$, with $\rho_{1/2}(B) = 0.0137$. Rounds 2–6 sent only 0.3–1.2% of paths to $B$, so the helper was fit on few $B$ routes. Round 7 then switched to $c = \infty$ with no refit after it, and the helper error rose from 0.015 to 0.063 nats (OU pin) and from 0.04 to 0.42 (Brownian pin). Source: report `SCRATCH/nsde_toys/doc/half_bridge_report.html`:394, one run each.
- **Pin.**
    - Matched pair (w3): OU 0.0040 / 0.0046 against Brownian 0.0278 / 0.0370.
    - Tracebacks (CUDA index asserts) hit 2 of 16 w4 runs and 3 of 4 Brownian-pin runs at $d\ge8$. Of the w4 pair, one followed KL blow-ups to 1,469 and 15,753 nats; the other followed a round with $B$ at 0.80 from which it had recovered. No OU-pin run had one (0 of 88; record :271, :277).
    - Outside w3, pin and steps per round are confounded.
- **No helper refit.** OU pin: KL 0.240 / 0.252, $B$ 0.31. Brownian pin: 0.571 / 0.700, $B\le0.0023$.
- **Penalty weight.** $\lambda = 0.3$: 0.118 / 0.101 (Brownian pin). $\lambda = 3$: 0.002 / 0.004 (OU pin).
- **No measurable effect** (w5, w6), all within 0.0017–0.0118: learning rate ×0.3 to ×3, widths 32–128, time features, batch 256, helper steps 500–6k, helper widths 32–128, 4 rounds, 1k–4k steps per round.
- **Data endpoints misweighted** ($B$ share 0.02 or 0.5; w10b). End KL was unchanged at 0.003–0.006. Oversampling $B$ cost one extra refit round to KL ≤ 0.01: 37.4–37.9M calls against 29.7–30.8M for the same-seed control (the `SCRATCH/nsde_design_dec10/` review's independent check).

### 9.5 Force-call cost

A base run draws 57,856 paths at 1,001 force calls each (1,000 with the Brownian pin), for $5.79\times10^7$ in all; this exceeds O1's cap. The paths are 4,096 initial forward paths, then per round 2,048 data paths, 3 × 512 refreshes and 4,096 end-of-round forward paths (`half_bridge_1d.py:789-862`). Evaluation is not counted.

**Observation 9.5 [MEASURED]. Calls to a KL mark.**

| arm (runs) | calls to KL ≤ 0.02 | calls to KL ≤ 0.01 | end KL (nats) |
|---|---|---|---|
| recipe, learned helper (12) | 22.0–29.7M | 29.7–38.4M | 0.0027–0.0107 |
| recipe, exact helper (10) | 6.7–7.2M | 7.2–11.8M | 0.0003–0.0009 |
| 4k steps per round (2) | 22.0M | 22.0–29.7M | 0.0029–0.0043 |
| 1k steps per round (2) | 29.7–37.4M | 37.9–42.5M | 0.0068–0.0071 |
| 1/8 of the paths per round (2) | 2.8–2.9M | 4.7M | 0.0086–0.0118 |

*Training calls at the first probe below each mark (`SCRATCH/nsde_design_dec10/calls_to_mark.txt`). Probes run every 500 steps on 512 paths, but on 64 paths at 1/8 budget, where one seed went back above 0.01 in 7 of the next 11 probes. Marks ignore $B$.*

**Reading the table.**

- The exact helper's counts are set by the 6.15M calls drawn before training and the first probe.
- With the learned helper the clock is refit rounds. KL ≤ 0.01 came in round 5 at 1k steps per round, rounds 4–5 at 2k and rounds 3–4 at 4k.

### 9.6 Start conditioning (stage O2)

**Observation 9.6 [MEASURED]** (record :449-506). One run per seed, on one single-start budget ($5.79\times10^7$ calls).

- **w12, starts drawn from both minima.**
    - KL 0.011 / 0.015 at the deep minimum and 0.030 / 0.029 at the shallow one. Single-start runs give 0.004 / 0.005 and 0.013.
    - At unseen starts $+0.3$ and $-0.6$: KL 0.816–2.024, ESS 0.005–0.111.
- **w13, uniform law on $[-1.2,1.2]$,** minus windows of half-width 0.075 at $-0.6$, $-0.3$, 0, $+0.3$, $+0.6$.
    - All five held-out starts passed $\max(0.05,\,5\%$ of their cost$)$: KL 0.014–0.038. The reweighted $B$ fraction stayed within $|z|\le1.20$, where $z$ is its distance from $\pi(B)$ in SE.
    - The minima lost accuracy: 0.029 / 0.032 at the deep one (about 6–8× single-start; seed 0's reweighted $z = -2.11$). At the shallow one, 0.063 / 0.046 (3.5–4.8×), still falling at round 7.
    - The helper error at $\pm0.6$ was 0.422–1.186 nats, where the OU pin's curvature $|U''(A)| = |12A^2-4|$ is 0.32; it vanishes at $\pm0.577$.
- **Not scored:** O2's criterion, fewer calls than five O1 runs.

### 9.7 The helper at high barriers

**Observation 9.7 [MEASURED]. Barrier ladder (wave 14).**

| barrier (kT) | calls to KL ≤ 0.05 | calls to KL ≤ 0.01 | end KL (nats) | exact cost (nats) | end helper error (nats) | ESS fraction |
|---|---|---|---|---|---|---|
| 6.31 | 2.20e7 / 2.72e7 | 2.97e7 / 4.51e7 | 0.0028 / 0.0068 | 0.246 | 0.008 / 0.021 | 0.973–0.975 |
| 10 | 2.97e7 / 2.97e7 | 5.38e7 / never | 0.0071 / 0.0233 | 0.547 | 0.012 / 0.044 | 0.92–0.97 |
| 15 | 4.56e7 / 3.74e7 | never | 0.0193 / 0.0209 | 0.948 | 0.023 / 0.050 | 0.94–0.96 |
| 20 | never / 5.28e7 | never | 0.0668 / 0.0459 | 1.344 | 0.163 / 0.103 | 0.82–0.90 |

*The recipe unchanged, at a budget of $5.79\times10^7$ calls; seeds 0 / 1; marks require $B$ within 2 SE (record :519-540). Compare the calls with the budget. Plain $B$ is off by $-4.2$ to $-5.5$ SE (seed 0) and $+2.1$ to $+6.3$ SE (seed 1). All 8 runs are within 2 SE after reweighting.*

**Observation 9.8 [MEASURED]. At 20 kT, rounds 1–2 were lost to an overshoot driven by the bare-pin helper.** Sources: `SCRATCH/nsde_toys/out/w14_ladder_dec04/beta20_s{0,1}.json`, and the `SCRATCH/nsde_design_dec10/` review's theory analysis and its independent check.

- **Round 1.** KL 51.7 / 49.1 nats and $B$ fraction 0.926 / 0.789, against $\pi(B) = 0.0777$. Helper error 40.3 / 40.5 nats.
- **Round 2.** KL 27.6 / 24.3, $B$ 0.976 / 0.951.
- **Recovery.** Round 3 reached 2.99 / 0.90, and the runs ended still falling. These two rounds cost 19.5M of 57.9M calls.

**Observation 9.9 [MEASURED]. Without training, a seeded helper has 10–16 times less error than the bare pin.** Sources: `SCRATCH/nsde_design_dec10/theory/helper_prefit_1d.py`, `adversarial_theory/helper_datapaths_check.py`.

The check is one maximum-likelihood fit at 20 kT, with a basis-function stand-in for the trainer's MLP. The seed set is 4,096 physics paths plus the $B$-ending paths of a same-$\sigma$ behaviour, the "mirror push": $u_{\rm beh} = 2U'$ on the ascent $[A,x^\ddagger]$, zero elsewhere. Each push path carries its Girsanov weight $\mathrm dP/\mathrm d\mu_{\rm beh}$ ($\mu_{\rm beh}$ the push's path law, a behaviour law in the sense of §5), normalised within its endpoint bin.

| helper fitted on | error on exact-control paths (nats) | own $B$ data paths crossing before $t = 0.05$ | error per own $B$ data path (nats) |
|---|---|---|---|
| nothing (bare OU pin) | 1.28; 1.43–1.49 | 98% | about 30 |
| physics paths only (`--prefit 1`) | 1.31 | 98% | about 30 |
| exact-control paths | 0.111–0.120 | 16–19% | 6.7–7.7 |
| physics + push paths ending in $B$ (weighted or not) | 0.091–0.129 | 2–6% | 1.0–2.3 |

*Bare-pin cell: the theory analysis's single seed, then the independent check's two seeds. The right two columns score each helper on the data paths it generates, which is what the loss consumes.*

Whether seeding removes the overshoot in training is untested (Open problem 10.2).
