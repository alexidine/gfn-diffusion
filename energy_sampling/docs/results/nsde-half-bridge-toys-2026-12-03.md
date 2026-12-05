# Start-conditioned half-bridge on toys with exact answers: training recipes, waves 1-9 (1D, 2D, d-dim)

*Battery record. Closed 2026-12-03. Code at commit `9f106814` (trainers as last changed: 1D `80ae934b`, 2D `92ffcaae`, d-dim `60990189`; waves 1-2 ran on an uncommitted predecessor of the 1D trainer, see Design). Not a finding.*

## Design

The question: for the owner's start-conditioned sampler (`docs/design/neural_sde_enhanced_sampling.md` §3.19, ladder rung O1 in its Table 10), which training recipe brings the final forward drift to the exact minimum-bias drift u* and the endpoint mass in basin B to π(B), at what training force-call cost, and how the result moves with rollout length, step, budget and dimension. Every arm is scored against an exact grid answer.

Harness `analysis/nsde_toys/`: `ground_truth.py` (exact u*, physical reversal rev*, p_T and π on a grid, by the square-root approximation (SqRA) of the generator), `half_bridge_1d.py`, `half_bridge_2d.py`, `half_bridge_nd.py` (trainers), `battery.py` (runs a battery json, 3-6 processes at a time per battery behind a free-VRAM gate), `scorecard.py`, `frontier.py`, `g_readout.py`, `plot_run.py` / `plot_run_2d.py` / `plot_run_nd.py`, `record_tables.py` (prints every table below from the run jsons, and the g-readout table from the runs' checkpoints and grids). Battery specs: `analysis/nsde_toys/batteries/*.json`; each spec's `note` states its question.

System (all waves unless the arm says otherwise): U(x) = (x² − 1)² + 0.25x, β = 5, σ² = 2/β, start A = −1.0299 (the deeper minimum), B = {x > 0.0627} (beyond the barrier top), horizon T = 2, Euler-Maruyama dt = 2e-3 (1,000 steps per path). Grid values: π(B) = 0.0852, p_T(B|A) = 0.00242, KL(π‖p_T(·|A)) = 0.2455 nats (the cost of the exact bias). T = 1: p_T(B|A) = 0.00087, KL 0.394; T = 5: 0.00691, 0.143. 2D (wave 7) and d-dim (wave 9): the same U along e = (cos 30°, sin 30°) in the (x1, x2) plane and d − 1 independent OU directions with curvature κ = 4 across; the exact answer factorises, and u* along the complement is σ²a_y e^{−2κ(T−t)} y, at most 9e-7·y (at t = T).

What every arm shares (the trainer's mechanics; definitions in the 1D docstring):
- Forward drift b + u_θ(x, t), u_θ an MLP (width 64, depth 3, SiLU, zero-init output), Adam LR 1e-3, β2 0.999. Physics (u = 0) is the fixed reference.
- Helper: a backward Euler-Maruyama kernel pinned at A, drift = pin + learned residual r_φ (zero-init). `--pin bb` is the Brownian bridge to A; `--pin ou` is b(x) − 2H(x − A)/expm1(2Ht), H = U''(A) (2D/d-dim: H_e along e and κ across). It is refit after every round except the last (rounds 1-6 of the default 7); round 1 runs on the pin alone unless `--prefit 1` by one-step maximum likelihood on the 4,096 forward paths drawn at the end of the round (2,000 steps, 16,384 pairs per step). `--helper_exact 1` replaces it by the grid's physical reversal (the pin is used only where the grid reversal is undefined).
- Forward loss per round, helper frozen: batch variance of δ = D_θ + aK over 64 on-policy + 64 data paths per step, where D_θ = log P_F − log P_phys (forward against physics, path by path), K = log P_phys − log π̃(x_T) − log P_B (physics against the target read backwards through the helper), and a = c/(1 + c). `--c_sched` sets c per round; the **default c schedule** is c = 1 for rounds 1-6 and c = ∞ in round 7, with no certificate. `--cert λ` adds λ·mean (log w − g_ψ(x_T))², log w = −D_θ, g_ψ a small learned function of the endpoint: the route certificate, zero iff the forward's bridges are physical.
- Data paths: endpoints drawn from π, noised back to A by the current helper (`--noise helper`, 2,048 per round, pool capped at `--max_off` 2048) or by the Brownian bridge (`--noise bb`).
- On-policy pool: the 4,096 paths drawn at the previous round end (the initial forward's at round 1); the oldest 512 are replaced by fresh forward draws every `--refresh_every` steps. 7 rounds of `--fwd_steps` steps.
- Training force calls count path simulations only (initial and end-of-round forward draws, refresh draws, noised data paths; 1,000 calls per path, 1,001 with the OU pin); gradient steps reuse stored forces. 5.79e7 for the base budget. O1's stated cap (Table 10) is 5e7 at dt = 2e-3 and 1e8 at dt = 1e-3.
- Final readouts on 2e4 fresh forward paths: B fraction; importance-sampling (IS) estimate of p_T(B|A); spread of the endpoint-regressed log w (SPR) against the exact control's at the same dt (the "floor"); KL to the exact drift, (β/4)E∫|u − u*|²dt on the forward's own paths ("reverse"); the same on exact-control paths ("forward", waves 3-9 only); bias cost; helper error against rev* on the first 4,096 of those paths. Scored criteria (`scorecard.py`): Table 10's three O1 criteria (B within 2 SE of π(B); IS within 2 SE of p_T(B|A); SPR ≤ 2× floor) plus a KL ≤ 0.05 nats threshold added in `scorecard.py` on 2026-12-02. Plain physics (u = 0) meets SPR by construction (log w = 0) and IS in expectation (its estimate is unbiased, so it passes the 2-SE test about 95% of the time).

Recipes named below by content:
- **OU-pin certificate recipe**: c = ∞ every round, certificate λ = 1, OU pin, helper noising, 2k forward steps × 7 rounds (arms `cert_ou`, `R2*`, `R2d*`, `d*_ou`).
- **Brownian-pin 8k certificate recipe**: the same with the Brownian pin and 8k steps (arms `cert8k`, `Rstar*`).

| wave | question (from the spec's note) | common flags (beyond `--device cuda --threads 2`) | arms | seeds | trainer |
|---|---|---|---|---|---|
| w1_dec02 | is it under-training? steps per round at matched force calls; one knob each at 2k steps | `--noise helper --max_off 2048` (default c schedule, Brownian pin) | 8 | 0, 1 | 1D predecessor |
| w2_dec02 | c = ∞ every round + certificate at 2k steps; one knob each, with controls for helper refits and noising | `--noise helper --max_off 2048 --c_sched inf×7 --cert 1.0 --fwd_steps 2000 --refresh_every 500` (Brownian pin) | 9 | 0, 1 | 1D predecessor |
| w3_dec02 | helper pin (bb vs ou), exact helper, optimiser changes; default c schedule vs certificate | `--noise helper --max_off 2048 --fwd_steps 2000 --refresh_every 500` | 7 | 0, 1 | 1D `80ae934b` |
| w4_dec02 | the Brownian-pin 8k certificate recipe across seeds, dt, T, budget, rounds; width 128 + time features at 2k steps | `--noise helper --max_off 2048 --c_sched inf×7 --cert 1.0 --fwd_steps 8000 --refresh_every 2000` | 8 | 2, 3 | 1D `80ae934b` |
| w5_dec02 | the OU-pin certificate recipe across seeds, dt, T, budget (1/2, 1/4, 1/8), rounds, 1k steps, width 32, λ = 3 | `--noise helper --max_off 2048 --c_sched inf×7 --cert 1.0 --pin ou --fwd_steps 2000 --refresh_every 500` | 11 | 2, 3 | 1D `80ae934b` |
| w6_dec02 | one knob each on the OU-pin certificate recipe: LR, width, time features, steps, batch, helper steps and width, no helper fit | as w5 | 11 | 2, 3 | 1D `80ae934b` |
| w7_2d_dec02 | 2D: does the learned bias point along e? | `--noise helper --max_off 2048 --pin ou --fwd_steps 2000 --refresh_every 500` | 3 | 0, 1 | 2D `92ffcaae` |
| w8_dec03 | B-fraction undershoot of the OU-pin certificate recipe: learned vs exact helper vs `--n_fit 16384` | as w5 | 3 | 4-11 | 1D `80ae934b` |
| w9_nd_dec03 | d = 2, 8, 32 (1, 7, 31 non-reactive dims): OU pin vs Brownian pin; exact helper at d = 8, 32 | `--noise helper --max_off 2048 --c_sched inf×7 --cert 1.0 --fwd_steps 2000 --refresh_every 500` | 8 | 0, 1 | d-dim `60990189` |

Waves 1-2 ran on the 1D trainer before `80ae934b` added `--pin`, `--helper_exact`, `--prefit` and `--helper_beta2` (38 flags against 42); their jsons lack those keys and their checkpoints hold no g network. One recipe ran under both trainers at the same seeds: w1 `steps2k_cert`, w2 `cert2k` and w3 `cert_bb_ref` give the same B fractions, KL and helper errors to every printed digit (final readouts differ by 4e-9 to 7e-6 relative; the exact-control floors agree to about 1e-16). w2 `cert8k` and w4 `Rstar` are the same recipe at different seeds. Repeats of a recipe and seed under unchanged code were bit-identical in training and in every readout except the log w spread (about 1e-16 relative): w1 `steps2k_cert` against w2 `cert2k`. The 2D trainer and the d-dim trainer at d = 2 (w7 `R2d` against w9 `d2_ou`, seeds 0 and 1) gave identical training curves and readouts apart from the log w spread and its |y_T|² slope (at most 3e-15 relative) and, at seed 1, the helper error on exact-control B paths (1e-10 relative).

All runs on one local GPU (RTX 5080 Laptop, 16 GB): 3-6 runs per battery, batteries overlapping (at least 14 runs at once while w4-w6 overlapped); wall time per 1D run 215-5,163 s.

## Data

Local only (`SCRATCH/` is git-ignored): `energy_sampling/SCRATCH/nsde_toys/out/<wave>/<arm>_s<seed>.{json,pt,log}`, plus `scorecard.md`, `scorecard.json` and `probes.png` per wave. The json holds args, grid scalars, per-round readouts, training curves and final readouts; the pt holds the forward and helper networks, plus the g network from wave 3 on. Ground-truth grids: `SCRATCH/nsde_toys/out/gt_adw_b5_T{1,2,5}.npz`, `gt_adw_b5_T2_dt1e-3.npz`. Figures: `SCRATCH/nsde_toys/out/figs_dec03/` (`frontier.png`; `w3_cert_s0/` curves, helper and drift maps for w3 `cert_bb_ref`, `cert_ou`, `cert_exact` seed 0; `g_readout.png`), `w1_dec02/figs_cert/`, `w2_dec02/figs_cert8k/`, `w7_2d_dec02/figs/` (2D curves, drift and arrow maps), `w9_nd_dec03/figs/` (d-dim), and `SCRATCH/nsde_toys/out/figs/` (the pre-battery single runs). Runs whose log ends in a traceback (a CUDA device-side index-out-of-bounds assert, reported at the readout line that follows the grid lookup) have no json: `w4_dec02/Rstar_T5_s3`, `w4_dec02/Rstar_dt1e-3_s2`, `w9_nd_dec03/d32_bb_s0`, `w9_nd_dec03/d32_bb_s1`, `w9_nd_dec03/d8_bb_s0`.

## Measurements

Per-wave tables: one row per arm, values per seed in seed order, printed by `record_tables.py` from the final jsons; each B, KL and pass cell rests on the 2e4 evaluation paths of one run (helper error on the first 4,096 of them); force calls are training counts. "Passing" counts runs meeting each scored criterion (Design). Resolution: for B fractions near π(B) the per-run SE is 0.0018-0.0021 (binomial, 2e4 paths), so two runs' B fractions within ~0.006 (2 SE of a difference) are within evaluation noise. The run-to-run SD of log(B/π), evaluation SE (0.023) included, is 0.029 with the exact helper (10 runs) and 0.052 with the learned OU-pin helper (12 runs): a 2-seed learned-helper arm's mean has SE ≈ 0.037, so only shifts beyond ~±0.07 from π(B), or ~±0.10 between two 2-seed arms, are resolved at 2 SE. In 1D the exact-helper runs end at KL 0.0003-0.0012 nats (12 runs), the forward's own training residual; KL differences below ~0.001 nats are not resolved.

### Wave 1 (default c schedule unless noted, Brownian pin; one c = 3 arm, one certificate arm)

Common: helper noising, data pool 2,048; 400-8k steps per round as flagged; seeds 0-1.

| arm | flags beyond the wave's common flags | seeds run | B fraction per seed (π(B) = 0.0852 unless noted) | KL to exact drift per seed (nats) | helper error per seed (nats) | training force calls | runs passing B / IS / SPR / KL |
|---|---|---|---|---|---|---|---|
| base400 | `--fwd_steps 400 --refresh_every 100` | 2 of 2 | 0.0364 / 0.0115 | 0.438 / 0.263 | 0.329 / 0.095 | 5.79e+07 | 0 / 2 / 0 / 0 |
| steps2k | `--fwd_steps 2000 --refresh_every 500` | 2 of 2 | 0.0718 / 0.0829 | 0.468 / 0.936 | 0.338 / 0.754 | 5.79e+07 | 1 / 2 / 0 / 0 |
| steps8k | `--fwd_steps 8000 --refresh_every 2000` | 2 of 2 | 0.0816 / 0.0946 | 0.081 / 0.147 | 0.073 / 0.136 | 5.79e+07 | 1 / 2 / 0 / 0 |
| steps2k_zoo | `--fwd_steps 2000 --refresh_every 500 --sched warmcos --warmup 200 --beta2 0.99 --ema 0.999` | 2 of 2 | 0.0862 / 0.0523 | 0.228 / 0.086 | 0.104 / 0.065 | 5.79e+07 | 1 / 2 / 0 / 0 |
| steps2k_lr3e-4 | `--fwd_steps 2000 --refresh_every 500 --lr 3e-4` | 2 of 2 | 0.0280 / 0.0291 | 0.541 / 0.189 | 0.284 / 0.086 | 5.79e+07 | 0 / 2 / 0 / 0 |
| steps2k_balB50 | `--fwd_steps 2000 --refresh_every 500 --data_B_share 0.5` | 2 of 2 | 0.0906 / 0.1040 | 0.328 / 0.543 | 0.203 / 0.337 | 5.79e+07 | 0 / 2 / 0 / 0 |
| steps2k_c3 | `--fwd_steps 2000 --refresh_every 500 --c 3` | 2 of 2 | 0.0596 / 0.0755 | 0.322 / 0.416 | 0.211 / 0.316 | 5.79e+07 | 0 / 2 / 0 / 0 |
| steps2k_cert | `--fwd_steps 2000 --refresh_every 500 --c_sched inf,inf,inf,inf,inf,inf,inf --cert 1.0` | 2 of 2 | 0.0804 / 0.1164 | 0.028 / 0.037 | 0.085 / 0.097 | 5.79e+07 | 0 / 2 / 2 / 2 |

### Wave 2 (certificate, Brownian pin)

Common: c = ∞ every round, certificate λ = 1, Brownian pin, helper noising, 2k steps × 7 rounds unless flagged; seeds 0-1.

| arm | flags beyond the wave's common flags | seeds run | B fraction per seed (π(B) = 0.0852 unless noted) | KL to exact drift per seed (nats) | helper error per seed (nats) | training force calls | runs passing B / IS / SPR / KL |
|---|---|---|---|---|---|---|---|
| cert2k | `(none)` | 2 of 2 | 0.0804 / 0.1164 | 0.028 / 0.037 | 0.085 / 0.097 | 5.79e+07 | 0 / 2 / 2 / 2 |
| cert8k | `--fwd_steps 8000 --refresh_every 2000` | 2 of 2 | 0.0856 / 0.0857 | 0.013 / 0.013 | 0.050 / 0.049 | 5.79e+07 | 2 / 2 / 2 / 2 |
| cert2k_zoo | `--sched warmcos --warmup 200 --beta2 0.99 --ema 0.999` | 2 of 2 | 0.0799 / 0.0963 | 0.021 / 0.022 | 0.066 / 0.059 | 5.79e+07 | 0 / 2 / 2 / 2 |
| cert8k_zoo | `--fwd_steps 8000 --refresh_every 2000 --sched warmcos --warmup 800 --beta2 0.99 --ema 0.999` | 2 of 2 | 0.0864 / 0.0850 | 0.013 / 0.012 | 0.054 / 0.051 | 5.79e+07 | 2 / 2 / 2 / 2 |
| cert2k_lam0.3 | `--cert 0.3` | 2 of 2 | 0.0639 / 0.0920 | 0.118 / 0.101 | 0.140 / 0.155 | 5.79e+07 | 0 / 2 / 0 / 0 |
| cert2k_lam3 | `--cert 3.0` | 2 of 2 | 0.0965 / 0.1782 | 0.019 / 0.076 | 0.100 / 0.095 | 5.79e+07 | 0 / 2 / 2 / 1 |
| cert2k_norefit | `--helper_steps 0` | 2 of 2 | 0.0023 / 0.0001 | 0.571 / 0.700 | 3.493 / 3.563 | 5.79e+07 | 0 / 1 / 0 / 0 |
| cert2k_bbnoise | `--noise bb --max_off 8192` | 2 of 2 | 0.0014 / 0.0002 | 0.287 / 0.431 | 0.042 / 0.237 | 5.79e+07 | 0 / 1 / 1 / 0 |
| cert2k_r12 | `--c_sched inf,inf,inf,inf,inf,inf,inf,inf,inf,inf,inf,inf` | 2 of 2 | 0.0918 / 0.0777 | 0.009 / 0.009 | 0.037 / 0.027 | 9.63e+07 | 0 / 2 / 2 / 2 |

### Wave 3 (pins, exact helper, optimiser changes)

Common: helper noising, 2k steps × 7 rounds; Brownian pin unless flagged. `J_*` arms use the default c schedule; `cert_*` arms use c = ∞ every round with the certificate. Seeds 0-1.

| arm | flags beyond the wave's common flags | seeds run | B fraction per seed (π(B) = 0.0852 unless noted) | KL to exact drift per seed (nats) | helper error per seed (nats) | training force calls | runs passing B / IS / SPR / KL |
|---|---|---|---|---|---|---|---|
| J_exact | `--helper_exact 1` | 2 of 2 | 0.0860 / 0.0922 | 0.001 / 0.001 | 0.000 / 0.000 | 5.79e+07 | 1 / 2 / 2 / 2 |
| J_ou | `--pin ou` | 2 of 2 | 0.0853 / 0.0799 | 0.043 / 0.034 | 0.055 / 0.038 | 5.79e+07 | 1 / 2 / 2 / 2 |
| J_fix3 | `--pin ou --reset_opt 1 --sched warmcos --lr_min 1e-3 --warmup 100 --prefit 1` | 2 of 2 | 0.0801 / 0.0838 | 0.040 / 0.048 | 0.039 / 0.048 | 5.79e+07 | 1 / 2 / 2 / 2 |
| cert_exact | `--c_sched inf,inf,inf,inf,inf,inf,inf --cert 1.0 --helper_exact 1` | 2 of 2 | 0.0843 / 0.0866 | 0.000 / 0.000 | 0.000 / 0.000 | 5.79e+07 | 2 / 2 / 2 / 2 |
| cert_ou | `--c_sched inf,inf,inf,inf,inf,inf,inf --cert 1.0 --pin ou` | 2 of 2 | 0.0858 / 0.0836 | 0.004 / 0.005 | 0.008 / 0.017 | 5.79e+07 | 2 / 2 / 2 / 2 |
| cert_fix3 | `--c_sched inf,inf,inf,inf,inf,inf,inf --cert 1.0 --pin ou --reset_opt 1 --sched warmcos --lr_min 1e-3 --warmup 100 --prefit 1` | 2 of 2 | 0.0831 / 0.0823 | 0.004 / 0.003 | 0.012 / 0.013 | 5.79e+07 | 2 / 2 / 2 / 2 |
| cert_bb_ref | `--c_sched inf,inf,inf,inf,inf,inf,inf --cert 1.0` | 2 of 2 | 0.0804 / 0.1164 | 0.028 / 0.037 | 0.085 / 0.097 | 5.79e+07 | 0 / 2 / 2 / 2 |

### Wave 4 (Brownian-pin 8k certificate recipe, seeds 2-3)

Common: c = ∞ every round, certificate λ = 1, Brownian pin, helper noising, 8k steps × 7 rounds unless flagged. Each `--gt` arm is scored against its own grid.

| arm | flags beyond the wave's common flags | seeds run | B fraction per seed (π(B) = 0.0852 unless noted) | KL to exact drift per seed (nats) | helper error per seed (nats) | training force calls | runs passing B / IS / SPR / KL |
|---|---|---|---|---|---|---|---|
| Rstar | `(none)` | 2 of 2 | 0.0803 / 0.0896 | 0.012 / 0.013 | 0.048 / 0.055 | 5.79e+07 | 0 / 2 / 2 / 2 |
| Rstar_dt1e-3 | `--gt gt_adw_b5_T2_dt1e-3.npz` | 1 of 2 (seed 2: no final json) | 0.0864 | 0.022 | 0.091 | 1.16e+08 | 1 / 1 / 1 / 1 |
| Rstar_T1 | `--gt gt_adw_b5_T1.npz` | 2 of 2 | 0.0858 / 0.0869 | 0.003 / 0.004 | 0.010 / 0.017 | 2.89e+07 | 2 / 2 / 2 / 2 |
| Rstar_T5 | `--gt gt_adw_b5_T5.npz` | 1 of 2 (seed 3: no final json) | 0.0810 | 0.013 | 0.059 | 1.45e+08 | 0 / 1 / 1 / 1 |
| Rstar_half | `--n_fit 2048 --n_off 1024 --max_off 1024 --n_refresh 256` | 2 of 2 | 0.0819 / 0.0995 | 0.017 / 0.034 | 0.070 / 0.142 | 2.89e+07 | 1 / 2 / 2 / 2 |
| Rstar_quarter | `--n_fit 1024 --n_off 512 --max_off 512 --n_refresh 128` | 2 of 2 | 0.1376 / 0.0983 | 0.083 / 0.022 | 0.135 / 0.096 | 1.45e+07 | 0 / 2 / 2 / 1 |
| Rstar_r4 | `--c_sched inf,inf,inf,inf` | 2 of 2 | 0.0888 / 0.1086 | 0.008 / 0.022 | 0.043 / 0.066 | 3.48e+07 | 1 / 2 / 2 / 2 |
| R2k_w128_tf4 | `--fwd_steps 2000 --refresh_every 500 --width 128 --tfeat 4` | 2 of 2 | 0.0402 / 0.0649 | 0.134 / 0.142 | 0.183 / 0.184 | 5.79e+07 | 0 / 2 / 0 / 0 |

### Wave 5 (OU-pin certificate recipe, seeds 2-3)

Common: c = ∞ every round, certificate λ = 1, OU pin, helper noising, 2k steps × 7 rounds unless flagged. Each `--gt` arm is scored against its own grid.

| arm | flags beyond the wave's common flags | seeds run | B fraction per seed (π(B) = 0.0852 unless noted) | KL to exact drift per seed (nats) | helper error per seed (nats) | training force calls | runs passing B / IS / SPR / KL |
|---|---|---|---|---|---|---|---|
| R2 | `(none)` | 2 of 2 | 0.0803 / 0.0806 | 0.004 / 0.008 | 0.011 / 0.020 | 5.79e+07 | 0 / 2 / 2 / 2 |
| R2_dt1e-3 | `--gt gt_adw_b5_T2_dt1e-3.npz` | 2 of 2 | 0.0956 / 0.0922 | 0.005 / 0.008 | 0.012 / 0.018 | 1.16e+08 | 0 / 2 / 2 / 2 |
| R2_T1 | `--gt gt_adw_b5_T1.npz` | 2 of 2 | 0.0791 / 0.0832 | 0.002 / 0.003 | 0.007 / 0.011 | 2.90e+07 | 1 / 2 / 2 / 2 |
| R2_T5 | `--gt gt_adw_b5_T5.npz` | 2 of 2 | 0.0797 / 0.0826 | 0.007 / 0.006 | 0.017 / 0.018 | 1.45e+08 | 1 / 2 / 2 / 2 |
| R2_half | `--n_fit 2048 --n_off 1024 --max_off 1024 --n_refresh 256` | 2 of 2 | 0.0818 / 0.0868 | 0.005 / 0.006 | 0.018 / 0.018 | 2.90e+07 | 2 / 2 / 2 / 2 |
| R2_quarter | `--n_fit 1024 --n_off 512 --max_off 512 --n_refresh 128` | 2 of 2 | 0.0796 / 0.0782 | 0.004 / 0.010 | 0.014 / 0.028 | 1.45e+07 | 0 / 2 / 2 / 2 |
| R2_eighth | `--n_fit 512 --n_off 256 --max_off 256 --n_refresh 64` | 2 of 2 | 0.0866 / 0.0853 | 0.012 / 0.009 | 0.047 / 0.022 | 7.24e+06 | 2 / 2 / 2 / 2 |
| R2_r4 | `--c_sched inf,inf,inf,inf` | 2 of 2 | 0.0815 / 0.0896 | 0.009 / 0.009 | 0.028 / 0.030 | 3.49e+07 | 1 / 2 / 2 / 2 |
| R2_1k | `--fwd_steps 1000 --refresh_every 250` | 2 of 2 | 0.0811 / 0.0881 | 0.007 / 0.007 | 0.016 / 0.010 | 5.79e+07 | 1 / 2 / 2 / 2 |
| R2_w32 | `--width 32` | 2 of 2 | 0.0814 / 0.0828 | 0.003 / 0.006 | 0.010 / 0.017 | 5.79e+07 | 2 / 2 / 2 / 2 |
| R2_lam3 | `--cert 3.0` | 2 of 2 | 0.0805 / 0.0803 | 0.002 / 0.004 | 0.012 / 0.020 | 5.79e+07 | 0 / 2 / 2 / 2 |

### Wave 6 (one knob each on the OU-pin certificate recipe, seeds 2-3; same-seed control: w5 `R2`)

Common: as wave 5. `R2_norefit` (`--helper_steps 0`) leaves the helper at its bare OU pin for all 7 rounds.

| arm | flags beyond the wave's common flags | seeds run | B fraction per seed (π(B) = 0.0852 unless noted) | KL to exact drift per seed (nats) | helper error per seed (nats) | training force calls | runs passing B / IS / SPR / KL |
|---|---|---|---|---|---|---|---|
| R2_lr3e-3 | `--lr 3e-3 --helper_lr 1e-3` | 2 of 2 | 0.0809 / 0.0771 | 0.004 / 0.007 | 0.013 / 0.021 | 5.79e+07 | 0 / 2 / 2 / 2 |
| R2_lr3e-4 | `--lr 3e-4 --helper_lr 1e-3` | 2 of 2 | 0.0819 / 0.0815 | 0.006 / 0.007 | 0.012 / 0.020 | 5.79e+07 | 2 / 2 / 2 / 2 |
| R2_w128 | `--width 128` | 2 of 2 | 0.0780 / 0.0810 | 0.005 / 0.009 | 0.015 / 0.023 | 5.79e+07 | 0 / 2 / 2 / 2 |
| R2_tf4 | `--tfeat 4` | 2 of 2 | 0.0840 / 0.0819 | 0.003 / 0.004 | 0.015 / 0.016 | 5.79e+07 | 2 / 2 / 2 / 2 |
| R2_4k | `--fwd_steps 4000 --refresh_every 1000` | 2 of 2 | 0.0794 / 0.0747 | 0.003 / 0.004 | 0.013 / 0.015 | 5.79e+07 | 0 / 2 / 2 / 2 |
| R2_mb256 | `--mb_on 128 --mb_off 128` | 2 of 2 | 0.0837 / 0.0859 | 0.003 / 0.007 | 0.010 / 0.019 | 5.79e+07 | 2 / 2 / 2 / 2 |
| R2_h500 | `--helper_steps 500` | 2 of 2 | 0.0835 / 0.0890 | 0.008 / 0.006 | 0.023 / 0.019 | 5.79e+07 | 2 / 2 / 2 / 2 |
| R2_h6k | `--helper_steps 6000` | 2 of 2 | 0.0822 / 0.0883 | 0.004 / 0.004 | 0.007 / 0.012 | 5.79e+07 | 2 / 2 / 2 / 2 |
| R2_hw32 | `--helper_width 32` | 2 of 2 | 0.0792 / 0.0791 | 0.004 / 0.005 | 0.013 / 0.017 | 5.79e+07 | 0 / 2 / 2 / 2 |
| R2_hw128 | `--helper_width 128` | 2 of 2 | 0.0809 / 0.0809 | 0.004 / 0.008 | 0.012 / 0.024 | 5.79e+07 | 0 / 2 / 2 / 2 |
| R2_norefit | `--helper_steps 0` | 2 of 2 | 0.3145 / 0.3059 | 0.252 / 0.240 | 1.397 / 1.260 | 5.79e+07 | 0 / 2 / 2 / 0 |

### Wave 7 (2D rotated well)

Common: OU pin, helper noising, 2k steps × 7 rounds unless flagged; `J2d_ou` uses the default c schedule. Seeds 0-1. The second table gives direction readouts of the final drift on the near-barrier points (|s − s_saddle| < 0.5) of its own 2e4 evaluation paths, one row per run: the |u|-weighted principal axis of the bias in the plane, and the share of Σ|u|² orthogonal to e; the exact u* on the same points gives the reference values in the header.

| arm | flags beyond the wave's common flags | seeds run | B fraction per seed (π(B) = 0.0852 unless noted) | KL to exact drift per seed (nats) | helper error per seed (nats) | training force calls | runs passing B / IS / SPR / KL |
|---|---|---|---|---|---|---|---|
| R2d | `--c_sched inf,inf,inf,inf,inf,inf,inf --cert 1.0` | 2 of 2 | 0.0900 / 0.0866 | 0.005 / 0.006 | 0.013 / 0.014 | 5.79e+07 | 1 / 2 / 2 / 2 |
| R2d_8k | `--c_sched inf,inf,inf,inf,inf,inf,inf --cert 1.0 --fwd_steps 8000 --refresh_every 2000` | 2 of 2 | 0.0830 / 0.0859 | 0.004 / 0.003 | 0.012 / 0.014 | 5.79e+07 | 2 / 2 / 2 / 2 |
| J2d_ou | `(none)` | 2 of 2 | 0.0805 / 0.0795 | 0.045 / 0.065 | 0.045 / 0.068 | 5.79e+07 | 0 / 2 / 2 / 1 |

| arm | seed | d | share of \|u\|² off e (exact u*: 0) | in-plane principal axis (deg; exact u*: 30) |
|---|---|---|---|---|
| R2d | 0 | 2 | 0.0007 | 31.63 |
| R2d | 1 | 2 | 0.0004 | 30.90 |
| R2d_8k | 0 | 2 | 0.0011 | 31.95 |
| R2d_8k | 1 | 2 | 0.0008 | 28.76 |
| J2d_ou | 0 | 2 | 0.0009 | 31.53 |
| J2d_ou | 1 | 2 | 0.0017 | 30.20 |

### Wave 8 (B-fraction undershoot of the OU-pin certificate recipe)

Common: as wave 5. Seeds 4-11.

| arm | flags beyond the wave's common flags | seeds run | B fraction per seed (π(B) = 0.0852 unless noted) | KL to exact drift per seed (nats) | helper error per seed (nats) | training force calls | runs passing B / IS / SPR / KL |
|---|---|---|---|---|---|---|---|
| R2 | `(none)` | 8 of 8 | 0.0738 / 0.0885 / 0.0844 / 0.0843 / 0.0857 / 0.0815 / 0.0818 / 0.0759 | 0.011 / 0.006 / 0.005 / 0.003 / 0.007 / 0.003 / 0.005 / 0.005 | 0.015 / 0.023 / 0.017 / 0.007 / 0.024 / 0.010 / 0.020 / 0.015 | 5.79e+07 | 6 / 7 / 8 / 8 |
| R2_exact | `--helper_exact 1` | 8 of 8 | 0.0839 / 0.0863 / 0.0876 / 0.0796 / 0.0840 / 0.0835 / 0.0870 / 0.0866 | 0.001 / 0.000 / 0.000 / 0.000 / 0.000 / 0.000 / 0.000 / 0.001 | 0.000 / 0.000 / 0.000 / 0.000 / 0.000 / 0.000 / 0.000 / 0.000 | 5.79e+07 | 7 / 8 / 8 / 8 |
| R2_fit4x | `--n_fit 16384` | 8 of 8 | 0.0772 / 0.0837 / 0.0791 / 0.0869 / 0.0834 / 0.0823 / 0.0864 / 0.0822 | 0.004 / 0.004 / 0.004 / 0.006 / 0.004 / 0.007 / 0.007 / 0.005 | 0.007 / 0.009 / 0.011 / 0.018 / 0.009 / 0.018 / 0.013 / 0.013 | 1.56e+08 | 6 / 7 / 8 / 8 |

Pooled over every run of the unmodified OU-pin certificate recipe (identical args apart from seed: w3 `cert_ou` seeds 0-1, w5 `R2` seeds 2-3, w8 `R2` seeds 4-11), the exact-helper runs (w3 `cert_exact` seeds 0-1, Brownian pin; w8 `R2_exact` seeds 4-11, OU pin; the pin enters only where the grid reversal is undefined), and w8 `R2_fit4x` seeds 4-11 (`--n_fit 16384`, which sets both the helper's fit paths and the forward's on-policy pool; 2.7× the base force calls). Each run's log(B fraction/π(B)) carries an evaluation SE of 0.023 by itself. Learned minus exact: -0.034 ± 0.018 in log (-1.9 SE).

| helper (OU-pin certificate recipe, base grid) | runs | training force calls per run | mean log(B fraction / π(B)) ± SE over runs | SD of log(B fraction / π(B)) over runs | mean KL to exact drift (nats) | runs passing IS |
|---|---|---|---|---|---|---|
| learned (w3 `cert_ou`, w5 `R2`, w8 `R2`) | 12 | 5.79e+07 | -0.038 ± 0.015 | 0.052 | 0.0054 | 11 of 12 |
| exact physical reversal (w3 `cert_exact`, w8 `R2_exact`) | 10 | 5.79e+07 | -0.003 ± 0.009 | 0.029 | 0.0004 | 10 of 10 |
| learned, `--n_fit 16384`: 4x helper fit paths and 4x on-policy pool (w8 `R2_fit4x`) | 8 | 1.56e+08 | -0.031 ± 0.014 | 0.040 | 0.0050 | 7 of 8 |

### Wave 9 (d dimensions)

Common: c = ∞ every round, certificate λ = 1, helper noising, 2k steps × 7 rounds; pin and d as flagged. Seeds 0-1. The second table is as in wave 7, plus the |cos| between the d-dim principal axis and e, the RMS of u over the extra components x3..xd, and the final helper's error split along e and across the complement.

| arm | flags beyond the wave's common flags | seeds run | B fraction per seed (π(B) = 0.0852 unless noted) | KL to exact drift per seed (nats) | helper error per seed (nats) | training force calls | runs passing B / IS / SPR / KL |
|---|---|---|---|---|---|---|---|
| d2_ou | `--dim 2 --pin ou` | 2 of 2 | 0.0900 / 0.0866 | 0.005 / 0.006 | 0.013 / 0.014 | 5.79e+07 | 1 / 2 / 2 / 2 |
| d8_ou | `--dim 8 --pin ou` | 2 of 2 | 0.0899 / 0.0798 | 0.012 / 0.012 | 0.039 / 0.040 | 5.79e+07 | 0 / 2 / 2 / 2 |
| d32_ou | `--dim 32 --pin ou` | 2 of 2 | 0.0818 / 0.0977 | 0.042 / 0.056 | 0.157 / 0.190 | 5.79e+07 | 1 / 2 / 2 / 1 |
| d2_bb | `--dim 2 --pin bb` | 2 of 2 | 0.1004 / 0.0941 | 0.029 / 0.076 | 0.073 / 0.141 | 5.79e+07 | 0 / 2 / 2 / 1 |
| d8_bb | `--dim 8 --pin bb` | 1 of 2 (seed 0: no final json) | 0.0622 | 3.450 | 9.793 | 5.79e+07 | 0 / 0 / 0 / 0 |
| d32_bb | `--dim 32 --pin bb` | 0 of 2 (no final json) | – | – | – | – | – |
| d8_exact | `--dim 8 --helper_exact 1` | 2 of 2 | 0.0837 / 0.0867 | 0.002 / 0.002 | 0.000 / 0.000 | 5.79e+07 | 2 / 1 / 2 / 2 |
| d32_exact | `--dim 32 --helper_exact 1` | 2 of 2 | 0.0796 / 0.0851 | 0.021 / 0.019 | 0.000 / 0.000 | 5.79e+07 | 1 / 2 / 2 / 2 |

| arm | seed | d | share of \|u\|² off e (exact u*: 0) | in-plane principal axis (deg; exact u*: 30) | \|cos\| of the d-dim principal axis with e (exact u*: 1) | RMS of u per extra component x3..xd (x per unit time; exact u*: ~3e-8) | helper error along e (nats) | helper error on the d − 1 complement directions (nats) |
|---|---|---|---|---|---|---|---|---|
| d2_ou | 0 | 2 | 0.0007 | 31.63 | 0.9996 | n/a | 0.010 | 0.003 |
| d2_ou | 1 | 2 | 0.0004 | 30.90 | 0.9999 | n/a | 0.013 | 0.001 |
| d8_ou | 0 | 8 | 0.0046 | 29.23 | 0.9988 | 0.044 | 0.028 | 0.011 |
| d8_ou | 1 | 8 | 0.0037 | 29.62 | 0.9986 | 0.039 | 0.017 | 0.023 |
| d32_ou | 0 | 32 | 0.0192 | 27.72 | 0.9958 | 0.039 | 0.049 | 0.108 |
| d32_ou | 1 | 32 | 0.0309 | 30.83 | 0.9908 | 0.054 | 0.043 | 0.148 |
| d2_bb | 0 | 2 | 0.0006 | 28.68 | 0.9997 | n/a | 0.054 | 0.019 |
| d2_bb | 1 | 2 | 0.0022 | 31.11 | 0.9998 | n/a | 0.116 | 0.025 |
| d8_bb | 1 | 8 | 0.4812 | 5.17 | 0.7925 | 0.325 | 0.531 | 9.262 |
| d8_exact | 0 | 8 | 0.0008 | 29.53 | 0.9998 | 0.017 | 0.000 | 0.000 |
| d8_exact | 1 | 8 | 0.0013 | 30.10 | 0.9996 | 0.023 | 0.000 | 0.000 |
| d32_exact | 0 | 32 | 0.0134 | 30.12 | 0.9982 | 0.034 | 0.000 | 0.000 |
| d32_exact | 1 | 32 | 0.0118 | 28.69 | 0.9984 | 0.032 | 0.000 | 0.000 |

### Certificate endpoint function as a readout of p_T(·|A)

`g_readout.py`: q_g(x) = π(x) e^g(x), normalised on the grid, against the grid's p_T(x|A), for the final g of: the 12 pooled learned-helper runs of the OU-pin certificate recipe, all 10 exact-helper runs, the two w3 `cert_bb_ref` runs, the two w4 `Rstar` runs, and three single w5 runs (T = 1, T = 5, 1/8 budget). One row per run. KL(q_g‖p_T) weights B by its p_T mass (0.24% at T = 2); the ratio column reads the B side directly.

| run | P(X_T ∈ B \| A) from g | grid p_T(B\|A) | P(B\|A) from g / grid p_T(B\|A) | KL(q_g ‖ grid p_T) (nats) |
|---|---|---|---|---|
| w3_dec02/cert_ou_s0 | 0.00209 | 0.00242 | 0.861 | 0.00021 |
| w3_dec02/cert_ou_s1 | 0.00209 | 0.00242 | 0.862 | 0.00010 |
| w5_dec02/R2_s2 | 0.00221 | 0.00242 | 0.913 | 0.00013 |
| w5_dec02/R2_s3 | 0.00233 | 0.00242 | 0.963 | 0.00009 |
| w8_dec03/R2_s4 | 0.00225 | 0.00242 | 0.929 | 0.00017 |
| w8_dec03/R2_s5 | 0.00162 | 0.00242 | 0.667 | 0.00027 |
| w8_dec03/R2_s6 | 0.00196 | 0.00242 | 0.809 | 0.00011 |
| w8_dec03/R2_s7 | 0.00218 | 0.00242 | 0.899 | 0.00016 |
| w8_dec03/R2_s8 | 0.00198 | 0.00242 | 0.819 | 0.00018 |
| w8_dec03/R2_s9 | 0.00229 | 0.00242 | 0.945 | 0.00026 |
| w8_dec03/R2_s10 | 0.00221 | 0.00242 | 0.910 | 0.00008 |
| w8_dec03/R2_s11 | 0.00220 | 0.00242 | 0.907 | 0.00014 |
| w3_dec02/cert_exact_s0 | 0.00234 | 0.00242 | 0.967 | 0.00004 |
| w3_dec02/cert_exact_s1 | 0.00235 | 0.00242 | 0.970 | 0.00003 |
| w8_dec03/R2_exact_s4 | 0.00250 | 0.00242 | 1.032 | 0.00007 |
| w8_dec03/R2_exact_s5 | 0.00229 | 0.00242 | 0.947 | 0.00003 |
| w8_dec03/R2_exact_s6 | 0.00239 | 0.00242 | 0.985 | 0.00002 |
| w8_dec03/R2_exact_s7 | 0.00237 | 0.00242 | 0.979 | 0.00004 |
| w8_dec03/R2_exact_s8 | 0.00238 | 0.00242 | 0.983 | 0.00002 |
| w8_dec03/R2_exact_s9 | 0.00245 | 0.00242 | 1.011 | 0.00006 |
| w8_dec03/R2_exact_s10 | 0.00235 | 0.00242 | 0.970 | 0.00004 |
| w8_dec03/R2_exact_s11 | 0.00235 | 0.00242 | 0.971 | 0.00003 |
| w3_dec02/cert_bb_ref_s0 | 0.00174 | 0.00242 | 0.717 | 0.00300 |
| w3_dec02/cert_bb_ref_s1 | 0.00078 | 0.00242 | 0.322 | 0.00610 |
| w4_dec02/Rstar_s2 | 0.00244 | 0.00242 | 1.005 | 0.00015 |
| w4_dec02/Rstar_s3 | 0.00160 | 0.00242 | 0.659 | 0.00059 |
| w5_dec02/R2_T1_s2 | 0.00078 | 0.00087 | 0.889 | 0.00006 |
| w5_dec02/R2_T5_s2 | 0.00745 | 0.00691 | 1.077 | 0.00021 |
| w5_dec02/R2_eighth_s2 | 0.00205 | 0.00242 | 0.844 | 0.00042 |

### Accuracy against training cost (`frontier.png`)

`frontier.png` plots the 1D runs on the base grid (T = 2, dt = 2e-3) with helper noising and helper refits on, one point per run at its training force calls, grouped by recipe. The table below summarises all finished 1D runs of waves 1-6 and 8 on every grid, budget and knob, by recipe family (the 2k-step Brownian-pin certificate reference appears three times, in w1, w2 and w3).

| recipe family (1D; waves 1-6 and 8; all grids, budgets and knobs) | runs with a final json | KL to exact drift, min / median / max (nats) | runs above 0.05 nats |
|---|---|---|---|
| exact helper (either loss) | 12 | 0.0003 / 0.0003 / 0.0012 | 0 |
| certificate, c = ∞ every round, OU pin | 62 | 0.0017 / 0.0049 / 0.0118 | 0 |
| certificate, c = ∞ every round, Brownian pin | 32 | 0.0025 / 0.0219 / 0.1418 | 6 |
| finite c rounds 1 to R-1 then c = ∞ (default c = 1; c = 3 in w1 `steps2k_c3`), no certificate, OU pin | 4 | 0.0337 / 0.0414 / 0.0479 | 0 |
| certificate, c = ∞ every round, OU pin, no helper refits | 2 | 0.2400 / 0.2458 / 0.2517 | 2 |
| finite c rounds 1 to R-1 then c = ∞ (default c = 1; c = 3 in w1 `steps2k_c3`), no certificate, Brownian pin | 14 | 0.0808 / 0.3254 / 0.9362 | 14 |
| certificate, c = ∞ every round, Brownian pin, Brownian-bridge noising | 2 | 0.2871 / 0.3589 / 0.4308 | 2 |
| certificate, c = ∞ every round, Brownian pin, no helper refits | 2 | 0.5709 / 0.6357 / 0.7005 | 2 |

## Trends

- At a fixed 5.79e7 force calls in w1, with no other knob changed, final KL was 0.26-0.44 nats at 400 steps per round (`base400`), 0.47-0.94 at 2k (`steps2k`) and 0.08-0.15 at 8k (`steps8k`); the other 2k-step arms without the certificate ended at 0.09-0.54. No w1 run without the certificate (default c schedule, or c = 3 in rounds 1-6 for `steps2k_c3`) went below 0.05 (14 runs, min 0.081). The certificate arm at 2k steps ended at 0.028-0.037.
- With the exact helper, the default c schedule (`J_exact`, KL 0.0012 / 0.0010) and the certificate (`cert_exact`, `R2_exact`, 0.0003-0.0009, median 0.0003) ended within 0.0012 nats of the exact drift at the base budget (12 runs).
- Every 1D certificate run with the OU pin and helper refits on (62 runs over waves 3, 5, 6, 8: base grid, T = 1, T = 5, dt = 1e-3; budgets 1/8 to 2.7× base; 4 rounds; 1k-4k steps; LR ×0.3-×3; widths 32-128; time features; batch 256; helper steps 500-6k and widths 32-128; λ = 1 or 3; optimiser resets with LR warmup and a helper prefit (`cert_fix3`)) ended at KL 0.0017-0.0118 nats. The Brownian-pin certificate runs with helper refits and helper noising (28 distinct, 32 counting the repeated 2k reference) ended at 0.0025-0.142, 6 above 0.05, 4 of those at settings not run with the OU pin (λ = 0.3; width 128 + time features). Matched in w3, the OU pin gave 0.0040 / 0.0046 against 0.0278 / 0.0370.
- Of the 28 distinct Brownian-pin certificate runs with helper refits and helper noising, 11 put B above π(B) by more than 2 SE and 8 below; of the 62 OU-pin certificate runs, 3 above and 23 below.
- 2 of 16 w4 runs ended in a traceback. `Rstar_dt1e-3` seed 2 had B 0.866 in round 2, then 0.000 and 1.000 with KL 1,469 and 15,753 nats, and stopped in round 5; `Rstar_T5` seed 3 had B 0.80 in round 4, recovered in round 5 (B 0.079, KL 0.049) and stopped in round 6. No learned-helper OU-pin run at d ≤ 2 ended in a traceback (76 launched, 76 with a final json, 0 with a traceback); counting the exact-helper runs and d = 8, 32, all 88 `--pin ou` runs ended with a final json. The stopped Brownian-pin settings ran 8k steps per round and their OU-pin counterparts in w5 ran 2k, so pin and steps are not separated there.
- With the helper never fit (left at its bare pin, `--helper_steps 0`), B ended at ≤ 0.0023 (w2 `cert2k_norefit`, Brownian pin) and 0.31 (w6 `R2_norefit`, OU pin; KL 0.24-0.25). With Brownian-bridge noising (and the data pool cap raised to 8,192), B ended at ≤ 0.0014 (w2 `cert2k_bbnoise`).
- Pooled, the learned-helper OU-pin certificate runs sat at log(B/π) = −0.038 ± 0.015 (12 runs) and the exact-helper runs at −0.003 ± 0.009 (10 runs); `--n_fit 16384` gave −0.031 ± 0.014 (8 runs). In w6 (`R2_norefit` aside, +1.29), arm means of log(B/π) ran from −0.102 (`R2_4k`) through −0.076 (`R2_lr3e-3`), −0.073 (`R2_hw32`) and −0.070 (`R2_w128`) to −0.000 (`R2_h6k`) and +0.012 (`R2_h500`), against −0.058 for the same-seed control `R2`. Every difference from the control is within the ~±0.10 two-arm resolution; `R2_4k`, `R2_lr3e-3` and `R2_hw32` lie beyond the ~±0.07 resolution from π(B).
- The OU-pin certificate recipe at dt = 1e-3 put 0.0956 / 0.0922 in B (+12%, +8%); the one Brownian-pin 8k run at dt = 1e-3 that finished put 0.0864.
- At 1/8 of the base force calls (7.24e6), the OU-pin certificate recipe ended at KL 0.009-0.012 with B 0.0866 / 0.0853 (2 runs); at 1/4 (1.45e7), KL 0.004-0.010 with B 0.0796 / 0.0782.
- In 2D, on the near-barrier points, the |u|-weighted principal axis of the learned bias lay at 28.8-32.0° (exact u* on the same points: 30.0°) with 0.04-0.17% of |u|² off e (exact ~0), for both the certificate and the default-schedule arms; KL 0.003-0.006 (certificate, 4 runs) and 0.045-0.065 (default schedule, 2 runs).
- In d dimensions with the OU pin, final KL was 0.005-0.006 nats at d = 2, 0.012 at d = 8 and 0.042-0.056 at d = 32 (2 runs each); with the exact helper, 0.002 at d = 8 and 0.019-0.021 at d = 32. On the near-barrier points the share of |u|² off e was 0.04-0.07% (d = 2), 0.4-0.5% (d = 8) and 1.9-3.1% (d = 32) with the learned helper, against 0.08-0.13% (d = 8) and 1.2-1.3% (d = 32) with the exact helper; the RMS of u per extra component was 0.039-0.054 (learned) and 0.017-0.034 (exact). The learned helper's error on the complement directions was 0.001-0.003, 0.011-0.023 and 0.108-0.148 nats at d = 2, 8 and 32. With the Brownian pin, 3 of the 4 runs at d = 8 and 32 ended in a traceback and the fourth (d = 8, seed 1) ended at KL 3.45 nats with 9.3 nats of helper error on the complement; at d = 2 the Brownian pin ended at KL 0.029 / 0.076.
- The certificate's g put P(X_T ∈ B | A) at 0.67-0.96 of the grid value over the 12 pooled learned-helper runs (all below 1) and at 0.95-1.03 (mean 0.98) over the 10 exact-helper runs. The IS estimate passed its 2-SE criterion in 11 of the 12 learned-helper runs and 10 of 10 exact-helper runs.

## Not covered

- One potential family: a single barrier, separable in 2D/d-dim, OU (harmonic) non-reactive directions only; no anharmonic or coupled nuisance directions, no curved reaction path, no multiple barriers, no entropic barrier.
- One start A, one β, one B definition; O2's start-as-input and O3's anneal were not run.
- Most arms have 2 seeds; only w8 has 8. The B criterion at 2e4 paths is tighter than the learned-helper run-to-run scatter, so single-arm pass counts on B move with the seed.
- IS and SPR are met by plain physics (u = 0), so passing them does not separate a trained forward from no training; failing them does (SPR failed in 22 of 149 finished runs, every w1 arm without the certificate among them; IS in 6). The SPR floor itself varies from run to run, also at a fixed seed (exact-control spread 0.165-0.253 nats over the 1D base-grid runs, 0.200-0.237 over the 10 runs at d = 2); the 2× test was not recalibrated.
- O1's force-call cap (5e7 at dt = 2e-3) was not a scored criterion; the base budget (5.79e7) exceeds it, the 1/2 to 1/8 budget arms are under it.
- KL to the exact drift is the reverse KL on the forward's own paths; the forward KL on exact-control paths (`final.KL_fwd`) was logged from wave 3 on and is not tabulated here.
- Wall time and network evaluations are not on the cost axis; force calls count path simulation only. No MLIP or crystal energy was used.
- The B-undershoot source was probed with one control (exact helper) and one dose (`--n_fit 16384`), and that dose also quadruples the forward's on-policy pool, so it is not a helper-only dose; the budget arms shrink both together too. No arm varied certificate weight, helper capacity on B routes or forward optimisation at 8 seeds.
- The pin and the forward steps per round are confounded between the Brownian-pin 8k and the OU-pin 2k recipes outside w3's matched pair.

## Addendum, 2026-12-03 (afternoon): B fraction re-drawn with 10× the paths

The B fractions in Measurements and Trends are the trainer's final evaluation, 2e4 paths per run. `analysis/nsde_toys/doc_figures.py --only redraw` re-drew the B fraction from each pooled run's saved final forward. It used 10 × 2e4 paths per run with distinct seeds per run, writing `SCRATCH/nsde_toys/out/figs_doc/redraw_B_indep.json`, `redraw_B_dt.json` and `redraw_exact.json`. Nothing above is changed. The trend line that pools the trainer's evaluations (learned −0.038 ± 0.015, exact −0.003 ± 0.009) rests on those 2e4-path evaluations.

| helper (OU-pin certificate recipe, base grid) | runs | trainer's evaluation, mean log(B fraction / π(B)) ± SE | redraw (2e5 paths per run), mean log(B fraction / π(B)) ± SE | redraw, SD of log(B fraction / π(B)) over runs |
|---|---|---|---|---|
| learned (w3 `cert_ou`, w5 `R2`, w8 `R2`) | 12 | -0.038 ± 0.015 | -0.019 ± 0.014 | 0.047 |
| exact physical reversal (w3 `cert_exact`, w8 `R2_exact`) | 10 | -0.003 ± 0.009 | -0.005 ± 0.006 | 0.018 |
| learned, `--n_fit 16384` (w8 `R2_fit4x`) | 8 | -0.031 ± 0.014 | -0.030 ± 0.008 | 0.023 |

Read the redraw column against the exact-helper row:
- On the redraw, learned − exact is −0.015 ± 0.015 and `--n_fit 16384` − exact is −0.026 ± 0.010.
- Mean of (trainer's evaluation − redraw) in B fraction: learned −0.0015 (SE 0.0004 across runs), exact +0.0001, `--n_fit 16384` −0.0000.
- Each redraw has an evaluation SE of about 0.007 in log per run.

The exact control:
- Trainer floors repeat across arms that share a seed and RNG history: 56 of the 120 base-grid floors are distinct. Their mean B fraction is 0.08518 ± 0.00024 against π(B) = 0.08519.
- A 20 × 2e4 redraw through the same code gives log(B/π) = −0.002 ± 0.005.

At Δt = 1e-3 (10 × 2e4 paths each, own grid), the B fraction was:

| run at Δt = 1e-3 | redraw B fraction ± SE |
|---|---|
| w5 `R2_dt1e-3` seed 2 | 0.0942 ± 0.0007 |
| w5 `R2_dt1e-3` seed 3 | 0.0901 ± 0.0006 |
| w4 `Rstar_dt1e-3` seed 3 | 0.0865 ± 0.0006 |
| exact control | 0.0853 ± 0.0007 |

## Addendum, 2026-12-03 (evening): all four O1 criteria, and endpoint reweighting by the loss residual

**All four O1 criteria on the trainer's evaluation.** Scored with the criteria of `analysis/nsde_toys/scorecard.py` (`judge`). Nothing above is changed.

| recipe family (1D, waves 1–6 and 8) | runs | 1. B fraction within 2 SE | 2. IS within 2 SE | 3. log-w spread ≤ 2× floor | 4. KL ≤ 0.05 nats | all four |
|---|---|---|---|---|---|---|
| default c schedule, Brownian pin (incl. one c = 3 arm) | 14 | 3 | 14 | 0 | 0 | 0 |
| default c schedule, OU pin | 4 | 2 | 4 | 4 | 4 | 2 |
| certificate, Brownian pin | 32 | 9 | 32 | 28 | 26 | 9 |
| certificate, OU pin | 62 | 36 | 60 | 62 | 62 | 35 |
| exact helper (either loss) | 12 | 10 | 12 | 12 | 12 | 10 |
| certificate, no helper refits | 4 | 0 | 3 | 2 | 0 | 0 |
| certificate, Brownian-bridge noising | 2 | 0 | 1 | 1 | 0 | 0 |

Runs passing each criterion, from each run's `final` and `floor_a1` (2e4 paths). The certificate, Brownian pin family counts one 2-seed arm three times (waves 1–3). In the certificate, OU pin family, 23 of the 26 criterion-1 failures are low; the 3 high ones are both `R2_dt1e-3` runs and `R2_r4_s3`. Of the 10 certificate, OU pin runs with training force calls under O1's cap (w5 `R2_half`, `R2_quarter`, `R2_eighth`, `R2_r4`, `R2_T1`), 6 pass all four. In wave 9, OU-pin learned-helper runs pass all four in 0 of 2 at d = 8 and 1 of 2 at d = 32. The 2D runs of wave 7 pass in 3 of 4 (both `R2d_8k`, `R2d_s1`).

**Endpoint reweighting.** `analysis/nsde_toys/reweight_endpoints.py` loads each run's saved final forward and helper. It draws 2e4 fresh forward paths per run with distinct seeds, and weights each path by w ∝ exp(−δ). Here δ = log P_F − log π̃(x_N) − log P_B(τ | x_N) is the a = 1 residual of the loss with the run's final helper. The script reports the plain and the self-normalised weighted B fraction, the weighted SE (delta method), the effective sample size as a fraction of n, and Var δ. Outputs are in `SCRATCH/nsde_toys/out/reweight/` (one json per wave). All 130 1D runs and 13 wave-9 runs gave finite δ.

| recipe family (1D, waves 1–6 and 8) | runs | criterion 1 passes, plain | criterion 1 passes, reweighted | mean log(B/π), plain | mean log(B/π), reweighted | SD of log(B/π) over runs, plain | SD, reweighted | ESS fraction, median (min) |
|---|---|---|---|---|---|---|---|---|
| certificate, OU pin | 62 | 35 | 59 | −0.025 | −0.000 | 0.048 | 0.022 | 0.975 (0.942) |
| exact helper (either loss) | 12 | 7 | 10 | +0.008 | +0.007 | 0.043 | 0.032 | 0.986 (0.985) |
| default c schedule, OU pin | 4 | 4 | 4 | −0.016 | −0.014 | 0.029 | 0.016 | 0.979 (0.970) |
| certificate, Brownian pin | 32 | 11 | 26 | +0.061 | −0.013 | 0.249 | 0.059 | 0.895 (0.303) |
| default c schedule, Brownian pin (incl. one c = 3 arm) | 14 | 2 | 14 | −0.389 | +0.022 | 0.629 | 0.041 | 0.866 (0.098) |
| certificate, no helper refits | 4 | 0 | 1 | −1.729 | −1.732 | 3.642 | 1.627 | 0.026 (0.002) |
| certificate, Brownian-bridge noising | 2 | 0 | 2 | −4.916 | −0.292 | 1.610 | 0.488 | 0.056 (0.039) |

Criterion 1 here is judged on the fresh 2e4-path draw, against each estimate's own SE. The plain columns are that same draw unweighted, so they differ from the trainer's evaluation above. In the certificate, OU pin family, the reweighted z = (B − π(B))/SE has mean −0.00 and SD 0.90 over the 62 runs. The 3 reweighted failures are w3 `cert_ou_s1`, w5 `R2_eighth_s3` and w5 `R2_s2` (z −2.22, −2.38, −2.07). The median weighted SE is 2.5% of B, and Var δ is 0.017–0.051 nats² (median 0.027).

| run (wave 9) | d | helper | B fraction, plain ± SE | B fraction, reweighted ± SE | ESS fraction | Var δ (nats²) |
|---|---|---|---|---|---|---|
| `d2_bb_s0` | 2 | learned, Brownian pin | 0.0994 ± 0.0021 | 0.0809 ± 0.0022 | 0.902 | 0.130 |
| `d2_bb_s1` | 2 | learned, Brownian pin | 0.0945 ± 0.0021 | 0.0852 ± 0.0028 | 0.827 | 0.221 |
| `d2_ou_s0` | 2 | learned, OU pin | 0.0891 ± 0.0020 | 0.0850 ± 0.0020 | 0.971 | 0.032 |
| `d2_ou_s1` | 2 | learned, OU pin | 0.0825 ± 0.0019 | 0.0820 ± 0.0020 | 0.968 | 0.036 |
| `d8_exact_s0` | 8 | exact | 0.0828 ± 0.0019 | 0.0856 ± 0.0021 | 0.945 | 0.057 |
| `d8_exact_s1` | 8 | exact | 0.0838 ± 0.0020 | 0.0858 ± 0.0021 | 0.945 | 0.057 |
| `d8_bb_s1` | 8 | learned, Brownian pin | 0.0619 ± 0.0017 | 0.0239 ± 0.0169 | 0.000 | 17.248 |
| `d8_ou_s0` | 8 | learned, OU pin | 0.0919 ± 0.0020 | 0.0869 ± 0.0022 | 0.924 | 0.092 |
| `d8_ou_s1` | 8 | learned, OU pin | 0.0844 ± 0.0020 | 0.0847 ± 0.0022 | 0.913 | 0.093 |
| `d32_exact_s0` | 32 | exact | 0.0796 ± 0.0019 | 0.0874 ± 0.0027 | 0.781 | 0.234 |
| `d32_exact_s1` | 32 | exact | 0.0867 ± 0.0020 | 0.0879 ± 0.0025 | 0.796 | 0.226 |
| `d32_ou_s0` | 32 | learned, OU pin | 0.0819 ± 0.0019 | 0.0893 ± 0.0031 | 0.680 | 0.372 |
| `d32_ou_s1` | 32 | learned, OU pin | 0.0967 ± 0.0021 | 0.0852 ± 0.0030 | 0.649 | 0.436 |

Wave-9 runs, one fresh 2e4-path draw each, against π(B) = 0.0852 (B is s > 0.0627 along e). Compare Var δ and the ESS fraction down each helper column as d grows. Var δ rises by about 0.012 nats² per added dimension with the learned OU-pin helper, and by about 0.006 with the exact helper.

## Addendum, 2026-12-03 (night): wave 10, start in the shallow well, no route penalty, misweighted data endpoints

**Setup.** Batteries `analysis/nsde_toys/batteries/w10_dec03.json` and `w10b_dec03.json`, run on CPU (3 threads per run) by a copy of `half_bridge_1d.py` at a6d34ffc (`SCRATCH/nsde_toys/frozen/half_bridge_1d_a6d34ffc.py`). Every arm uses the OU-pin certificate recipe (c = ∞ in all 7 rounds, certificate weight 1, helper noising, `--max_off 2048`, 2000 forward steps per round, refresh every 500) and changes one thing:
- `shallow_ou` and `shallow_bb`: start A in the shallower well, with the OU pin or the Brownian pin.
- `nopen_ou`: certificate weight 0.
- `dataB_under` and `dataB_over`: data endpoints drawn with basin B's share set to 0.02 or 0.5, where π gives 0.0852.

`analysis/nsde_toys/w10_readout.py` draws 2e4 fresh forward paths per run with distinct seeds. It reweights them as in the evening addendum, and writes `SCRATCH/nsde_toys/out/reweight/w10_readout.json`. KL and log-w spread are the trainer's final evaluation (2e4 paths). The shallow-well grid comes from `ground_truth.py --start shallow` (6989fc06) and has:
- A = +0.9671;
- exact bias cost KL(π ‖ p_T(·|A)) = 3.332 nats;
- p_T(B|A) = 0.973;
- π(B) = 0.0852 (B is still x > 0.0627, which is now the start's own basin).

| run (shallow-well start) | pin | KL to exact drift, reverse / forward (nats) | bias cost (nats) | B fraction, plain ± SE | B fraction, reweighted ± SE | z, reweighted | ESS fraction | Var δ (nats²) |
|---|---|---|---|---|---|---|---|---|
| `shallow_ou_s0` | OU | 0.013 / 0.012 | 3.251 | 0.0952 ± 0.0021 | 0.0858 ± 0.0019 | +0.31 | 0.950 | 0.061 |
| `shallow_ou_s1` | OU | 0.013 / 0.013 | 3.344 | 0.0869 ± 0.0020 | 0.0860 ± 0.0020 | +0.41 | 0.942 | 0.061 |
| `shallow_bb_s0` | Brownian | 0.059 / 0.047 | 3.140 | 0.1141 ± 0.0022 | 0.0852 ± 0.0019 | −0.01 | 0.794 | 0.190 |
| `shallow_bb_s1` | Brownian | 0.050 / 0.044 | 3.229 | 0.1061 ± 0.0022 | 0.0869 ± 0.0020 | +0.85 | 0.902 | 0.139 |

Shallow-well start, seeds 0 and 1, against π(B) = 0.0852 and an exact bias cost of 3.332 nats. The exact control's bias cost through the same evaluator was 3.340 and 3.371 nats. Compare the KL column with 5% and 2% of the exact cost (0.167 and 0.067 nats). Compare the plain B fraction with π(B): B is the start basin here, so a high plain fraction means too many paths stay. At the base start, the OU-pin recipe's KL is 0.004–0.005 nats against an exact cost of 0.246 nats, which is 1.8% of the cost. At the shallow start it is 0.4%.

| run (base start) | certificate weight | KL to exact drift, reverse / forward (nats) | bias cost (nats) | log-w spread (exact-control floor) (nats) | B fraction, reweighted ± SE | ESS fraction | share of B-landing paths past the saddle at t = 0.5 ± SE (B-landing paths) | learned u at x = −0.25, t = 1 |
|---|---|---|---|---|---|---|---|---|
| `nopen_ou_s0` | 0 | 1.894 / 0.890 | 2.194 | 2.868 (0.232) | 0.0879 ± 0.0020 | 0.939 | 0.739 ± 0.010 (2047) | 0.20 |
| `nopen_ou_s1` | 0 | 2.738 / 1.177 | 2.944 | 3.518 (0.252) | 0.0882 ± 0.0022 | 0.947 | 0.906 ± 0.007 (1633) | 0.05 |
| w3 `cert_ou_s0` | 1 | 0.004 / 0.004 | 0.253 | 0.228 (0.235) | 0.0868 ± 0.0020 | 0.975 | 0.073 ± 0.006 (1799) | 2.47 |
| w3 `cert_ou_s1` | 1 | 0.005 / 0.004 | 0.249 | 0.226 (0.233) | 0.0862 ± 0.0021 | 0.975 | 0.074 ± 0.006 (1754) | 2.46 |
| exact control | — | 0 | 0.246 | — | — | — | 0.069 ± 0.003 (8494 of 1e5 paths) | 2.45 |

Base start, c = ∞ in all 7 rounds, with and without the certificate; w3 `cert_ou` is the same recipe at the same seeds. Compare the ESS and reweighted-B columns, which are nearly the same across certificate weights, with the KL, spread and crossing columns, which differ by one to two orders of magnitude. The crossing share is the fraction of B-landing paths that are already at x > x_saddle at step 250 of 1000. Its exact value was measured on 1e5 paths under the grid drift u*. The learned u at (x = −0.25, t = 1) is read at the barrier's left flank, where the exact drift pushes over the barrier.

| run (base start) | data B share | KL to exact drift (nats) | log-w spread (nats) | B fraction, reweighted ± SE | z, reweighted | ESS fraction | Var δ (nats²) | crossing share at t = 0.5 ± SE |
|---|---|---|---|---|---|---|---|---|
| `dataB_under_s2` | 0.02 | 0.003 | 0.130 | 0.0834 ± 0.0021 | −0.84 | 0.979 | 0.022 | 0.055 ± 0.006 |
| `dataB_under_s3` | 0.02 | 0.004 | 0.194 | 0.0857 ± 0.0021 | +0.26 | 0.971 | 0.029 | 0.063 ± 0.006 |
| `dataB_over_s2` | 0.5 | 0.003 | 0.221 | 0.0840 ± 0.0020 | −0.57 | 0.973 | 0.029 | 0.057 ± 0.006 |
| `dataB_over_s3` | 0.5 | 0.006 | 0.192 | 0.0836 ± 0.0021 | −0.76 | 0.975 | 0.026 | 0.065 ± 0.006 |
| w5 `R2_s2` | π (0.0852) | 0.004 | 0.180 | 0.0852 ± 0.0021 | −0.02 | 0.978 | 0.024 | 0.038 ± 0.005 |
| w5 `R2_s3` | π (0.0852) | 0.008 | 0.204 | 0.0846 ± 0.0021 | −0.30 | 0.977 | 0.024 | 0.069 ± 0.006 |

Misweighted data endpoints, seeds 2 and 3, against the same recipe with π-weighted data endpoints (w5 `R2`, same seeds). The data share of B is 4.3× under and 5.9× over π(B). Compare each row with the control at the same seed. The exact crossing share is 0.069 ± 0.003. Across the eight certificate runs at the base start in this addendum, the crossing share ranges from 0.038 to 0.074. w5 `R2_s2` is 5.7 combined SE below the exact value, with a KL of 0.004 nats.

## Addendum, 2026-12-04 (early morning): the helper's step width at d dimensions (check and wave 11), and one start-conditioned run on both minima (wave 12)

**The helper's step width, no training.** The helper's backward step had the Brownian-bridge variance k/(k+1) σ²Δt. `half_bridge_nd.py --helper_var ou` (64bd517f) uses instead the exact backward variance of the harmonic Euler–Maruyama chain started at the pin, σ²Δt v_k/v_{k+1}. The curvature is U1''(s_A) along e and κ across.

`analysis/nsde_toys/var_floor_check.py` scores both widths on the same 2e4 paths per d, with the forward drift set to the grid's exact drift and the helper set to the exact physical reversal. Its output is `SCRATCH/nsde_toys/out/var_floor/var_floor.json`.

| d | Var δ, Brownian-bridge width ± SE (nats²) | Var δ, exact chain width ± SE (nats²) | ESS fraction, Brownian-bridge width | ESS fraction, exact chain width |
|---|---|---|---|---|
| 2 | 0.0197 ± 0.0002 | 0.0053 ± 0.0001 | 0.981 | 0.995 |
| 8 | 0.0536 ± 0.0005 | 0.0052 ± 0.0001 | 0.948 | 0.995 |
| 32 | 0.1905 ± 0.0019 | 0.0054 ± 0.0001 | 0.826 | 0.995 |
| 128 | 0.7287 ± 0.0073 | 0.0065 ± 0.0001 | 0.490 | 0.993 |

Exact drift, exact helper mean, 2e4 paths per d (β 5, T 2, Δt 2e-3, κ 4). The table compares the two step widths. Least-squares slope of Var δ in d:
- Brownian-bridge width: 0.00562 nats² per direction. The closed form (1/2) Σ_k (w_k/w'_k − 1)² gives 0.00561 = 0.70 κΔt.
- Exact width: 0.00001 per direction.

Adding the discrete chain's mean to the exact width changes Var δ by at most 0.0003.

**Wave 11 (d = 32, trained).** Battery `analysis/nsde_toys/batteries/w11_dec04.json`. It reruns wave 9's d = 32 arms with `--helper_var ou` and is otherwise identical: OU-pin certificate recipe, seeds 0–1. It ran on GPU, one process at a time, with `--vram_frac 0.35`, using `half_bridge_nd.py` as at 5104e10a (frozen copy `SCRATCH/nsde_toys/frozen/half_bridge_nd_hv_dec04.py`). Endpoint reweighting is `reweight_endpoints.py --nd --nd_wave w11_dec04`: 2e4 fresh paths per run, on CPU, in `SCRATCH/nsde_toys/out/reweight/w11_dec04.json`. The wave-9 rows are the evening addendum's draws.

| run (d = 32) | helper | step width | KL to exact drift, reverse / forward (nats) | log-w spread (nats) | B fraction, plain ± SE | B fraction, reweighted ± SE | z, reweighted | ESS fraction | Var δ (nats²) |
|---|---|---|---|---|---|---|---|---|---|
| w11 `d32_exact_hvou_s0` | exact | exact chain | 0.006 / 0.007 | 0.149 | 0.0736 ± 0.0018 | 0.0842 ± 0.0022 | −0.44 | 0.981 | 0.015 |
| w11 `d32_exact_hvou_s1` | exact | exact chain | 0.005 / 0.005 | 0.204 | 0.0827 ± 0.0019 | 0.0864 ± 0.0021 | +0.56 | 0.985 | 0.015 |
| w9 `d32_exact_s0` | exact | Brownian bridge | 0.021 / 0.021 | 0.243 | 0.0796 ± 0.0019 | 0.0874 ± 0.0027 | +0.80 | 0.781 | 0.234 |
| w9 `d32_exact_s1` | exact | Brownian bridge | 0.019 / 0.019 | 0.284 | 0.0867 ± 0.0020 | 0.0879 ± 0.0025 | +1.10 | 0.796 | 0.226 |
| w11 `d32_ou_hvou_s0` | learned, OU pin | exact chain | 0.039 / 0.040 | 0.365 | 0.0822 ± 0.0019 | 0.0829 ± 0.0027 | −0.88 | 0.837 | 0.169 |
| w11 `d32_ou_hvou_s1` | learned, OU pin | exact chain | 0.045 / 0.042 | 0.339 | 0.0916 ± 0.0020 | 0.0827 ± 0.0027 | −0.92 | 0.775 | 0.236 |
| w9 `d32_ou_s0` | learned, OU pin | Brownian bridge | 0.042 / 0.044 | 0.351 | 0.0819 ± 0.0019 | 0.0893 ± 0.0031 | +1.33 | 0.680 | 0.372 |
| w9 `d32_ou_s1` | learned, OU pin | Brownian bridge | 0.056 / 0.052 | 0.369 | 0.0967 ± 0.0021 | 0.0852 ± 0.0030 | −0.01 | 0.649 | 0.436 |

d = 32, seeds 0 and 1. Each w11 row matches the w9 row of the same helper and seed except for the step width. The reference is π(B) = 0.0852. In 1D, the same recipe at full budget (w3 `cert_ou`, w5 `R2`) has KL 0.004–0.008 nats; the 62 OU-pin certificate runs have Var δ 0.017–0.051 nats². Compare within each helper:
- Exact helper: Var δ falls by 0.21–0.22 with the exact width.
- Learned helper: Var δ falls by 0.20; KL changes by 0.003–0.011.

The learned helper's error on the forward's paths (`final.helper_err`) is 0.16–0.20 nats in both waves.

**Wave 12 (rung O2, arm a).** Battery `analysis/nsde_toys/batteries/w12_o2a_dec04.json`, run on CPU (3 threads per run) by `half_bridge_1d.py` as at 906c59c3 (frozen copy `SCRATCH/nsde_toys/frozen/half_bridge_1d_o2_906c59c3.py`). The setup:
- One start-conditioned run is trained on a list law of the two minima, A ∈ {−1.0299, +0.9671}, with A as an input to the forward, helper and endpoint networks.
- It uses the OU pin with |U″(A)| and pooled centring, and otherwise the OU-pin certificate recipe.
- Groups are 64 paths per start, with 8 groups per pool per step.
- Training cost was 5.79e7 force calls, the same as one single-start run.

Each start is scored at the end with 2e4 paths, the network's A fixed to it, against its own grid. This includes reweighting by exp(−δ) at a = 1, as in the evening addendum (`final_per_start` in each run's json).

| start A | in training | run | KL to exact drift, reverse (nats) | B fraction, reweighted ± SE | z, reweighted | ESS fraction | Var δ (nats²) | helper error (nats) | exact bias cost (nats) |
|---|---|---|---|---|---|---|---|---|---|
| −1.0299 (deep minimum) | yes | w12 `o2a_minima_s0` | 0.011 | 0.0853 ± 0.0021 | +0.05 | 0.962 | 0.041 | 0.030 | 0.246 |
| −1.0299 | yes | w12 `o2a_minima_s1` | 0.015 | 0.0871 ± 0.0032 | +0.59 | 0.851 | 0.054 | 0.039 | 0.246 |
| +0.9671 (shallow minimum) | yes | w12 `o2a_minima_s0` | 0.030 | 0.0857 ± 0.0020 | +0.25 | 0.937 | 0.083 | 0.041 | 3.332 |
| +0.9671 | yes | w12 `o2a_minima_s1` | 0.029 | 0.0844 ± 0.0019 | −0.42 | 0.926 | 0.091 | 0.037 | 3.332 |
| +0.3 | no | w12 `o2a_minima_s0` | 0.816 | 0.0941 ± 0.0138 | +0.64 | 0.005 | 5.78 | 2.15 | 1.252 |
| +0.3 | no | w12 `o2a_minima_s1` | 0.882 | 0.0901 ± 0.0102 | +0.48 | 0.018 | 6.00 | 2.08 | 1.252 |
| −0.6 | no | w12 `o2a_minima_s0` | 1.103 | 0.0824 ± 0.0141 | −0.20 | 0.111 | 16.0 | 1.48 | 0.146 |
| −0.6 | no | w12 `o2a_minima_s1` | 2.024 | 0.1265 ± 0.0605 | +0.68 | 0.008 | 32.6 | 1.85 | 0.146 |

One start-conditioned run per seed, scored at four starts, against π(B) = 0.0852. Compare the rows at the minima with single-start runs of the same recipe at that start:
- At −1.0299: w3 `cert_ou` (5.79e7 calls) KL 0.004 and 0.005; w5 `R2_half` (2.9e7 calls, the conditional run's calls per start) KL 0.005 and 0.006.
- At +0.9671: w10 `shallow_ou` (5.79e7 calls) KL 0.013 on both seeds.

The KL at +0.9671 was still falling in rounds 6–7 (0.059 → 0.029 and 0.062 → 0.028). At −1.0299 it moved 0.012 → 0.011 and 0.020 → 0.015. At +0.3 and −0.6, the exact-control floor (exact drift with the run's learned helper) has ESS 0.011–0.021 and 0.19–0.29. The +0.3 and −0.6 rows are outside the law's support and were never drawn in training.

## Addendum, 2026-12-04 (afternoon): wave 13, one start-conditioned run on a uniform start law with held-out windows (rung O2, arm b)

**Setup.** Battery `analysis/nsde_toys/batteries/w13_o2b_dec04.json` (ab3fb04b), run on CPU (3 threads per run) by the frozen trainer `SCRATCH/nsde_toys/frozen/half_bridge_1d_o2_906c59c3.py`, the same as wave 12's. It differs from wave 12 only in the start law:
- Starts are drawn uniformly on [−1.2, 1.2], minus windows of half-width 0.075 around −0.6, −0.3, 0, +0.3 and +0.6. Training never drew those five starts, and both minima stay in training.
- The total training budget is still 5.79e7 force calls, the same as one single-start run.

Each run was scored at the end at nine starts, with 2e4 paths per start, the network's A fixed to that start, and the start's own grid (grids in `SCRATCH/nsde_toys/out/o2_gt/`). The nine are the two minima, the five held-out starts, and two non-minimum starts it trained on, −0.8 and +0.8. Wall time was 2,780–2,805 s per run.

| start A | in training | exact cost (nats) | KL pass mark (nats) | KL to exact drift, w13 s0 / s1 (nats) | KL, w12 s0 / s1 (nats) | z of reweighted B, s0 / s1 | ESS fraction, s0 / s1 | helper error, s0 / s1 (nats) | floor ESS (exact drift + learned helper), s0 / s1 |
|---|---|---|---|---|---|---|---|---|---|
| −1.030 | yes | 0.246 | 0.050 | 0.029 / 0.032 | 0.011 / 0.015 | −2.11 / +1.41 | 0.92 / 0.95 | 0.047 / 0.056 | 0.82 / 0.87 |
| −0.800 | yes | 0.217 | 0.050 | 0.033 / 0.025 | – | −0.20 / −0.42 | 0.91 / 0.94 | 0.038 / 0.051 | 0.87 / 0.88 |
| −0.600 | no | 0.146 | 0.050 | 0.024 / 0.028 | 1.103 / 2.023 | −0.61 / −0.16 | 0.66 / 0.63 | 0.433 / 0.422 | 0.61 / 0.61 |
| −0.300 | no | 0.005 | 0.050 | 0.014 / 0.024 | – | +0.92 / +1.18 | 0.91 / 0.94 | 0.044 / 0.053 | 0.90 / 0.89 |
| 0.000 | no | 0.224 | 0.050 | 0.026 / 0.023 | – | −0.07 / +1.20 | 0.79 / 0.89 | 0.152 / 0.084 | 0.62 / 0.79 |
| +0.300 | no | 1.252 | 0.063 | 0.022 / 0.018 | 0.816 / 0.882 | +0.74 / +1.10 | 0.90 / 0.89 | 0.067 / 0.046 | 0.83 / 0.88 |
| +0.600 | no | 2.617 | 0.131 | 0.038 / 0.029 | – | +0.25 / +0.83 | 0.45 / 0.47 | 1.186 / 0.921 | 0.39 / 0.46 |
| +0.800 | yes | 3.138 | 0.157 | 0.054 / 0.043 | – | −0.52 / +0.85 | 0.89 / 0.88 | 0.094 / 0.088 | 0.82 / 0.81 |
| +0.967 | yes | 3.332 | 0.167 | 0.063 / 0.046 | 0.030 / 0.029 | −0.97 / −0.81 | 0.89 / 0.89 | 0.087 / 0.070 | 0.82 / 0.84 |

The table shows one start-conditioned run per seed, scored at nine starts. Reference values:
- π(B) = 0.0852 at every start.
- The pass mark is max(0.05 nats, 5% of the start's exact cost).
- The w12 columns are wave 12's run, trained on the two minima only, scored where it was scored.
- Single-start runs of the same recipe have KL 0.004–0.005 at −1.030 (w3 `cert_ou`) and 0.013 at +0.967 (w10 `shallow_ou`).
- "Floor ESS" is the ESS of the exp(−δ) reweighting with the grid's exact drift and the run's learned helper. A low value there is set by the helper, not the forward.
- z of reweighted B = (reweighted B − π(B)) / its SE.

KL at round ends 1–7 (s0; s1 is similar):
- The left-basin starts ended flat or slowly falling, e.g. −1.030: 0.059 → 0.045 → 0.037 → 0.028 over rounds 4–7.
- The right-basin starts were still falling at round 7: +0.600 0.062 → 0.041 → 0.037; +0.800 0.106 → 0.069 → 0.054; +0.967 0.144 → 0.077 → 0.065.

The helper error at the held-out starts −0.6 and +0.6 was 0.40–0.51 and 0.63–1.29 nats at every round end from round 2 on. It was 0.03–0.15 at the other starts in late rounds. The OU default's curvature |U''(A)| = |12A² − 4| is zero at A = ±0.577, inside the held-out windows around ±0.6, where |U''(±0.6)| = 0.32.

## Addendum, 2026-12-04 (evening): wave 14, barrier-height ladder (beta axis)

**Setup.** Battery `analysis/nsde_toys/batteries/w14_ladder_dec04.json` (code 90d3669f), run on CPU (3 threads per run, 3 runs at a time) by the frozen trainer `SCRATCH/nsde_toys/frozen/half_bridge_1d_ladder_54c92755.py`. At the default potential that trainer matches the earlier one bit for bit.
- Potential: U(x) = (x² − 1)² + εx at four values of β, with ε = 1.25/β so π(B) stays about 0.08. The barrier from the deep minimum is β ΔU = 6.31 (β 5, the base), 10, 15 and 20 kT (β 8.717, 13.73, 18.73).
- Each arm reads its potential from its own grid (`analysis/nsde_toys/barrier_ladder.py`, `SCRATCH/nsde_toys/out/ladder/`).
- Held fixed: the recipe (OU pin, certificate weight 1, helper noising, c = ∞ for 7 rounds × 2000 steps), T = 2, dt = 2e-3, and the budget (5.79e7 training force calls per run).
- T is 2.5 to 1.9 transition-path times at the four rungs.
- A "climb" axis (a higher barrier at fixed curvature, a = √h) is the same SDE under y = x/a and was not run.

**Training force calls to the first probe with KL ≤ 0.05 and ≤ 0.01 nats** (reverse KL to the rung's own exact drift, with the B fraction within 2 SE of π(B); `scorecard.py`):

| rung (β ΔU, kT) | seed | calls to KL ≤ 0.05 | calls to KL ≤ 0.01 | end KL (nats) | exact cost KL(π‖p_T) (nats) | end helper error (nats) |
|---|---|---|---|---|---|---|
| 6.31 | 0 | 2.20e7 | 2.97e7 | 0.0028 | 0.246 | 0.008 |
| 6.31 | 1 | 2.72e7 | 4.51e7 | 0.0068 | 0.246 | 0.021 |
| 10 | 0 | 2.97e7 | 5.38e7 | 0.0071 | 0.547 | 0.012 |
| 10 | 1 | 2.97e7 | not reached | 0.0233 | 0.547 | 0.044 |
| 15 | 0 | 4.56e7 | not reached | 0.0193 | 0.948 | 0.023 |
| 15 | 1 | 3.74e7 | not reached | 0.0209 | 0.948 | 0.050 |
| 20 | 0 | not reached | not reached | 0.0668 | 1.344 | 0.163 |
| 20 | 1 | 5.28e7 | not reached | 0.0459 | 1.344 | 0.103 |

One run per row, trained on 5.79e7 force calls. KL is probed every 500 steps on 512 refresh paths; the end values come from 2e4 final paths. Compare the calls-to-mark column down the rungs against the budget, 5.79e7.

KL at round ends 3–7:
- Base: 0.014 → 0.003 and 0.048 → 0.007.
- 20 kT: 2.99 → 1.09 → 0.43 → 0.22 → 0.067 and 0.90 → 0.33 → 0.12 → 0.069 → 0.046. Still falling steeply at round 7, so the end values at 20 kT are limited by budget.

**B fraction and endpoint reweighting** (`reweight_endpoints.py --waves w14_ladder_dec04 --device cpu`, 2e4 fresh paths per run, `SCRATCH/nsde_toys/out/reweight/w14_ladder_dec04.json`):
- The trainer's plain B fraction is off by −4.2 to −5.5 SE in every seed-0 run and +2.1 to +6.3 SE in every seed-1 run.
- After reweighting by exp(−δ), all 8 runs are within 2 SE of their π(B).
- ESS fraction is 0.973–0.975 at 6.31 kT, 0.92–0.97 at 10, 0.94–0.96 at 15 and 0.82–0.90 at 20 kT.
- Var δ is 0.024–0.029, 0.041–0.061, 0.071–0.102 and 0.094–0.163 nats² at the same four rungs.
