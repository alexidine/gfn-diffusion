# Toy convergence ladder: TB mode loss on sharp conditional targets (diagnosis battery dx1-dx9)

*Battery record. Closed 2026-12-01. Code at commit `4a3efc0c`. Not a finding.*

## Design

The question: on the toy ladder's sharp conditional target, which training factors move TB's forward KL, mode loss and
mode-mass error after an MLE start, and which settings let the TB learning rate rise. The plan is
`docs/design/toy_convergence_ladder.md`; the harness is `analysis/toy_ladder/` (`run.py` one arm, `target.py`, `ladder.py`
defines every arm below, `dx_table.py` prints these tables).

Common to every arm unless the arm says otherwise:
- Target (`target.py::MixtureTarget`): per-condition mixture of M = 4 Gaussians on [-1, 1]^N with state dimension N = 4, rows box, circle, box,
  circle (`kinds bcbc`), mode width sigma 0.02, condition c in R^1 (`d_c 1`, smoothness 1), equal mode weights
  (`weight_spread 0`), level amplitude 2 nats, `target_seed 0`. log Z(c), samples and mode masses are exact.
- Anchors: 64 training and 32 held-out conditions; 32 exact draws of p per condition (`anchor_mode p`), each kicked 4 times
  by N(0, 0.05^2), reflected on box rows and wrapped on circle rows. The kicked rows are MLE's rows and, by default, TB's
  stored rows.
- Flow: `models/spline_flow.py::ConditionalLatentFlow`, 2 autoregressive spline blocks, 8 bins, MADE conditioner
  64 x 2, context 32.
- MLE: Adam LR 1e-3 (geometric ramp from 1e-5 over 200 steps), batch 512, until held-out-condition NLL has not improved by
  1e-3 nats for 5 checks 100 steps apart. The MLE end is saved once per start (`save_mle`) and every TB arm loads it
  (`init_from`), so arms on one start share the identical MLE state.
- TB: 4000 steps, fresh Adam (eps 1e-8), LR ramping geometrically from 0.01 x to `tb_lr` 3e-4 over 500 steps, held, then
  cosine to 0.1 x over the last 1500 steps. Each step takes 16 training conditions x (16 draws of q + 4 stored rows).
  Loss: `gflownet_losses.py::pooled_condition_vargrad` (compiled from its source by `run.py`), centre `mean`, huber knee
  `beta` 10, log P_B 0, log P_F = log q, log R exact. The level head regresses on each condition's log-mean-exp of the
  draws' log R - log q.
- Seeds: `seed 0` for the start; `tb_seed` 0 and 1 (two TB-phase seeds) on the arms listed with two values, `tb_seed 0`
  alone otherwise. The TB seed reseeds the global RNG (q's draws) and the run's generator (condition and stored-row picks)
  at TB entry.
- Local GPU (16 GB card, shared with other work), 3 arms at a time, `mem_frac 0.06` each.

Saved starts (`D:/crystal_datasets/local_runs/toy_ladder/starts/<name>.pt`; start runs in `dx_starts/`, `dx6_starts/`):

| start | differs from the common settings |
|---|---|
| S_B | none |
| S_B_t1 | `target_seed 1` |
| S_s05 | sigma 0.05 |
| S_s05_n17 | sigma 0.05, anchor noise 0.0167 |
| S_big | flow `hidden 256`, `blocks 4` |
| S_w | `weight_spread 2` (unequal mode weights) |
| S_eq | `weight_spread 2`, `anchor_mode equal` (8 exact draws from each mode per condition) |
| S_sub | `weight_spread 2`, `anchor_mode subset`, `anchor_modes 2` (each condition's 32 draws come from 2 of its 4 modes) |

TB arm settings (arm name = start + suffix; `ladder.py` RUNGS dx1-dx9 hold the exact overrides):

| suffix | TB setting changed |
|---|---|
| ref | none |
| vargrad | `loss vargrad` (the condition-grouped VarGrad on q's draws alone, no stored rows) |
| exact | `tb_noise 0`: TB's stored rows are the 32 un-kicked anchors per condition (each repeated 4 times) |
| nb16 | `bwd_per_cond 16` (stored share 0.5) |
| tail20 | `tail_drop 20`: q's draws whose log R - log q is more than 20 nats below their condition's median over the step's draws leave the loss |
| tb | `loss tb` (per-row TB against the level head), `head_prefit 300` |
| nf64_nb16 | `fwd_per_cond 64`, `bwd_per_cond 16` |
| crystal | `beta 40`, `bwd_per_cond 16` (the knee and stored share of the crystal's pooled stage) |
| fwdknee2 / fwdknee1 / fwdknee5 | `center fwd_mean`, `beta_fwd` 2 / 1 / 5 (the pooled loss's detached first-side centre and first-side knee) |
| fwdmean | `center fwd_mean` alone (first-side knee = `beta` 10) |
| eps1e-4 | Adam `eps 1e-4` |
| mix05 | `mle_mix 0.05` (TB loss + 0.05 x NLL of 512 of TB's stored rows) |
| g2 | `fwd_per_cond 2`, `bwd_per_cond 1`, `conds_per_step 64` (two draws and one stored row per condition, every condition each step) |
| centres | `tb_rows centres`: TB's stored rows are the centres of the modes each condition's anchors drew from, one row per found mode |
| lr3e-5 / lr1e-4 / lr1e-3 | `tb_lr` |
| tbn05 / tbn017 | `tb_noise` 0.05 / 0.0167 (TB's stored rows re-kicked at that noise; MLE unchanged) |

"Policy-side bound" below means either the tail drop (`tail_drop 20`) or the first-side knee (`center fwd_mean`,
`beta_fwd` 2).

## Data

`D:/crystal_datasets/local_runs/toy_ladder/<battery>/<arm>/` (local machine): `metrics.jsonl` (every eval, 250 steps
apart), `trace.jsonl` (LR and training loss every 10 steps), `parity.jsonl` (8 training conditions: log q and log p of q's
draws and of the stored rows), `per_mode.jsonl` (per training condition: mode masses under q and p, anchor counts),
`config.json`, `summary.json`; `<arm>.log` beside each arm. Battery log `dx_chain.log`. Saved MLE starts in `starts/`.
No checkpoints after TB. CPU reconstructions and checks made while designing and verifying the battery are under
`workflow_diag/` (oracle scripts and logs; not part of the battery's arms). All listed files exist as of 2026-12-01.

## Measurements

Every TB value is the mean over the last 4 TB evals, per TB seed (shown a/b where two seeds ran): three evals on the
250-step grid, which counts from the start of MLE, plus the final eval at TB step 4000. The window starts at TB step
3250-3450, depending on the start's MLE length, and lies inside the cosine decay. Each start's MLE end (the row in
parentheses) is a single eval of the loaded start.

KL(p‖q) and KL(q‖p) are medians over the 64 training (or 32 held-out) conditions of a 1024-draw estimate per condition.
The draw-sampling standard error of the mean KL(p‖q) (`kl_mean_se`) is 0.001-0.03 nats where KL < 3, and up to 0.085
nats on the vargrad arms; none is computed for KL(q‖p). Lost modes: count of modes with more than 5% of p's mass under
which q holds less than 10% of it (256 training / 128 held-out such modes when weights are equal; fewer on the
`weight_spread 2` starts). Mode-mass error (training conditions): mean |q mass - p mass| over modes, split by whether the
condition's anchors drew from the mode (q's mass by p's responsibilities on 1024 draws of q). Core stored-row deficit
(training conditions): share of MLE's stored rows within 5 nats of their condition's highest stored log p where
log q - log p < -2.3.

Resolution. Single evals swing widely at TB LR 3e-4: S_B_t1_ref read 0 then 48 lost training modes at consecutive evals,
and S_B_ref seed 0 swung by up to 38. Between the two TB seeds of one arm, window means differed by up to 0 vs 10 lost
training modes (S_B_tail20) and 18 vs 4 (S_B_tb); training KL by up to 0.34 nats (S_B_exact) and held-out KL by up to
0.50 nats (S_B_ref), excluding S_B_vargrad (9.3 nats held-out). Differences between arms below this seed spread are
noise.


### dx1

S_B start, TB LR 3e-4, one TB setting changed per arm. Two TB seeds per arm (a/b). Compare each row with S_B_ref and the MLE-end row.

| arm | TB steps done (per TB seed) | KL(p‖q) train (nats) | KL(p‖q) held-out (nats) | KL(q‖p) train (nats) | lost modes, train (count) | lost modes, held-out (count) | mode-mass error, covered modes, train (probability, 0-1) | mode-mass error, uncovered modes, train (probability, 0-1) | core stored-row deficit, train (share of rows) |
|---|---|---|---|---|---|---|---|---|---|
| (S_B MLE end) | 0 | 2.54 | 2.52 | 20.2 | 0 | 0 | 0.029 | - | 0.20 |
| S_B_ref | 4000/4000 | 1.53/1.69 | 1.70/2.20 | 5.8/5.6 | 30/23 | 15/16 | 0.199/0.205 | -/- | 0.31/0.34 |
| S_B_vargrad | 4000/4000 | 22.32/24.18 | 34.46/25.19 | 152.4/11.8 | 174/188 | 84/94 | 0.349/0.366 | -/- | 0.99/0.81 |
| S_B_exact | 4000/4000 | 0.76/0.42 | 0.78/0.46 | 5.7/4.7 | 0/0 | 2/0 | 0.075/0.052 | -/- | 0.16/0.09 |
| S_B_nb16 | 4000/4000 | 0.97/1.02 | 1.12/1.27 | 6.5/7.3 | 0/1 | 1/2 | 0.145/0.133 | -/- | 0.16/0.17 |
| S_B_exact_nb16 | 4000/4000 | 0.59/0.37 | 0.63/0.47 | 6.9/4.7 | 0/0 | 0/0 | 0.074/0.031 | -/- | 0.18/0.06 |
| S_B_tail20 | 4000/4000 | 0.58/0.74 | 0.69/0.84 | 22.0/44.6 | 0/10 | 0/4 | 0.096/0.096 | -/- | 0.12/0.17 |
| S_B_tail20_exact | 4000/4000 | 0.19/0.20 | 0.29/0.26 | 7.2/7.6 | 0/0 | 0/0 | 0.023/0.024 | -/- | 0.05/0.05 |
| S_B_tb | 4000/4000 | 0.95/0.95 | 1.42/1.31 | 5.8/5.9 | 18/4 | 12/6 | 0.148/0.131 | -/- | 0.25/0.20 |
| S_B_nf64_nb16 | 4000/4000 | 1.00/1.20 | 1.33/1.61 | 5.9/6.5 | 9/16 | 6/11 | 0.155/0.158 | -/- | 0.23/0.26 |
| S_B_crystal | 4000/4000 | 1.61/1.71 | 1.63/1.89 | 7.2/7.7 | 14/10 | 6/2 | 0.200/0.178 | -/- | 0.27/0.29 |
| S_B_fwdknee2 | 4000/4000 | 0.47/0.50 | 0.55/0.59 | 6.9/7.0 | 0/0 | 0/0 | 0.064/0.072 | -/- | 0.05/0.05 |
| S_B_eps1e-4 | 4000/4000 | 2.12/2.24 | 2.28/2.75 | 6.2/5.9 | 74/60 | 37/30 | 0.216/0.223 | -/- | 0.43/0.37 |

### dx2

S_B start, TB LR 3e-5 and 1e-4, with kicked rows (ref), exact rows, exact rows with the tail drop, and exact rows with the MLE share. Two TB seeds per arm.

| arm | TB steps done (per TB seed) | KL(p‖q) train (nats) | KL(p‖q) held-out (nats) | KL(q‖p) train (nats) | lost modes, train (count) | lost modes, held-out (count) | mode-mass error, covered modes, train (probability, 0-1) | mode-mass error, uncovered modes, train (probability, 0-1) | core stored-row deficit, train (share of rows) |
|---|---|---|---|---|---|---|---|---|---|
| (S_B MLE end) | 0 | 2.54 | 2.52 | 20.2 | 0 | 0 | 0.029 | - | 0.20 |
| S_B_ref_lr3e-5 | 4000/4000 | 0.64/0.71 | 0.75/0.78 | 4.7/4.8 | 0/0 | 0/0 | 0.099/0.097 | -/- | 0.18/0.18 |
| S_B_exact_lr3e-5 | 4000/4000 | 0.42/0.48 | 0.46/0.49 | 4.8/5.3 | 0/0 | 0/0 | 0.054/0.057 | -/- | 0.06/0.06 |
| S_B_exact_tail20_lr3e-5 | 4000/4000 | 0.25/0.25 | 0.30/0.29 | 5.0/5.5 | 0/0 | 0/0 | 0.036/0.036 | -/- | 0.06/0.06 |
| S_B_exact_mix05_lr3e-5 | 4000/4000 | 0.39/0.44 | 0.47/0.47 | 4.7/4.9 | 0/0 | 0/0 | 0.051/0.055 | -/- | 0.06/0.05 |
| S_B_ref_lr1e-4 | 4000/4000 | 0.86/0.69 | 1.12/0.76 | 5.0/5.1 | 0/0 | 0/0 | 0.118/0.122 | -/- | 0.21/0.17 |
| S_B_exact_lr1e-4 | 4000/4000 | 0.48/0.44 | 0.63/0.46 | 4.6/4.5 | 0/0 | 0/0 | 0.055/0.060 | -/- | 0.09/0.07 |
| S_B_exact_tail20_lr1e-4 | 4000/4000 | 0.21/0.18 | 0.25/0.23 | 4.9/5.1 | 0/0 | 0/0 | 0.028/0.025 | -/- | 0.05/0.04 |
| S_B_exact_mix05_lr1e-4 | 4000/4000 | 0.46/0.45 | 0.53/0.52 | 4.4/4.3 | 0/0 | 0/0 | 0.054/0.054 | -/- | 0.08/0.07 |

### dx3

S_big start (flow 256 wide, 4 blocks), TB LR 3e-4 unless named. Two TB seeds on S_big_ref, one on the others. Compare with dx1 S_B_ref for the default flow.

| arm | TB steps done (per TB seed) | KL(p‖q) train (nats) | KL(p‖q) held-out (nats) | KL(q‖p) train (nats) | lost modes, train (count) | lost modes, held-out (count) | mode-mass error, covered modes, train (probability, 0-1) | mode-mass error, uncovered modes, train (probability, 0-1) | core stored-row deficit, train (share of rows) |
|---|---|---|---|---|---|---|---|---|---|
| (S_big MLE end) | 0 | 2.43 | 2.41 | 14.1 | 0 | 0 | 0.040 | - | 0.17 |
| S_big_ref | 4000/4000 | 0.26/0.42 | 0.42/0.48 | 0.8/0.8 | 3/2 | 2/1 | 0.078/0.055 | -/- | 0.13/0.09 |
| S_big_lr3e-5 | 4000 | 0.27 | 0.31 | 0.8 | 0 | 0 | 0.049 | - | 0.08 |
| S_big_exact | 4000 | 0.10 | 0.14 | 0.5 | 0 | 0 | 0.022 | - | 0.03 |

### dx4

sigma 0.05 starts: S_s05_n17 (anchor noise 0.0167) and S_s05 (anchor noise 0.05). Two TB seeds on S_s05_n17_ref, one on the others.

| arm | TB steps done (per TB seed) | KL(p‖q) train (nats) | KL(p‖q) held-out (nats) | KL(q‖p) train (nats) | lost modes, train (count) | lost modes, held-out (count) | mode-mass error, covered modes, train (probability, 0-1) | mode-mass error, uncovered modes, train (probability, 0-1) | core stored-row deficit, train (share of rows) |
|---|---|---|---|---|---|---|---|---|---|
| (S_s05_n17 MLE end) | 0 | 0.37 | 0.36 | 1.6 | 0 | 0 | 0.033 | - | 0.00 |
| S_s05_n17_ref | 4000/4000 | 0.49/0.43 | 0.52/0.48 | 1.3/1.4 | 0/0 | 0/0 | 0.053/0.047 | -/- | 0.04/0.03 |
| S_s05_n17_vargrad | 4000 | 15.88 | 17.05 | 2.6 | 111 | 68 | 0.302 | - | 0.65 |
| S_s05_n17_tbn05 | 4000 | 0.42 | 0.44 | 1.3 | 0 | 0 | 0.052 | - | 0.03 |
| S_s05_n17_lr3e-5 | 4000 | 0.32 | 0.33 | 1.2 | 0 | 0 | 0.032 | - | 0.00 |
| (S_s05 MLE end) | 0 | 0.60 | 0.60 | 2.1 | 0 | 0 | 0.028 | - | 0.00 |
| S_s05_ref | 4000 | 0.22 | 0.25 | 1.0 | 0 | 0 | 0.020 | - | 0.02 |
| S_s05_tbn017 | 4000 | 0.31 | 0.37 | 0.9 | 0 | 0 | 0.024 | - | 0.05 |

### dx5

S_B_t1 start (target_seed 1), TB LR 3e-4. One TB seed per arm. Compare with dx1 on target_seed 0.

| arm | TB steps done (per TB seed) | KL(p‖q) train (nats) | KL(p‖q) held-out (nats) | KL(q‖p) train (nats) | lost modes, train (count) | lost modes, held-out (count) | mode-mass error, covered modes, train (probability, 0-1) | mode-mass error, uncovered modes, train (probability, 0-1) | core stored-row deficit, train (share of rows) |
|---|---|---|---|---|---|---|---|---|---|
| (S_B_t1 MLE end) | 0 | 2.35 | 2.35 | 20.4 | 0 | 0 | 0.019 | - | 0.17 |
| S_B_t1_ref | 4000 | 0.94 | 0.92 | 5.5 | 20 | 8 | 0.122 | - | 0.22 |
| S_B_t1_exact | 4000 | 0.47 | 0.47 | 7.9 | 0 | 0 | 0.056 | - | 0.08 |
| S_B_t1_tail20 | 4000 | 0.28 | 0.28 | 60.6 | 0 | 0 | 0.032 | - | 0.04 |

### dx6

weight_spread 2 starts with three anchor policies (S_w drawn from p, S_eq equal counts per mode, S_sub 2 of 4 modes per condition). One TB seed per arm. The uncovered-mode column exists where some modes had no anchors.

| arm | TB steps done (per TB seed) | KL(p‖q) train (nats) | KL(p‖q) held-out (nats) | KL(q‖p) train (nats) | lost modes, train (count) | lost modes, held-out (count) | mode-mass error, covered modes, train (probability, 0-1) | mode-mass error, uncovered modes, train (probability, 0-1) | core stored-row deficit, train (share of rows) |
|---|---|---|---|---|---|---|---|---|---|
| (S_w MLE end) | 0 | 2.43 | 2.45 | 19.0 | 0 | 0 | 0.029 | 0.010 | 0.19 |
| S_w_ref | 4000 | 2.25 | 2.40 | 7.2 | 116 | 60 | 0.209 | 0.047 | 0.35 |
| S_w_exact | 4000 | 1.42 | 1.53 | 8.2 | 12 | 6 | 0.166 | 0.042 | 0.26 |
| (S_eq MLE end) | 0 | 2.69 | 2.71 | 18.1 | 0 | 0 | 0.144 | - | 0.19 |
| S_eq_ref | 4000 | 1.13 | 1.21 | 5.2 | 27 | 18 | 0.121 | - | 0.32 |
| S_eq_exact | 4000 | 0.66 | 0.73 | 4.6 | 0 | 0 | 0.070 | - | 0.18 |
| S_eq_exact_mix05 | 4000 | 0.33 | 0.36 | 4.1 | 0 | 0 | 0.035 | - | 0.08 |
| S_eq_exact_lr1e-4 | 4000 | 0.46 | 0.49 | 4.7 | 0 | 0 | 0.045 | - | 0.10 |
| (S_sub MLE end) | 0 | 2.94 | 3.07 | 20.9 | 2 | 1 | 0.187 | 0.164 | 0.19 |
| S_sub_ref | 4000 | 1.95 | 2.39 | 7.7 | 68 | 39 | 0.204 | 0.200 | 0.47 |
| S_sub_exact | 4000 | 0.57 | 0.67 | 5.9 | 7 | 7 | 0.067 | 0.068 | 0.12 |
| S_sub_exact_mix05 | 4000 | 0.92 | 0.96 | 6.1 | 8 | 7 | 0.115 | 0.114 | 0.16 |
| S_sub_exact_lr1e-4 | 4000 | 0.89 | 0.92 | 6.2 | 5 | 7 | 0.117 | 0.123 | 0.13 |

### dx7

Policy-side bounds with exact rows, TB LR up to 1e-3, the first-side knee on the crystal-like setting, knee values 1 and 5, and the bounds on S_eq and S_sub. Two TB seeds on the S_B rows shown a/b, one elsewhere.

| arm | TB steps done (per TB seed) | KL(p‖q) train (nats) | KL(p‖q) held-out (nats) | KL(q‖p) train (nats) | lost modes, train (count) | lost modes, held-out (count) | mode-mass error, covered modes, train (probability, 0-1) | mode-mass error, uncovered modes, train (probability, 0-1) | core stored-row deficit, train (share of rows) |
|---|---|---|---|---|---|---|---|---|---|
| (S_B MLE end) | 0 | 2.54 | 2.52 | 20.2 | 0 | 0 | 0.029 | - | 0.20 |
| S_B_fwdknee2_exact | 4000/4000 | 0.23/0.21 | 0.28/0.27 | 5.1/4.8 | 0/0 | 0/0 | 0.023/0.025 | -/- | 0.06/0.05 |
| S_B_fwdknee2_lr1e-4 | 4000/4000 | 0.32/0.37 | 0.35/0.40 | 6.0/6.2 | 0/0 | 0/0 | 0.052/0.056 | -/- | 0.03/0.04 |
| S_B_fwdknee2_exact_lr1e-4 | 4000/4000 | 0.20/0.21 | 0.25/0.25 | 4.5/4.5 | 0/0 | 0/0 | 0.024/0.024 | -/- | 0.05/0.05 |
| S_B_crystal_fwdknee2 | 4000/4000 | 0.94/0.94 | 0.97/1.03 | 8.8/9.0 | 0/0 | 0/0 | 0.032/0.032 | -/- | 0.02/0.02 |
| S_B_fwdknee2_lr1e-3 | 4000 | 0.90 | 0.98 | 8.3 | 0 | 0 | 0.106 | - | 0.11 |
| S_B_tail20_exact_lr1e-3 | 4000 | 0.20 | 0.27 | 25.9 | 0 | 0 | 0.023 | - | 0.04 |
| S_B_fwdknee1 | 4000 | 0.61 | 0.65 | 7.4 | 0 | 0 | 0.066 | - | 0.05 |
| S_B_fwdknee5 | 4000 | 0.60 | 0.65 | 6.9 | 0 | 0 | 0.085 | - | 0.09 |
| (S_eq MLE end) | 0 | 2.69 | 2.71 | 18.1 | 0 | 0 | 0.144 | - | 0.19 |
| S_eq_exact_tail20 | 4000 | 0.19 | 0.22 | 7.3 | 0 | 0 | 0.022 | - | 0.05 |
| S_eq_fwdknee2 | 4000 | 0.51 | 0.59 | 6.1 | 0 | 0 | 0.054 | - | 0.10 |
| (S_sub MLE end) | 0 | 2.94 | 3.07 | 20.9 | 2 | 1 | 0.187 | 0.164 | 0.19 |
| S_sub_exact_tail20 | 4000 | 0.20 | 0.27 | 17.5 | 3 | 4 | 0.037 | 0.043 | 0.05 |
| S_sub_fwdknee2 | 4000 | 0.75 | 0.84 | 8.2 | 8 | 7 | 0.085 | 0.108 | 0.07 |

### dx8

Exact rows with a policy-side bound on the other starts. One TB seed per arm. Compare with each start's reference arm in dx1-dx6.

| arm | TB steps done (per TB seed) | KL(p‖q) train (nats) | KL(p‖q) held-out (nats) | KL(q‖p) train (nats) | lost modes, train (count) | lost modes, held-out (count) | mode-mass error, covered modes, train (probability, 0-1) | mode-mass error, uncovered modes, train (probability, 0-1) | core stored-row deficit, train (share of rows) |
|---|---|---|---|---|---|---|---|---|---|
| (S_B_t1 MLE end) | 0 | 2.35 | 2.35 | 20.4 | 0 | 0 | 0.019 | - | 0.17 |
| S_B_t1_fwdknee2_exact | 4000 | 0.08 | 0.09 | 7.3 | 0 | 0 | 0.013 | - | 0.01 |
| S_B_t1_tail20_exact | 4000 | 0.04 | 0.04 | 8.0 | 0 | 0 | 0.011 | - | 0.00 |
| (S_big MLE end) | 0 | 2.43 | 2.41 | 14.1 | 0 | 0 | 0.040 | - | 0.17 |
| S_big_fwdknee2_exact | 4000 | 0.08 | 0.12 | 0.7 | 0 | 0 | 0.019 | - | 0.01 |
| S_big_tail20_exact | 4000 | 0.07 | 0.10 | 0.9 | 0 | 0 | 0.020 | - | 0.01 |
| (S_s05 MLE end) | 0 | 0.60 | 0.60 | 2.1 | 0 | 0 | 0.028 | - | 0.00 |
| S_s05_fwdknee2_exact | 4000 | 0.12 | 0.14 | 0.8 | 0 | 0 | 0.014 | - | 0.01 |
| (S_s05_n17 MLE end) | 0 | 0.37 | 0.36 | 1.6 | 0 | 0 | 0.033 | - | 0.00 |
| S_s05_n17_fwdknee2_exact | 4000 | 0.19 | 0.21 | 1.1 | 0 | 0 | 0.021 | - | 0.01 |
| (S_w MLE end) | 0 | 2.43 | 2.45 | 19.0 | 0 | 0 | 0.029 | 0.010 | 0.19 |
| S_w_fwdknee2_exact | 4000 | 0.33 | 0.38 | 5.7 | 0 | 0 | 0.035 | 0.025 | 0.04 |
| S_w_tail20_exact | 4000 | 0.22 | 0.32 | 10.0 | 0 | 0 | 0.033 | 0.066 | 0.03 |

### dx9

S_B: the fwd_mean centre with one knee for both sides (fwdmean); two draws and one stored row per condition (g2); stored rows at mode centres (centres), with and without the first-side knee; and centre rows on S_eq and S_w. Two TB seeds on the S_B rows shown a/b, one elsewhere.

| arm | TB steps done (per TB seed) | KL(p‖q) train (nats) | KL(p‖q) held-out (nats) | KL(q‖p) train (nats) | lost modes, train (count) | lost modes, held-out (count) | mode-mass error, covered modes, train (probability, 0-1) | mode-mass error, uncovered modes, train (probability, 0-1) | core stored-row deficit, train (share of rows) |
|---|---|---|---|---|---|---|---|---|---|
| (S_B MLE end) | 0 | 2.54 | 2.52 | 20.2 | 0 | 0 | 0.029 | - | 0.20 |
| S_B_fwdmean | 4000/4000 | 1.08/0.81 | 1.22/1.04 | 6.9/5.6 | 4/0 | 6/2 | 0.166/0.130 | -/- | 0.19/0.14 |
| S_B_fwdknee2_exact_g2 | 4000/4000 | 0.22/0.23 | 0.33/0.28 | 6.4/5.2 | 0/0 | 0/0 | 0.022/0.021 | -/- | 0.05/0.04 |
| S_B_centres | 4000/4000 | 1.04/0.94 | 1.17/1.15 | 5.0/5.1 | 0/0 | 0/0 | 0.070/0.070 | -/- | 0.34/0.30 |
| S_B_centres_fwdknee2 | 4000/4000 | 0.76/0.75 | 0.96/0.84 | 4.5/4.7 | 0/0 | 0/0 | 0.026/0.026 | -/- | 0.35/0.35 |
| S_B_ref_g2 | 4000 | 1.55 | 2.01 | 6.9 | 6 | 5 | 0.186 | - | 0.29 |
| (S_eq MLE end) | 0 | 2.69 | 2.71 | 18.1 | 0 | 0 | 0.144 | - | 0.19 |
| S_eq_centres | 4000 | 0.99 | 1.11 | 5.0 | 0 | 0 | 0.041 | - | 0.35 |
| S_eq_centres_fwdknee2 | 4000 | 0.71 | 0.75 | 4.6 | 0 | 0 | 0.028 | - | 0.33 |
| (S_w MLE end) | 0 | 2.43 | 2.45 | 19.0 | 0 | 0 | 0.029 | 0.010 | 0.19 |
| S_w_centres_fwdknee2 | 4000 | 1.51 | 1.55 | 5.9 | 0 | 0 | 0.029 | 0.011 | 0.52 |

## Trends

Observations across the arms above, with their ranges; no cause is asserted.

1. On S_B at TB LR 3e-4, lost training modes read 23-30 for the reference, 174-188 with no stored rows, 0-1 with 16 kicked
   stored rows, 0 with exact stored rows, and 0 with the first-side knee 2 on kicked rows. The same order held on S_B_t1
   (reference 20, exact 0) and S_eq (reference 27, exact 0).
2. On S_B, exact stored rows with a policy-side bound read training KL 0.18-0.23 with 0 lost and mode-mass error
   0.023-0.028 at TB LR 3e-4 and 1e-4 (four arms, two TB seeds each); 0.04-0.08 on S_B_t1; 0.07-0.08 on S_big; and
   0.22-0.23 with two draws and one stored row per condition (S_B_fwdknee2_exact_g2). The reference on S_B read
   1.53-1.69 and 0.199-0.205; the MLE start 2.54 and 0.029.
3. On S_B with kicked stored rows and neither policy-side bound, TB LR 1e-4 or 3e-5 read 0 lost modes with KL 0.64-0.86
   and mode-mass error 0.097-0.122.
4. On S_B at TB LR 3e-4 with kicked rows, the fwd_mean centre with one knee for both sides (`beta` 10) read 0-4 lost,
   KL 0.81-1.08, mass error 0.130-0.166; with the first-side knee 2, 0 lost, KL 0.47-0.50 and 0.064-0.072; first-side
   knees 1 and 5 (one seed each) read KL 0.60-0.61 and mass error 0.066-0.085.
5. The crystal-like setting (knee 40, 16 stored rows) read 10-14 lost and KL 1.61-1.71; with the first-side knee 2 added,
   0 lost, KL 0.94 and mass error 0.032. Adam eps 1e-4 read 60-74 lost.
6. Stored rows placed at mode centres (one per found mode) read 0 lost on S_B and S_eq, and with the first-side knee on
   S_w; with the first-side knee, mode-mass error 0.026-0.029 and KL 0.71-1.51, against KL 0.19-0.33 for exact draws
   with a policy-side bound on the same starts.
7. On sigma 0.02 targets the 4 x 256 flow's arms read reverse KL 0.5-0.9; the default flow's arms read 4.1-10, except
   with no stored rows (11.8-152) and with the tail drop (S_B_tail20 and S_B_t1_tail20, kicked rows: 22-61;
   S_sub_exact_tail20: 17.5; S_B_tail20_exact_lr1e-3: 26). These tail-drop arms also carry the largest share of q's
   draws far above log p (item 10).
8. On S_eq (8 anchors per mode whatever p's weights; MLE-end mode-mass error 0.144), exact rows with the tail drop, the
   MLE share or LR 1e-4, and centre rows with the first-side knee, read 0.022-0.045; the first-side knee with kicked rows
   0.054. On S_sub (MLE-end 0.187 / 0.164 covered / uncovered), exact rows with the tail drop read 0.037 / 0.043 with
   3 lost. On S_w the reference lost 116; every arm with exact or centre rows and a policy-side bound lost 0.
9. On S_s05_n17 (MLE-end KL 0.37) the reference ended 0.43-0.49, TB LR 3e-5 0.32, exact rows with the first-side knee
   0.19. On S_s05 (MLE-end 0.60) the reference ended 0.22, exact rows with the first-side knee 0.12.
10. The median TB training loss over TB steps 2000-4000 (trace.jsonl) was 40-117 nats on default-flow sigma 0.02 arms with
    neither policy-side bound (130-134 on S_B_crystal, 166-363 on S_B_vargrad), 17-35 nats with the first-side knee, and
    0.5-4 nats with the tail drop, whether KL fell or rose. In parity.jsonl (8 training conditions x 128 draws, last
    4 TB evals) the share of q's draws with log q - log p above 20 nats was 0.8-2.5% on most default-flow sigma 0.02
    arms, 3-11% on tail-drop arms, 4.8% on S_B_exact_nb16 seed 0 and 98% on S_B_vargrad seed 0, with a maximum near
    3000 nats; 0.2-0.4% on S_big arms and 0.4-1.4% on sigma 0.05 arms. A float64 recomputation of these draws is in
    `workflow_diag/ghost_numerics/`. Across the 24 dx1 arm-seeds the core stored-row deficit and lost training modes
    had Spearman correlation 0.94 (0.92 without the vargrad arms, n = 22). The deficit read 0.30-0.52 on every centre-row
    arm.

## Not covered

- One target family: M = 4 equal-width modes, state dimension N = 4, sigma 0.02 (0.05 on two starts), condition
  dimension 1 with smooth conditioning, 64 training conditions. No higher-dimensional state, higher condition dimension,
  rougher conditioning, or sparse conditions.
- Two target seeds (S_B, S_B_t1); one MLE start per start setting. Two TB seeds on the S_B arms of dx1, dx2 and the
  two-seed rows of dx7 and dx9, and on S_big_ref and S_s05_n17_ref; one elsewhere.
- Every reading sits inside the cosine decay; hold-phase values (TB steps 500-2500) are in metrics.jsonl but not tabulated.
  4000 TB steps only.
- The crystal's own loss route, its learned level and its group statistics were not run; the toy's "crystal" arm copies
  only the knee and the stored share. TB stored rows at mode centres model one search minimum per found basin only in
  the toy's geometry.
- The tween switch and the meta-model sweeps (`analysis/toy_ladder/meta/`, run separately from this battery) are outside
  this battery.
