# Boltzmann neural sampler mastery: a map of the toy ladder's evidence

*Working map (proposal), 2026-12-01. Structure: the owner's mastery outline of 2026-12-01 (knobs, problem difficulty,
desiderata, data questions). Not policy. Evidence: battery record `docs/results/toy-ladder-tb-diagnosis-2026-12-01.md`
(dx1-dx9, "record" below) and push-2 block 1 (`docs/design/toy_ladder_push2.md` section 4; outputs
`D:/crystal_datasets/local_runs/toy_ladder/b1/`, paused at 121 of 282 runs: E1 complete, E4 25 of 58 runs, all on S_c, E2
not started). Block-1 values are means of the last 4 TB evals (end of the cosine decay) unless marked "hold" (evals at
the held TB LR, before the decay); 2 TB seeds per arm, one MLE start per start setting plus a second MLE seed for S_B
and S_c. No training runs until the owner allows them again.*

## 0. Where mastery stands

Only one rung of difficulty has been run: **R1** = state dimension N 4 (box and circle coordinates), M 4 isotropic
Gaussian modes of width sigma 0.02 per condition with equal weights (on the three weight-spread-2 dx starts, 11 of 256
training condition-modes hold 3.6-5% of p; none below that), condition dimension 1 with smooth conditioning, 64 training + 32 held-out conditions, 32 anchors
per condition. On R1, with a crystal-like MLE start (S_c: mode centres kicked to sub-thermal radii, q 0.70 of p's width):

| desideratum | best crystal-producible setting so far | crystal-like setting today |
|---|---|---|
| no missed basins | met (0 lost on 7 starts) | **fails**: centre `mean`, knee 40 loses modes on 6 of 7 starts |
| target T | met: q's within-mode width 0.99-1.02 of p's (effective T 0.99-1.04 x T) | **too cold**: crystal kick law 0.71-0.82 (0.51-0.67 x T) |
| converge to the oracle | met: gap <= 0 at the end on 7 of 7 starts; in the hold within +0.03 (S_k1) | +1.0 nat (end), +0.9 (hold) |
| converge fast | not measured against a budget | - |
| conditional (train = held-out) | held-out 0.03-0.13 nats above train | up to 1.04 above |

"Best crystal-producible" = each found mode centre with 32 Gaussian kicks of width sigma (thermal draws about the
minimum), the toy recipe's loss (centre `fwd_mean`, first-side knee 2). "Crystal-like today" = the crystal's child-kick
law (log-uniform radii 0.05-2.15 sigma) and, for mode loss, the crystal's batch shape with centre `mean`, knee 40.
Effective T uses T_q / T = (s / sigma)^2 for a Gaussian basin.

**Mastery is not yet claimed on R1**: small basins are touched only on 11 condition-modes at 3.6-5% of p (push-2
note section 1.1, weak) and p < 1% is untested; no call budget is set; the result rests on 4000-step runs in which the
LR decay still gains 0.2-0.4 nats on sigma-kicked rows; and no rung above R1 has run.

## 1. Desiderata: readout and status on R1

| desideratum (owner) | readout in the harness | status on R1 | evidence |
|---|---|---|---|
| train loss to its noise floor | **none usable yet**: the TB loss does not track KL (push-2 note M3: q's far-excess draws carry most of it) | open; readout to build | record trend 10: median TB loss 17-117 nats on default-flow sigma 0.02 arms (130-134 on S_B_crystal, 166-363 on S_B_vargrad, 0.5-4 with the tail drop), whether KL fell or rose |
| converge fast | calls (q's draws scored) to a KL bar that stays crossed; hold vs end | open | block 1: 1.02M calls (recipe shape) or 0.51M (crystal shape) per 4000 steps; the decay is worth 0.2-0.4 nats on sigma-kicked rows (0.06-0.92 across E1 `fwd_mean` arms); lower TB LR (1e-4, 4e-5) no better within 4000 steps |
| no missed basins | lost modes (mode with > 5% of p, q < 10% of it) | met with a first-side knee when every mode is anchored; exceptions: MLE's own rows from S_B_m1 (0.2 and 2.5 lost), and S_sub (2 of 4 modes anchored: 8 lost) | block 1 E1; record trends 1, 4-6, dx7 |
| target T, not too hot or cold | q's within-mode width over p's (regression of log q - log p on radius, exact draws) | met with sigma-kicked rows; too cold with the crystal kick law; too hot with MLE rows from a too-wide start (1.10-1.15) | block 1 E1 |
| no ultra-sharp islands | width ratio by radius bin near the anchors; stored-row core deficit (negative = over-dense core) | mild form present with the crystal kick law (q narrower than p everywhere, r^2 of the width fit 0.17-0.34) | block 1 E1 |
| no abandoned modes | lost modes over time; mode-mass deficit on the top and small modes | absent with a first-side knee except the cases in the row above; present with centre `mean` + knee 40 (up to 33 lost in one seed) | block 1 E1; record trends 1, 5 |
| no nonthermal basins | within-mode KL (KL minus the between-mode part); r^2 of the width fit (shape not captured by one width) | **within-mode error is most of the remaining KL**: within-mode KL is ~97% of the mean KL (0.23-0.63) on oracle and sigma-kicked arms; width right (r^2 <= 0.034), so the residual is shape, not temperature | block 1 E1 (summary `within_kl`, `width_r2`) |
| (added) no valley haze | share of q's draws with log q - log p > 20 nats ("ghosts") | present on every arm: 1.3-5.5% of q's draws on E1 `fwd_mean` arms at TB LR 3e-4 (up to 8% at lower LR and on E4 levels; 2.6-13% with centre `mean`); reverse KL 4.5-20 nats with them, 0.23-0.85 without them on oracle and sigma-kicked arms | block 1 E1; record trend 10 |
| conditional: train and held-out on the same basis | held-out KL and lost modes, same readouts | met at 64 conditions with smooth d_c 1 | block 1 E1 |

The valley haze is not in the owner's list. It is real mass of q, not float32 error: a float64 regeneration keeps every
such draw, and they sit 9-36 sigma from the nearest mode (10th-90th percentile;
`D:/crystal_datasets/local_runs/toy_ladder/workflow_diag/ghost_numerics/numerics_S1024.jsonl`).

## 2. Knobs

| knob (owner's outline) | toy default | tested | what the evidence says | open |
|---|---|---|---|---|
| **train phases** | MLE to a held-out NLL trigger, then TB (fresh Adam, 500-step ramp, hold, cosine to 0.1x over the last 1500 of 4000 steps) | MLE start width (E1, 7 starts); `mle_mix 0.05` in TB (dx) | MLE's kick sets TB's starting width, and exact-row KL falls as the start widens: narrow starts 0.44-0.57, the right-width S_k033 0.41, wide 0.22-0.34 (seed-matched S_c vs S_B cost 0.13-0.34) (E1). | run length; the decay's gain vs a longer hold; ramp length |
| **loss: family** | pooled VarGrad (q's draws + stored rows, condition-grouped level) | no stored rows (VarGrad alone), per-row TB with a learned head, tail drop (dx) | Stored rows are the restoring force (no rows: 174-188 lost). Per-row TB loses modes (4-18). | score matching and pathwise reverse KL: not run on the toy (crystal leads from nov19 said strong doses hurt; unverified here) |
| **loss: level** | `fwd_mean` (mean of the group's own draws, detached) | E4 on S_c so far: log Z + {0, -1, -5}, draw median, draw log-mean-exp, head on 2 draws, a "no lift" offset | With crystal-law rows the level is a large lever: near log Z (log Z, log Z - 1, draw median, head on 2 draws) gives KL 0.77-0.98 (log-mean-exp 0.92-0.99) and width 0.85-0.94 (log-mean-exp 0.90-0.92), against `fwd_mean` 1.43-1.58 (13-14 nats below log Z in the hold) and log Z - 5 2.04-2.05. With exact rows it barely matters (0.50-0.72). The "no lift" offset (log Z + stored-row mean of log p - log q) runs away (KL 7-12, width 3.0-6.8 at the end): its estimate feeds back on itself, so it does not test a lift-free level. | E4 on S_B (not run); the head on 2 draws is the crystal-feasible choice to test with sigma-kicked rows |
| **loss: Huber knees** | stored knee 10; first-side knee 2 on q's draws | first-side knee 1, 2, 5, none (dx); stored knee 40 (dx, crystal shape) | First-side knee 2 removes mode loss where every mode is anchored; 1 and 5 similar. | stored knee 10 vs 40 with each row type (E2) |
| **loss: fwd/bwd weights** | 16 draws + 4 stored rows per condition (stored share 0.2) | share 0.5 (dx nb16); 2 + 2 with 1 in 4 kept (crystal shape, block 1); 2 + 1 (dx g2) | Crystal shape with `fwd_mean` + first-side knee 2 matches the recipe shape at half the calls (-0.07 to +0.23 nats). | share x row type (E2) |
| **architecture: size, depth** | 2 spline blocks, MADE 64 x 2, context 32 | 4 blocks x 256 (dx S_big) | Capacity cuts reverse KL 4.1-10 to 0.5-0.9 and the oracle's KL to 0.07-0.08. The default flow's oracle reads 0.18-0.23 on S_B (record), 0.20-0.60 in block 1 E1, but 0.04-0.08 on the second target seed: the target moves the floor as much as capacity does. The remainder is within-mode shape (section 1). | width vs depth split; calls per unit KL (E8) |
| **architecture: spline construction** | 8 bins | none on the toy | - | bins, tails, knot derivatives on the within-mode shape error |
| **optimization** | Adam, TB LR 3e-4 (0.3x MLE LR), batch 16 conditions per step | TB LR 3e-5 - 1e-3 (dx); 1e-4, 4e-5 (block 1); Adam eps 1e-4 (dx); grad clip, EMA, more draws (CPU and GPU checks outside the battery) | Without the fixes, 3e-4 loses 23-30 modes on S_B (20-116 across the five sigma 0.02 starts); the fixes widen the tolerable LR. Lower LR gains with kicked rows in dx (first-side knee: 0.47-0.50 to 0.32-0.37 at 1e-4), not with exact rows + a bound (0.19-0.20 vs 0.18-0.21); in block 1 (1e-4, 4e-5) no gain within 4000 steps. Adam eps 1e-4: 60-74 lost. Clip, EMA, more draws: no change in mode loss (hand-over note of 2026-12-01, workflow checks; not in the record). | weight decay (untested); batch in conditions per step; LR at a longer budget |
| **dataset: anchors** | 32 exact draws per condition (dx); crystal-like: found-mode centres | exact draws, kicked draws, centres only, equal-per-mode, 2-of-4 modes (dx); E1 starts | Centres carry mass but not width; MLE on centres kicked sub-thermally gives a too-narrow start. | basins found per condition and number of conditions (E6); anchors per condition and per mode not yet planned |
| **dataset: children (noising)** | exact draws kicked by 2.5 sigma (dx); crystal law 0.05-2.15 sigma (block 1) | 0, 0.33, 1, 2.5 sigma; crystal law; centres + sigma kicks | The stored side pulls q towards the stored rows' own distribution with a weight set by the level's lift. Kicks at sigma about each centre reproduce p's basin; the crystal law's sub-thermal radii make q too cold. | kick width 0.5-1.5 sigma x knee x share (E2); anisotropic (Hessian-shaped) kicks (E5) |
| **dataset: dynamic noising of children** (live option) | none | none | A target follows from the above: kick each child so its energy rise averages (N/2) kT (thermal), or set the kick from q's current width at that basin. | build and test on R1, then R2 |
| active learning (dataset growth) | held for later | - | - | - |

## 3. Problem difficulty

| axis | R1 (run) | also touched | next rung | crystal-like (top rung, practical) |
|---|---|---|---|---|
| dimension N | 4 | - | 8, 12 (E8) | ~12 rigid-body + cell coordinates per molecule (step-A measure used 12-D) |
| anisotropy | none (isotropic) | - | stiff/soft ratio 10 (E5) | strongly anisotropic basins |
| mode count | 4 | - | 16 (E3) | many per condition |
| mode-to-mode diversity: weights | equal | weight spread 2 (dx S_w, S_eq, S_sub) | most basins under 1% (E3) | a few dominant, many small |
| mode-to-mode diversity: widths | equal | - | unequal widths (not planned) | unequal |
| sharpness | sigma 0.02 | sigma 0.05 (dx) | - | sharp |
| ruggedness (ripples within a basin) | none | - | ripples (loses exact log Z) | rugged |
| conditional: d_c | 1 | - | 4 (E6) | high (molecule x space group) |
| conditional: smoothness | smooth (1) | - | 3 (E6) | rough |
| conditional: conditions and minima | 64 conditions, 32 anchors each | 2 of 4 modes anchored (dx S_sub) | 16-256 conditions x 1-4 basins found per condition; unanchored conditions (E6, E7) | sparse: some conditions with few or no minima |

A practical definition of the crystal-like rung: N 12, anisotropy 10, M 16 with most basins under 1%, d_c 4 rough, a
share of conditions unanchored, and anchors that are minima with sub-thermal children. Proposal: each step up the table
moves one axis at a time (the ladder plan's own rule is one knob at a time within a rung).

## 4. Data questions

| question | evidence | open |
|---|---|---|
| prior size: conditions, anchors per condition | only 64 x 32 run. S_sub (2 of 4 modes anchored): MLE end 2 lost (train); after TB 3-8 lost on exact-row or bounded arms (68 on the reference); uncovered-mode mass error 0.164 to 0.043 (exact rows + tail drop) | conditions {16, 64, 256} x basins found per condition {1, 2, 4} at fixed TB visits (E6) |
| prior composition: exact vs minima vs noised | minima (centres) need thermal children; exact draws are the ceiling | per-basin mass weights on minima rows (E3) |
| noising law | crystal law too narrow; sigma kicks right on isotropic basins | dose-response (E2), Hessian shape (E5), dynamic noising (above) |
| extension to the conditioning space | at the MLE end the condition encoder placed 78% of uncovered-mode mass at d_c 1 (S_sub; push-2 note M10, a re-read lead) | unanchored-condition share 0 / 0.5 / 0.9 (E6); re-noised policy rows at matched calls (E7) |
| active learning | held | - |

## 5. Readouts to build before the next runs

1. A loss that can reach a floor: the pooled loss on exact draws of p only (zero at q = p), or the trimmed loss without
   q's far-excess draws; report it beside KL so "loss to floor" becomes checkable.
2. Calls to a KL bar that stays crossed through the hold (the harness records `first_below_kl_bar`; not yet tabulated).
3. Island and shape readouts per radius bin (`width_res_bins` exists; tabulate it) and the effective temperature
   T_q / T = (s / sigma)^2 per mode.
4. Small-basin allocation (exists: `small1_ratio`, `small5_ratio`; needs a target with small basins, E3).
