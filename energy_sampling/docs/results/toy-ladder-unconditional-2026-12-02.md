# Toy convergence ladder: unconditional TB stages u1b-u11 (U-Base, U-Many, U-Str, U-Dim8, U-Sub)

*Battery record. Closed 2026-12-02. Code at commit `8d4380a2` (u1b-u9 tables printed at `d99b9998`, u10-u11 at `8d4380a2`; same table code). Not a finding.*

## Design

The question: with no condition variable (`d_c 0`), stored rows and an MLE start both built from basin minima, which TB level routes, stored-row laws, start heats,
LR schedules and draws per step bring KL(p‖q) to the fresh-draw MLE floor, on a base target and four harder variants. Harness `analysis/toy_ladder/` (`run.py` one
arm, `target.py`, `ladder.py` every arm, `u_table.py` the tables). Each rung's question is the comment above its `RUNGS[...]` entry in `ladder.py`; rungs were
committed one at a time:

| rung | commit | question (abridged from `ladder.py`) | arms |
|---|---|---|---|
| u1b_start, u1b | `0da01da7` | 8 level routes x 2 stored-row laws (cw, cf) from the hot start S_Uw, TB LR 3e-4, TB seed 0 | 16 |
| u1c (run as `u1bc`, written under `u1b/`) | `abbf0713`, `fa14071f` | mest, head2 on cf: TB seeds 1-2; LR 1e-3 (seeds 0-1); half length (seeds 0-1) | 12 |
| u2_prep | `f9c6d8fd`, `51ca2923` | minima-built hot starts for U-Many, U-Str, U-Dim8 (+ heat-matched S_U8wk); fresh-draw MLE floors | 4 starts, 3 floors |
| u2 (u2m, u2s, u2d) | `abbf0713` | mest, head2, exactz, livepool on U-Many (equal vs mass copies), U-Str (ch vs cf), U-Dim8 (hot vs heat-matched) | 22 |
| u3_start, u3 | `f1e3529f` | narrow start S_Uc (seeds 0-1); 64 + 16 draws per step from S_Uw (seeds 0-1) | 10 |
| u4 | `154bbced` | U-Many floor with the per-basin readout; U-Many seed 1 and LR 1e-4; U-Str ch seeds 1-2 | 11 |
| u5_start, u5 | `34c21a1c` | U-Sub: the search found 3 (or 2) of U-Base's 4 basins | 6 |
| u6 | `11cc8e8f` | exact log Z - 1.8; seed 0 and a second MLE start (S_Uw1) with the readout on; U-Many mass copies seed 1; U-Str cf seed 1; ch at 1.5x and 0.67x width | 9 |
| u7 | `18bfc304` | LR schedules: cosine over the whole post-ramp (dec4); held 1e-4 on U-Dim8 | 3 |
| u8 | `d629fd7d` | S_Uc with fresh knees 5, 10 and MAD; 32 + 8 and 16 + 4 per step on U-Base; 64 + 16 on U-Many, U-Dim8 | 9 |
| u9 | `f5d1d261` | stored-row reach on S_Uc (cfw, cw), exact log Z on S_Uc, S_Uc at 2x steps; cfw on S_Uw, U-Many, U-Dim8; cw on U-Many; 64 + 16 at equal calls (x4 steps) | 10 |
| u10 | `ed9218e7`, `d99b9998` | stored-row lift removed (`exact_nolift`) on S_Uc (seeds 0-1) and U-Str ch067; toy copies of the live level route (zc, knee 80, head on the mean / log-mean-exp) on S_Uw and S_Uc; floor seeds; wider-kick narrow start S_Ucw; live-reach start S_Ul and rows cl; 500-step ramp (seeds 0-1); ch067 seed 1 | 2 starts, 3 floors, 15 |
| u11 | `8d4380a2` | MLE start kick law: Gaussian kicks of 1.0 and 1.5 basin widths (S_Ug10, S_Ug15) against S_Uw's 2.5 | 2 starts, 2 |

The core per-basin readout (`run.py` `strat_core_*`) entered at `a02f9cd7`; u1b, u1c, the u2 arms other than S_U8wk, and u3 S_Uc cf mest seed 0 lack it ('–'). `u_table.py` was amended at `a02f9cd7`, `18bfc304`
(`--whole`) and `ed9218e7` (held window 'n/a' under 3 evals, worst-seed columns, `pullb`); all tables were printed at `d99b9998`. The u8 comment motivated the knee
arms by "~98% of fresh rows past their knee"; the logged knee share (`sat_f`) was 0.39 at TB entry falling to 0.03-0.08 and 0.98 was `lvl_pos` (comment corrected at
`ed9218e7`). Under `center mest` a larger fresh knee also moves the level, so the u8 knee arms vary both.

Common to every arm unless the arm says otherwise:
- Target (`target.py::MixtureTarget`, `ladder.py` `_U`): U-Base = 4 Gaussian basins on [-1, 1]^4, coordinates bounded, wrapped (period 2), bounded, wrapped, sigma 0.02, equal weights, one fixed
  condition, `target_seed 0`; log Z, samples and basin masses exact. Variants (`_UP2`): U-Many M 16, `weight_spread 2.5` (basin masses 0.003%-47%); U-Str `aniso 10`
  (per-basin axis widths sigma·√10 and sigma/√10); U-Dim8 N 8; U-Sub = U-Base with 3 or 2 basins found (`anchor_mode subset`).
- Flow: 2 autoregressive spline blocks, 8 bins, MADE 64 x 2. Each MLE start is saved once and loaded by every TB arm on it.
- TB: 6000 steps; LR ramps geometrically from 0.01x to `tb_lr` 3e-4 over 2000 steps, holds, then cosine to 0.1x over the last 1500. Per step: 256 fresh draws of q +
  64 stored rows. 2048 stored rows = basin centres x copies (512 x 4; 128 x 16 on U-Many; 1536 / 1024 on U-Sub = 512 x 3 / 2 found basins), kicked by the row law. Fresh knee 2, stored knee 10 unless the route says
  otherwise. Evals every 250 steps, 16384 draws.
- Per-basin readout (`strat_samples 512`) on every arm built by `ustage` (u1c onward); none on u1b's 16 seed-0 arms.
- Seeds: `seed 0` for every start except S_Uw1. n in the tables counts TB seeds from one MLE start. `evaluate()` draws from the training generator (`run.py` 324,
  388; TB picks 745-767), so readout-on and readout-off runs on one seed are different streams (u1b vs u6 seed 0; `floor_UM` vs `floor_UMs`, whose configs differ
  only in `strat_samples`).
- Local GPU, `mem_frac 0.06`, 2-3 arms at a time, 4-32 wall minutes per arm.

Level routes (`_ROUTES2` and inline overrides); stored-row laws (`_UROWS`), radius in units of sigma, where p's thermal radius is sigma·√N (2 at N 4, 2.83 at N 8):

| route | level (L) and knees | | rows | construction |
|---|---|---|---|---|
| mest | Huber M-estimate over fresh (knee 2) and stored (knee 10) rows | | cw | centre + isotropic Gaussian sd 1 (round basins: exact basin draws) |
| mestmadf / mestk5 / mestk10 | mest, fresh knee 1.345 x (1.4826 x MAD) / 5 / 10 | | cf | centre + uniform direction, radius log-uniform 0.05-2.15 (crystal kick law's form) |
| head2 | detached head on the fresh draws' log-mean-exp; knees 2 / 10 | | cfw | cf out to 1.75·√N (3.5 at N 4, 4.95 at N 8) |
| exactz / exactk18 | exact log Z / exact log Z - 1.8; knees 2 / 10 | | ch / ch15 / ch067 | Gaussian shaped by each basin's widths at 1.0x / 1.5x / 0.67x (ch = exact basin draws) |
| livepool | pooled VarGrad, centre = mean of all rows, one knee 40 | | cf (U-Many) / cfm | 128 copies per basin / copies in proportion to basin mass |
| meandet / fk2 | detached mean of all rows / of the fresh draws; knees 2 / 10 | | | |
| zc | per-row TB on stored rows only against a head fitted to the fresh draws' plain mean | | cl | cf law at the live crystal prior's reach: radius 0.028-0.66 |
| zcm80 / zcl80 | zc with stored knee 80, head on the fresh draws' mean / log-mean-exp | | | |
| nolift | L = exact log Z + the stored rows' mean offset at the last eval (`exact_nolift`), fresh knee 2 | | | |

MLE starts (centres x copies, kicked; mean of the start run's last 4 MLE evals; T = (q width / p width)^2 within basins):

| start | MLE rows | KL(p‖q) (nats) | T |
|---|---|---|---|
| S_Uw / S_Uw1 | 4 x 512, Gaussian sd 0.05 (2.5 sigma) | 2.130 / 2.076 | 5.6 / 6.2 |
| S_Uc | 4 x 512, log-uniform radius 0.05-2.15 sigma | 3.662 | 0.45 |
| S_UMw | 16 x 128, Gaussian 0.05, equal copies | 3.277 | 6.6 |
| S_USw | 4 x 512, basin-shaped Gaussian at 2.5x | 2.262 | 7.7 |
| S_U8w / S_U8wk | 4 x 512, Gaussian 0.05 / 0.0372 (N 8) | 4.112 / 2.247 | 5.9 / 3.3 |
| S_Ucw | 4 x 512, log-uniform radius 0.05-3.5 sigma | 2.291 | 0.61 |
| S_Ul | 4 x 512, log-uniform radius 0.028-0.66 sigma | 9.808 | 0.40 |
| S_Ug15 / S_Ug10 | 4 x 512, Gaussian sd 0.03 / 0.02 (1.5 / 1.0 sigma) | 0.714 / 0.217 | 2.26 / 1.00 |
| S_Us3w / S_Us2w | 3 / 2 found centres, Gaussian 0.05 | 8.197 / 16.80 at its last MLE eval (MLE stopped at step 600; the 4-eval mean 14.86 includes step 0) | not read |

Floors (fresh-draw MLE, exact draws every step, 20000 steps, last 4 evals): U-Base 0.031 (`u0_fresh_small` seeds 0 / 1: 0.0291 / 0.0323); U-Many 0.0635
(`u2_prep/floor_UM`) and 0.102 (`u4/floor_UMs`), two streams of one config, then 0.0825 and 0.0679 (u10 `floor_UMs1`, `floor_UMs2`: seeds 1, 2); U-Str 0.0336
(`floor_US`, one run); U-Dim8 0.0578 and 0.0532 (`floor_U8`, u10 `floor_U8s1`). The tables keep floor 0.0635 (U-Many) and 0.0578 (U-Dim8), as printed; the four
U-Many floors average 0.079 (range 0.064-0.102). Only `floor_UMs*` and `floor_U8s1` carry the per-basin readout.

Pass rule (in `u_table.py`, written before the stages were read; the basin clause was amended to the core readout after u1b-u2 were read,
`a02f9cd7`, and the held-window 'n/a' rule was added at `ed9218e7`; the clause below is the amended one): on minima-built stored rows, endmed ≤ floor + 0.1 on every seed, held-window calls-to-bar not
'never', no lost basin, every basin with p_m ≥ 0.1% within 1.2x beyond 2 SE on the core readout.

## Data

`D:/crystal_datasets/local_runs/toy_ladder/<rung>/<arm>/` (local machine): `metrics.jsonl` (every eval), `summary.json`, `config.json`, `per_mode.jsonl`,
`parity.jsonl`, `trace.jsonl`; `<arm>.log` beside each. Rung directories `u1b` (u1b and u1c), `u2` (u2m, u2s, u2d), `u2_prep`, `u3`-`u9`; launch logs
`<rung>_launch*.log`; start runs in `u1b_start/`, `u3_start/`, `u5_start/`, `u6_start/`, `u2_prep/S_*`; saved starts in `starts/`. No flow is saved after TB. Tables:
`python analysis/toy_ladder/u_table.py <rungs> --floor <floor> [--whole]`. The persistence table was computed on CPU from `metrics.jsonl` `strat_core_lr` by a scratch
script outside the repository (basin_bias.py, temporary). All run files listed exist as of 2026-12-02 05:00.

## Measurements

Columns (`u_table.py` docstring). KL = KL(p‖q), nats, 16384 draws per eval. **endmed** = median of the TB evals in the last 500 TB steps (3 evals, LR ≤ ~0.3x; ≤ ~0.7x on the half-length arms, whose 750-step decay
starts at 2250), seed
mean; **worst-seed** = largest per-seed endmed. **KLhold** = mean KL at the held LR, 500+ steps past the ramp ('–' = no hold). **Mcalls to bar** = millions of fresh
q draws (stored rows, their energies and the start not counted) until the 3-eval running median of KL is ≤ floor + 0.1 and stays (**stay**) or first gets there
(**first**); **whole** = over the whole TB phase, **held** = over the evals before the decay ('n/a' = under 3 evals between ramp and decay). At 256 per step the ramp
ends at 0.51M calls, the decay starts at 1.15M, the phase ends at 1.54M; one eval = 0.064M. **T** = (q width / p width)^2 within basins; **pull_b** = level minus
stored log w, clamped at the stored knee (nats); **haze** = % of q's draws with log q - log p > 20; all over the last 4 TB evals. **lvl** = level minus log Z over
the hold. **core / cout** = worst seed's largest |ln q_m/p_m| over basins with p_m ≥ 0.1%, each counted within 5 of its widths / most basins outside 1.2x beyond 2 SE
in one eval; max over the last 4 TB evals. Tie resolution for endmed: max(0.02, larger within-run spread of the 3 end evals (0.00-0.19 on U-Base hot; up to
0.18 on the S_Uc knee-2/5/10 arms, 0.51 on S_Uc livepool, 0.55 on U-Sub, 1.74 on U-Dim8 livepool), seed range where n ≥ 2); the `u_table.py` docstring rule is
max(0.02, larger spread), so adding the seed range goes beyond it.
Rows are seed means; n = 1 rows have no seed range.

### U-Base, hot start (S_Uw, S_Uw1)

Caption: U-Base, floor 0.031, bar 0.131 nats; calls whole (stay / first) and held (stay). n = 1-3 TB seeds (cf mest / head2 LR 3e-4 n = 3: u1b seed 0 + u1c seeds 1-2; LR 1e-3 and half rows: u1c seeds 0-1). b64 /
b32 / b16 = 64 + 16 / 32 + 8 / 16 + 4 per step (one eval = 0.016 / 0.008 / 0.004M calls); half = 3000 TB steps, ramp 1000, decay 750. Seed ranges: cf mest
0.017-0.020 and cf head2 0.017-0.021 over 5 runs each (incl. u6 and S_Uw1), b64 0.025-0.033, b32 0.031-0.048, b16 0.067-0.087. Tie resolution 0.02 for the
log-Z-level rows.

| arm | n | endmed (nats) | worst-seed endmed (nats) | KLhold (nats) | Mcalls to bar, whole: stay / first | Mcalls to bar, held: stay | T | pull_b (nats) | haze (%) | lvl (nats) | core / cout |
|---|---|---|---|---|---|---|---|---|---|---|---|
| u1b cw head2 LR 3e-4 | 1 | 0.015 | 0.015 | 0.033 | 0.27 / 0.27 | 0.27 | 0.98 | -0.02 | 0.47 | -0.0 | – |
| u1b cw mest LR 3e-4 | 1 | 0.015 | 0.015 | 0.045 | 0.27 / 0.27 | 0.27 | 0.98 | -0.03 | 0.46 | -0.0 | – |
| u1b cw exactz LR 3e-4 | 1 | 0.016 | 0.016 | 0.045 | 0.27 / 0.27 | 0.27 | 0.99 | -0.02 | 0.46 | 0.0 | – |
| u1b cf exactz LR 3e-4 | 1 | 0.016 | 0.016 | 0.053 | 0.33 / 0.33 | 0.33 | 0.97 | -0.01 | 0.43 | 0.0 | – |
| u1b cf mest LR 3e-4 | 3 | 0.018 | 0.020 | 0.052 | 0.33 / 0.33 | 0.33 | 0.97 | -0.02 | 0.45 | -0.0 | – |
| u1b cf head2 LR 3e-4 | 3 | 0.018 | 0.019 | 0.045 | 0.31 / 0.31 | 0.31 | 0.98 | -0.01 | 0.45 | -0.0 | – |
| u6 cf head2 LR 3e-4 | 1 | 0.018 | 0.018 | 0.051 | 0.33 / 0.33 | 0.33 | 0.97 | -0.01 | 0.44 | -0.0 | 0.04 / 0 |
| u6 cf mest LR 3e-4 | 1 | 0.019 | 0.019 | 0.049 | 0.33 / 0.33 | 0.33 | 0.96 | -0.02 | 0.45 | -0.0 | 0.04 / 0 |
| u6 [S_Uw1] cf mest LR 3e-4 | 1 | 0.020 | 0.020 | 0.048 | 0.29 / 0.29 | 0.29 | 0.96 | -0.03 | 0.39 | -0.0 | 0.04 / 0 |
| u6 [S_Uw1] cf head2 LR 3e-4 | 1 | 0.021 | 0.021 | 0.043 | 0.29 / 0.29 | 0.29 | 0.97 | -0.02 | 0.39 | -0.0 | 0.04 / 0 |
| u1b cw mestmadf LR 3e-4 | 1 | 0.021 | 0.021 | 0.042 | 0.33 / 0.33 | 0.33 | 0.99 | -0.01 | 0.67 | 0.0 | – |
| u9 cfw mest LR 3e-4 | 1 | 0.021 | 0.021 | 0.050 | 0.33 / 0.33 | 0.33 | 0.97 | -0.03 | 0.44 | -0.0 | 0.03 / 0 |
| u1b cf head2 LR 3e-4 half | 2 | 0.022 | 0.024 | 0.051 | 0.20 / 0.20 | 0.20 | 0.97 | -0.03 | 0.46 | -0.0 | – |
| u1b cf head2 LR 1e-3 | 2 | 0.023 | 0.023 | 0.095 | 0.94 / 0.20 | 0.65 | 0.97 | -0.01 | 0.49 | -0.0 | – |
| u1b cf mest LR 3e-4 half | 2 | 0.023 | 0.024 | 0.070 | 0.27 / 0.27 | 0.27 | 0.97 | -0.04 | 0.46 | -0.0 | – |
| u1b cf mest LR 1e-3 | 2 | 0.023 | 0.023 | 0.079 | 0.46 / 0.20 | 0.46 | 0.97 | -0.02 | 0.46 | -0.1 | – |
| u1b cw meandet LR 3e-4 | 1 | 0.025 | 0.025 | 0.125 | 1.04 / 0.40 | 1.04 | 0.98 | -1.35 | 0.49 | -1.5 | – |
| u3 cf head2 LR 3e-4 b64 | 2 | 0.027 | 0.029 | 0.095 | 0.23 / 0.08 | 0.23 | 0.97 | -0.01 | 0.51 | -0.0 | 0.09 / 0 |
| u3 cf mest LR 3e-4 b64 | 2 | 0.029 | 0.033 | 0.105 | 0.24 / 0.09 | 0.24 | 0.96 | -0.03 | 0.51 | -0.1 | 0.08 / 0 |
| u1b cf mestmadf LR 3e-4 | 1 | 0.029 | 0.029 | 0.046 | 0.40 / 0.40 | 0.40 | 0.94 | -0.01 | 0.62 | -0.0 | – |
| u1b cw fk2 LR 3e-4 | 1 | 0.030 | 0.030 | 0.125 | 0.78 / 0.33 | 0.78 | 0.97 | -1.71 | 0.49 | -1.9 | – |
| u1b cw zc LR 3e-4 | 1 | 0.036 | 0.036 | 0.147 | 1.04 / 0.40 | 1.04 | 0.98 | -1.71 | 0.73 | -1.7 | – |
| u8 cf mest b32 LR 3e-4 | 2 | 0.039 | 0.048 | 0.176 | 0.16 / 0.08 | 0.13 | 0.96 | -0.05 | 0.60 | -0.1 | 0.08 / 0 |
| u8 cf mest b16 LR 3e-4 | 2 | 0.077 | 0.087 | 0.316 | 0.09 / 0.09 | never | 0.93 | -0.10 | 0.98 | -0.2 | 0.08 / 0 |
| u1b cw livepool LR 3e-4 | 1 | 0.095 | 0.095 | 0.367 | 1.48 / 1.48 | never | 0.93 | -1.29 | 0.39 | -1.5 | – |
| u1b cf meandet LR 3e-4 | 1 | 0.115 | 0.115 | 0.452 | 1.48 / 1.48 | never | 0.76 | -0.89 | 0.46 | -1.6 | – |
| u1b cf livepool LR 3e-4 | 1 | 0.150 | 0.150 | 0.501 | never / never | never | 0.81 | -1.19 | 0.36 | -1.5 | – |
| u1b cf fk2 LR 3e-4 | 1 | 0.159 | 0.159 | 0.508 | never / never | never | 0.74 | -1.05 | 0.49 | -2.0 | – |
| u6 cf exactk18 LR 3e-4 | 1 | 0.271 | 0.271 | 0.434 | never / never | never | 0.65 | -1.08 | 0.44 | -1.8 | 0.08 / 0 |
| u1b cf zc LR 3e-4 | 1 | 1.085 | 1.085 | 1.118 | never / never | never | 0.48 | -1.14 | 1.04 | -2.1 | – |

First crossing in TB steps (cf mest): 1300 on all three 256 + 64 seeds (ramp 2000), 1050 half-length (ramp 1000), 1300 / 1550 at 64 + 16, 1550 / 3300 at 32 + 8, 5300
/ 5800 at 16 + 4 (decay from step 4500).

### U-Base, narrow start (S_Uc)

Caption: U-Base from S_Uc (start KL 3.66, T 0.45), floor 0.031, bar 0.131; calls whole and held. n = 2 rows are TB seeds 0-1, per-seed endmed mest 0.122 / 0.183,
head2 0.232 / 0.207, livepool 1.058 / 1.659; core / cout on the u3 cf mest row is seed 1 only (seed 0 has no core readout). Tie resolution 0.16 (largest
within-run spread: mest seed 0 0.162; head2 0.115; seed range 0.061). "long" = 12000 TB steps (decay over the last 1500; 3.07M calls); every other
row 6000 steps.

| arm | n | endmed (nats) | worst-seed endmed (nats) | KLhold (nats) | Mcalls to bar, whole: stay / first | Mcalls to bar, held: stay | T | pull_b (nats) | haze (%) | lvl (nats) | core / cout |
|---|---|---|---|---|---|---|---|---|---|---|---|
| u9 cf mest LR 3e-4 long | 1 | 0.071 | 0.071 | 0.282 | 3.02 / 3.02 | never | 0.90 | -0.06 | 1.77 | -0.2 | 0.05 / 0 |
| u9 cw mest LR 3e-4 | 1 | 0.116 | 0.116 | 0.383 | 1.48 / 1.48 | never | 0.96 | -0.22 | 2.36 | -0.2 | 0.07 / 0 |
| u9 cfw mest LR 3e-4 | 1 | 0.124 | 0.124 | 0.391 | 1.54 / 1.54 | never | 0.90 | -0.13 | 2.31 | -0.3 | 0.12 / 0 |
| u3 cf mest LR 3e-4 | 2 | 0.153 | 0.183 | 0.474 | never / never | never | 0.86 | -0.10 | 2.22 | -0.3 | 0.09 / 0 |
| u8 cf mestmadf LR 3e-4 | 1 | 0.183 | 0.183 | 0.582 | never / never | never | 0.85 | -0.03 | 2.72 | -0.4 | 0.17 / 0 |
| u9 cf exactz LR 3e-4 | 1 | 0.195 | 0.195 | 0.473 | never / never | never | 0.85 | 0.03 | 2.44 | 0.0 | 0.11 / 0 |
| u3 cf head2 LR 3e-4 | 2 | 0.220 | 0.232 | 0.562 | never / never | never | 0.86 | -0.00 | 3.03 | -0.0 | 0.31 / 1 |
| u8 cf mestk5 LR 3e-4 | 1 | 0.368 | 0.368 | 0.762 | never / never | never | 0.76 | -0.20 | 2.24 | -0.7 | 0.16 / 0 |
| u8 cf mestk10 LR 3e-4 | 1 | 0.515 | 0.515 | 1.592 | never / never | never | 0.67 | -0.41 | 2.23 | -1.1 | 0.16 / 0 |
| u3 cf livepool LR 3e-4 | 2 | 1.359 | 1.659 | 2.066 | never / never | never | 0.57 | -7.28 | 2.34 | -9.2 | 0.94 / 3 |

KL at matched TB steps, cf mest (nats): seed 0, 6000 steps: 0.564 / 0.383 / 0.308 / 0.122 at steps 2050 / 3050 / 4550 / 6000; the 12000-step arm (same seed): 0.564 /
0.383 / 0.335 / 0.244 / 0.155 / 0.162 / 0.071 at 2050 / 3050 / 4550 / 6050 / 8050 / 10550 / 12000; exactz: 0.752 / 0.549 / 0.265 / 0.161 at 2050 / 3050 / 4550 /
6000.

### U-Many (M 16, weight spread 2.5)

Caption: U-Many from S_UMw (start KL 3.28); two floors from two streams of one config, 0.0635 (bar 0.164) and 0.102 (bar 0.202); calls (stay) at both bars, whole and
held. n = 1 except LR 1e-4 (TB seeds 0-1: head2 0.147 / 0.141, mest 0.156 / 0.150). Equal-copy pairs u2 seed 0 / u4 seed 1: mest 0.118 / 0.110, head2 0.110 / 0.110.
Tie resolution 0.02; the two floor streams differ by 0.039. dec4 = cosine over the 4000 post-ramp steps (no hold). `floor_UMs`: KL 0.102, T 1.00, haze 1.49%.

| arm | n | endmed (nats) | worst-seed endmed (nats) | KLhold (nats) | Mcalls to bar, whole, stay: bar 0.164 / 0.202 | Mcalls to bar, held, stay: bar 0.164 / 0.202 | T | pull_b (nats) | haze (%) | lvl (nats) | core / cout |
|---|---|---|---|---|---|---|---|---|---|---|---|
| u2 cfm exactz LR 3e-4 | 1 | 0.108 | 0.108 | 0.253 | 1.24 / 1.18 | never / never | 0.92 | -0.05 | 0.72 | 0.0 | – |
| u2 cf head2 LR 3e-4 | 1 | 0.110 | 0.110 | 0.179 | 1.11 / 0.86 | 1.11 / 0.86 | 0.91 | -0.06 | 0.77 | -0.0 | – |
| u4 cf mest LR 3e-4 | 1 | 0.110 | 0.110 | 0.235 | 1.37 / 1.11 | 1.11 / 1.11 | 0.91 | -0.09 | 0.78 | -0.1 | 0.42 / 2 |
| u2 cf exactz LR 3e-4 | 1 | 0.110 | 0.110 | 0.217 | 1.37 / 1.24 | never / never | 0.91 | -0.06 | 0.78 | 0.0 | – |
| u4 cf head2 LR 3e-4 | 1 | 0.110 | 0.110 | 0.196 | 1.37 / 1.18 | never / never | 0.92 | -0.07 | 0.84 | -0.0 | 0.41 / 2 |
| u2 cf mest LR 3e-4 | 1 | 0.118 | 0.118 | 0.233 | 1.31 / 1.18 | never / never | 0.90 | -0.10 | 0.81 | -0.1 | – |
| u9 cfw mest LR 3e-4 | 1 | 0.122 | 0.122 | 0.236 | 1.31 / 1.11 | never / 1.11 | 0.91 | -0.15 | 0.97 | -0.1 | 0.37 / 1 |
| u6 cfm mest LR 3e-4 | 1 | 0.127 | 0.127 | 0.213 | 1.43 / 1.24 | never / 1.11 | 0.90 | -0.11 | 0.78 | -0.1 | 3.50 / 5 |
| u7 cf mest LR 3e-4 dec4 | 1 | 0.130 | 0.130 | – | 1.11 / 0.92 | n/a / n/a | 0.90 | -0.11 | 0.92 | -0.1 | 0.38 / 2 |
| u4 cf head2 LR 1e-4 | 2 | 0.144 | 0.147 | 0.229 | 1.37 / 1.18 | never / never | 0.89 | -0.09 | 0.95 | -0.0 | 0.61 / 3 |
| u4 cf mest LR 1e-4 | 2 | 0.153 | 0.156 | 0.240 | 1.47 / 1.31 | never / never | 0.88 | -0.13 | 0.97 | -0.1 | 0.63 / 4 |
| u9 cf mest b64 LR 3e-4 x4 | 1 | 0.169 | 0.169 | 0.311 | never / 1.40 | never / never | 0.89 | -0.14 | 0.90 | -0.2 | 0.73 / 2 |
| u2 cfm head2 LR 3e-4 | 1 | 0.176 | 0.176 | 0.368 | never / 1.43 | never / never | 0.88 | -0.07 | 1.24 | -0.0 | – |
| u2 cfm mest LR 3e-4 | 1 | 0.204 | 0.204 | 0.222 | never / never | never / never | 0.87 | -0.15 | 0.89 | -0.1 | – |
| u9 cw mest LR 3e-4 | 1 | 0.208 | 0.208 | 0.484 | never / never | never / never | 0.97 | -0.40 | 2.08 | -0.3 | 1.00 / 4 |
| u8 cf mest b64 LR 3e-4 | 1 | 0.234 | 0.234 | 0.392 | never / never | never / never | 0.88 | -0.25 | 1.40 | -0.2 | 0.98 / 6 |
| u2 cf livepool LR 3e-4 | 1 | 0.306 | 0.306 | 0.763 | never / never | never / never | 0.79 | -1.39 | 0.66 | -1.7 | – |
| u2 cfm livepool LR 3e-4 | 1 | 0.405 | 0.405 | 0.909 | never / never | never / never | 0.80 | -1.72 | 0.68 | -1.8 | – |

### U-Str (aniso 10)

Caption: U-Str from S_USw (start KL 2.26), floor 0.0336 (one run), bar 0.134; calls whole and held. ch mest: u2 seed 0 0.077, u4 seeds 1-2 0.089 / 0.079; ch head2:
0.078; 0.077 / 0.079; cf mest u2 seed 0 0.094, u6 seed 1 0.108. Tie resolution 0.02 (seed ranges 0.002-0.014). ch15 and ch067 are n = 1.

| arm | n | endmed (nats) | worst-seed endmed (nats) | KLhold (nats) | Mcalls to bar, whole: stay / first | Mcalls to bar, held: stay | T | pull_b (nats) | haze (%) | lvl (nats) | core / cout |
|---|---|---|---|---|---|---|---|---|---|---|---|
| u2 ch exactz LR 3e-4 | 1 | 0.077 | 0.077 | 0.178 | 0.81 / 0.81 | 0.81 | 0.99 | -0.09 | 1.52 | 0.0 | – |
| u2 ch mest LR 3e-4 | 1 | 0.077 | 0.077 | 0.123 | 0.68 / 0.68 | 0.68 | 0.99 | -0.13 | 1.54 | -0.1 | – |
| u4 ch head2 LR 3e-4 | 2 | 0.078 | 0.079 | 0.149 | 1.09 / 0.97 | 1.09 | 0.99 | -0.09 | 1.51 | 0.0 | 0.16 / 0 |
| u2 ch head2 LR 3e-4 | 1 | 0.078 | 0.078 | 0.123 | 0.93 / 0.93 | 0.93 | 0.99 | -0.08 | 1.55 | -0.0 | – |
| u4 ch mest LR 3e-4 | 2 | 0.084 | 0.089 | 0.128 | 0.97 / 0.84 | 0.97 | 0.99 | -0.14 | 1.50 | -0.1 | 0.16 / 0 |
| u6 ch15 mest LR 3e-4 | 1 | 0.088 | 0.088 | 0.150 | 1.13 / 1.00 | 1.13 | 1.02 | -0.05 | 1.58 | -0.1 | 0.24 / 0 |
| u2 cf mest LR 3e-4 | 1 | 0.094 | 0.094 | 0.198 | 1.32 / 1.32 | never | 0.96 | -0.06 | 1.55 | -0.1 | – |
| u2 cf exactz LR 3e-4 | 1 | 0.096 | 0.096 | 0.178 | 1.45 / 1.45 | never | 0.96 | -0.02 | 1.56 | 0.0 | – |
| u2 cf head2 LR 3e-4 | 1 | 0.102 | 0.102 | 0.173 | 1.45 / 1.06 | never | 0.95 | -0.02 | 1.49 | 0.0 | – |
| u6 cf mest LR 3e-4 | 1 | 0.108 | 0.108 | 0.279 | 1.38 / 1.38 | never | 0.95 | -0.08 | 1.38 | -0.2 | 0.26 / 1 |
| u6 ch067 mest LR 3e-4 | 1 | 0.197 | 0.197 | 0.135 | never / 1.00 | 1.00 | 0.88 | -0.22 | 3.18 | -0.1 | 0.46 / 1 |
| u2 ch livepool LR 3e-4 | 1 | 0.242 | 0.242 | 0.520 | never / never | never | 0.94 | -9.56 | 0.81 | -10.4 | – |
| u2 cf livepool LR 3e-4 | 1 | 0.506 | 0.506 | 0.874 | never / never | never | 0.84 | -10.31 | 0.70 | -11.0 | – |

### U-Dim8 (N 8)

Caption: U-Dim8 from S_U8w (start KL 4.11) or the heat-matched S_U8wk (2.25), floor 0.0578 (one run), bar 0.158; calls whole and held. All rows n = 1; tie resolution
0.02 nominal, within-run spreads up to 0.10 (S_U8w b64; 0.08 on S_U8wk mest), 1.74 on livepool. x4 = 64 + 16 per step for 24000 TB steps (ramp 8000, decay 6000): 1.54M calls, as at 256 + 64; b64 without x4 = 6000
steps, 0.38M calls.

| arm | n | endmed (nats) | worst-seed endmed (nats) | KLhold (nats) | Mcalls to bar, whole: stay / first | Mcalls to bar, held: stay | T | pull_b (nats) | haze (%) | lvl (nats) | core / cout |
|---|---|---|---|---|---|---|---|---|---|---|---|
| u9 cfw mest LR 3e-4 | 1 | 0.076 | 0.076 | 0.244 | 1.48 / 1.48 | never | 0.97 | -0.08 | 2.31 | -0.2 | 0.10 / 0 |
| u2 [S_U8wk] cf head2 LR 3e-4 | 1 | 0.076 | 0.076 | 0.246 | 1.36 / 1.10 | 1.10 | 0.97 | -0.03 | 2.64 | -0.0 | 0.07 / 0 |
| u2 cf mest LR 3e-4 | 1 | 0.087 | 0.087 | 0.353 | 1.48 / 1.48 | never | 0.95 | -0.05 | 2.30 | -0.2 | – |
| u7 cf mest LR 1e-4 | 1 | 0.088 | 0.088 | 0.182 | 1.42 / 0.84 | never | 0.96 | -0.07 | 2.18 | -0.1 | 0.06 / 0 |
| u2 cf head2 LR 3e-4 | 1 | 0.090 | 0.090 | 0.396 | 1.48 / 1.48 | never | 0.96 | -0.02 | 2.40 | -0.0 | – |
| u2 cf exactz LR 3e-4 | 1 | 0.094 | 0.094 | 0.277 | 1.48 / 1.48 | never | 0.97 | -0.01 | 2.38 | 0.0 | – |
| u7 cf mest LR 3e-4 dec4 | 1 | 0.098 | 0.098 | – | 1.36 / 1.36 | n/a | 0.95 | -0.05 | 2.23 | -0.1 | 0.06 / 0 |
| u2 [S_U8wk] cf mest LR 3e-4 | 1 | 0.105 | 0.105 | 0.234 | 1.54 / 1.54 | never | 0.95 | -0.06 | 2.60 | -0.2 | 0.09 / 0 |
| u9 cf mest b64 LR 3e-4 x4 | 1 | 0.122 | 0.122 | 0.459 | 1.36 / 1.36 | never | 0.96 | -0.04 | 2.40 | -0.3 | 0.11 / 0 |
| u8 cf mest b64 LR 3e-4 | 1 | 0.165 | 0.165 | 0.741 | never / never | never | 0.94 | -0.13 | 3.02 | -0.4 | 0.07 / 0 |
| u2 cf livepool LR 3e-4 | 1 | 1.061 | 1.061 | 2.753 | never / never | never | 0.67 | -16.52 | 2.40 | -17.5 | – |

### U-Sub (search found 3 or 2 of 4 basins)

Caption: U-Base with MLE and stored rows on 3 found basins (S_Us3w, start KL 8.20) or 2 (S_Us2w, 16.80 at the last MLE eval), floor 0.031, bar 0.131; calls whole and held; n = 1 per row.
Lost basins (> 5% of p's mass, q under 10% of it): 1 on every S_Us3w row, 2 on every S_Us2w row. core includes the found basins' renormalisation (q_m/p_m = 1/(1 -
p_missing)).

| arm | n | endmed (nats) | worst-seed endmed (nats) | KLhold (nats) | Mcalls to bar, whole: stay / first | Mcalls to bar, held: stay | T | pull_b (nats) | haze (%) | lvl (nats) | core / cout |
|---|---|---|---|---|---|---|---|---|---|---|---|
| u5 [S_Us3w] cf mest LR 3e-4 | 1 | 8.196 | 8.196 | 8.399 | never / never | never | 0.95 | -0.05 | 1.04 | -0.4 | 30.91 / 4 |
| u5 [S_Us3w] cf exactz LR 3e-4 | 1 | 8.261 | 8.261 | 8.521 | never / never | never | 1.01 | 0.16 | 1.20 | 0.0 | 29.23 / 4 |
| u5 [S_Us3w] cf head2 LR 3e-4 | 1 | 8.455 | 8.455 | 8.388 | never / never | never | 0.98 | -0.03 | 1.15 | -0.3 | 30.63 / 4 |
| u5 [S_Us3w] cf livepool LR 3e-4 | 1 | 9.045 | 9.045 | 8.643 | never / never | never | 0.82 | -4.60 | 1.02 | -5.5 | 32.73 / 4 |
| u5 [S_Us2w] cf head2 LR 3e-4 | 1 | 20.400 | 20.400 | 21.069 | never / never | never | 0.97 | 0.01 | 1.07 | -0.7 | 45.10 / 4 |
| u5 [S_Us2w] cf mest LR 3e-4 | 1 | 22.419 | 22.419 | 19.984 | never / never | never | 0.94 | -0.06 | 1.08 | -0.8 | 48.37 / 4 |

### Draws per step at equal calls (u9 x4 vs 256 + 64)

Caption: mest, cf rows (128 copies per basin on U-Many), LR 3e-4, one TB seed per row. Calls whole (stay / first). Bars: U-Dim8 0.158; U-Many 0.164 / 0.202 (floors
0.0635 / 0.102). Tie resolution 0.02 nominal; within-run spreads 0.02-0.10 on the 64 + 16 rows.

| problem | arm | fresh + stored per step | TB steps (ramp / decay) | calls (M) | endmed (nats) | KLhold (nats) | Mcalls to bar, whole: stay / first | T | pull_b (nats) | haze (%) | core / cout |
|---|---|---|---|---|---|---|---|---|---|---|---|
| U-Dim8 | u2 cf mest | 256 + 64 | 6000 (2000 / 1500) | 1.54 | 0.087 | 0.353 | 1.48 / 1.48 | 0.95 | -0.05 | 2.30 | – |
| U-Dim8 | u8 cf mest b64 | 64 + 16 | 6000 (2000 / 1500) | 0.38 | 0.165 | 0.741 | never / never | 0.94 | -0.13 | 3.02 | 0.07 / 0 |
| U-Dim8 | u9 cf mest b64 x4 | 64 + 16 | 24000 (8000 / 6000) | 1.54 | 0.122 | 0.459 | 1.36 / 1.36 | 0.96 | -0.04 | 2.40 | 0.11 / 0 |
| U-Many | u2 seed 0 / u4 seed 1, cf mest | 256 + 64 | 6000 (2000 / 1500) | 1.54 | 0.118 / 0.110 | 0.233 / 0.235 | stay, bar 0.164: 1.31 / 1.37; bar 0.202: 1.18 / 1.11 | 0.90 / 0.91 | -0.10 / -0.09 | 0.81 / 0.78 | – (seed 0); 0.42 / 2 (seed 1) |
| U-Many | u8 cf mest b64 | 64 + 16 | 6000 (2000 / 1500) | 0.38 | 0.234 | 0.392 | never at both bars | 0.88 | -0.25 | 1.40 | 0.98 / 6 |
| U-Many | u9 cf mest b64 x4 | 64 + 16 | 24000 (8000 / 6000) | 1.54 | 0.169 | 0.311 | stay, bar 0.164: never; bar 0.202: 1.40 | 0.89 | -0.14 | 0.90 | 0.73 / 2 |

### Stored-row law and width

Caption: route mest, LR 3e-4, 6000 TB steps unless stated; values from the per-problem tables (n = 1 unless stated). Radius in units of sigma. Floors / bars: U-Base
0.031 / 0.131, U-Str 0.0336 / 0.134, U-Many 0.0635-0.102 / 0.164-0.202, U-Dim8 0.0578 / 0.158. Tie resolution 0.02, except S_Uc (0.16).

| problem (start) | rows | radius / width | endmed (nats) | KLhold (nats) | T | pull_b (nats) | haze (%) | core / cout |
|---|---|---|---|---|---|---|---|---|
| U-Base (S_Uw) | cw | Gaussian sd 1 | 0.015 | 0.045 | 0.98 | -0.03 | 0.46 | – |
| U-Base (S_Uw) | cf (n = 3) | 0.05-2.15 | 0.018 | 0.052 | 0.97 | -0.02 | 0.45 | – |
| U-Base (S_Uw) | cfw | 0.05-3.5 | 0.021 | 0.050 | 0.97 | -0.03 | 0.44 | 0.03 / 0 |
| U-Base (S_Uc) | cf (n = 2) | 0.05-2.15 | 0.153 (worst 0.183) | 0.474 | 0.86 | -0.10 | 2.22 | 0.09 / 0 |
| U-Base (S_Uc) | cf, 12000 steps | 0.05-2.15 | 0.071 | 0.282 | 0.90 | -0.06 | 1.77 | 0.05 / 0 |
| U-Base (S_Uc) | cfw | 0.05-3.5 | 0.124 | 0.391 | 0.90 | -0.13 | 2.31 | 0.12 / 0 |
| U-Base (S_Uc) | cw | Gaussian sd 1 | 0.116 | 0.383 | 0.96 | -0.22 | 2.36 | 0.07 / 0 |
| U-Str (S_USw) | ch067 | basin-shaped, 0.67x | 0.197 | 0.135 | 0.88 | -0.22 | 3.18 | 0.46 / 1 |
| U-Str (S_USw) | ch (u2 seed 0 / u4 seeds 1-2) | basin-shaped, 1.0x | 0.077 / 0.084 | 0.123 / 0.128 | 0.99 | -0.13 / -0.14 | 1.54 / 1.50 | – (u2); 0.16 / 0 (u4) |
| U-Str (S_USw) | ch15 | basin-shaped, 1.5x | 0.088 | 0.150 | 1.02 | -0.05 | 1.58 | 0.24 / 0 |
| U-Str (S_USw) | cf (seeds 0 / 1) | 0.05-2.15, isotropic | 0.094 / 0.108 | 0.198 / 0.279 | 0.96 / 0.95 | -0.06 / -0.08 | 1.55 / 1.38 | – (seed 0); 0.26 / 1 (seed 1) |
| U-Many (S_UMw) | cf (seeds 0 / 1) | 0.05-2.15 | 0.118 / 0.110 | 0.233 / 0.235 | 0.90 / 0.91 | -0.10 / -0.09 | 0.81 / 0.78 | – (seed 0); 0.42 / 2 (seed 1) |
| U-Many (S_UMw) | cfw | 0.05-3.5 | 0.122 | 0.236 | 0.91 | -0.15 | 0.97 | 0.37 / 1 |
| U-Many (S_UMw) | cw | Gaussian sd 1 | 0.208 | 0.484 | 0.97 | -0.40 | 2.08 | 1.00 / 4 |
| U-Dim8 (S_U8w) | cf | 0.05-2.15 | 0.087 | 0.353 | 0.95 | -0.05 | 2.30 | – |
| U-Dim8 (S_U8w) | cfw | 0.05-4.95 | 0.076 | 0.244 | 0.97 | -0.08 | 2.31 | 0.10 / 0 |

### u10-u11: level route as in the live trainer, lift removed, start kick law, ramp

Caption: route as named, cf rows unless named, LR 3e-4, 6000 TB steps (2000 ramp, 1500 decay; r500 = 500-step ramp), one TB seed per row unless named; values per
run. Floor / bar: U-Base 0.031 / 0.131, U-Str 0.0336 / 0.134. Calls held = Mcalls to bar over the held window ('never' = not by the decay; first = first crossing).
Tie resolution 0.02; 0.16 on the S_Uc and S_Ul rows (largest within-run spread on S_Uc). Start columns: MLE start KL (nats) and T. Reference rows repeat earlier tables.

| start (start KL, T) | route / rows | endmed (nats) | KLhold (nats) | calls held (M) | T | pull_b (nats) | lvl (nats) | haze (%) | core / cout |
|---|---|---|---|---|---|---|---|---|---|
| S_Uw (2.13, 5.6) | mest (u6, reference) | 0.019 | 0.049 | 0.33 | 0.96 | -0.02 | -0.04 | 0.45 | 0.04 / 0 |
| S_Uw | mest, r500, seeds 0 / 1 | 0.018 / 0.019 | 0.050 / 0.066 | 0.20 / 0.20 | 0.97 | -0.02 | -0.04 | 0.42 / 0.44 | 0.03-0.04 / 0 |
| S_Uw | zcm80 | 1.220 | 1.219 | never | 0.46 | -1.35 | -2.55 | 1.21 | 0.14 / 0 |
| S_Uw | zcl80 | 0.107 | 0.144 | never | 0.96 | -0.00 | 0.00 | 0.71 | 0.07 / 0 |
| S_Ug15 (0.714, 2.26) | mest | 0.080 | 0.179 | never (first 0.24) | 0.90 | -0.07 | -0.11 | 1.55 | 0.09 / 0 |
| S_Ug10 (0.217, 1.00) | mest | 0.059 | 0.235 | never (first 0.03) | 0.93 | -0.06 | -0.13 | 2.00 | 0.06 / 0 |
| S_Uc (3.66, 0.45) | mest (u3, seeds 0 / 1, reference) | 0.122 / 0.183 | 0.517 / 0.432 | never | 0.84 / 0.87 | -0.08 / -0.12 | -0.32 / -0.34 | 2.27 / 2.17 | – ; 0.09 / 0 |
| S_Uc | nolift, seeds 0 / 1 | 0.176 / 0.156 | 0.471 / 0.477 | never | 0.88 / 0.90 | 0.00 | +0.20 / +0.36 | 2.41 / 2.69 | 0.12-0.13 / 0 |
| S_Uc | zcm80 | 2.585 | 2.587 | never | 0.46 | -7.13 | -10.58 | 3.70 | 0.23 / 0 |
| S_Uc | zcl80 | 0.430 | 0.448 | never | 0.83 | -0.04 | -0.00 | 9.06 | 0.28 / 2 |
| S_Ucw (2.29, 0.61) | mest / head2 | 0.185 / 0.185 | 0.610 / 0.484 | never | 0.86 / 0.87 | -0.09 / -0.01 | -0.38 / -0.01 | 2.76 / 2.87 | 0.16-0.17 / 0 |
| S_Ul (9.81, 0.40) | mest, cf rows | 0.132 | 0.344 | never | 0.86 | -0.12 | -0.21 | 1.68 | 0.11 / 0 |
| S_Ul | mest, cl rows | 0.134 | 0.364 | never | 0.86 | -0.05 | -0.26 | 1.68 | 0.15 / 0 |
| S_Ul | nolift, cl rows | 0.134 | 0.287 | never | 0.89 | -0.01 | -0.01 | 1.60 | 0.13 / 0 |
| S_USw (2.26, 7.7) | mest, ch067, seeds 0 (u6) / 1 | 0.197 / 0.084 | 0.135 / 0.159 | 1.06 / never | 0.88 / 0.95 | -0.22 / -0.10 | -0.10 / -0.09 | 3.18 / 1.41 | 0.46 / 1; 0.17 / 0 |
| S_USw | nolift, ch067 | 0.080 | 0.161 | 1.00 | 0.96 | -0.00 | +0.17 | 1.56 | 0.17 / 0 |

### U-Many per-basin persistent bias

Caption: mean ln(q_m/p_m) (nats) on the core readout over each run's last 8 evals (TB: global steps 6750-8400, x4 run 24750-26400; floor: last 8 MLE evals, steps
14000-20000, 7 distinct steps, step 20000 logged twice). n = 8 per cell, SE = sd/√8 assuming independent evals (0.01-0.14 nats); * = |mean| > ln 1.2 + 2 SE. Basins
by p_m; basin 6 (0.003%) is below the 0.1% scoring threshold. One run per column; the floor is a fresh-draw MLE run from its own start, not a TB arm. Other U-Many TB
runs with the readout (u4 LR 1e-4 seeds 0-1, u8 b64): basin 4 -0.35 to -0.66, 4-7 persistent basins each.

| basin | p_m (%) | floor_UMs | u4 cf mest s1 | u4 cf head2 s1 | u7 cf mest dec4 | u9 cfw mest | u9 cw mest | u9 cf mest b64 x4 | u6 cfm mest s1 |
|---|---|---|---|---|---|---|---|---|---|
| 7 | 47.31 | -0.01 | +0.02 | +0.03 | +0.02 | +0.01 | +0.01 | +0.04 | +0.04 |
| 5 | 13.51 | -0.02 | -0.01 | -0.03 | -0.01 | -0.03 | -0.01 | +0.01 | -0.02 |
| 11 | 12.21 | -0.01 | +0.04 | +0.03 | +0.01 | -0.01 | +0.01 | +0.01 | +0.04 |
| 13 | 5.73 | -0.01 | -0.21 | -0.21 | -0.24* | -0.12 | -0.70* | -0.01 | -0.20 |
| 3 | 5.41 | -0.03 | -0.06 | -0.06 | -0.06 | -0.03 | +0.00 | -0.03 | -0.02 |
| 4 | 4.30 | -0.05 | -0.25* | -0.30* | -0.35* | -0.23* | -0.53* | -0.57* | -0.33* |
| 0 | 3.69 | -0.03 | -0.05 | -0.03 | -0.01 | +0.01 | +0.06 | -0.07 | -0.02 |
| 9 | 3.60 | -0.12 | -0.07 | -0.07 | -0.02 | -0.29* | -0.72* | -0.65* | -0.07 |
| 2 | 2.39 | +0.02 | -0.01 | -0.03 | +0.01 | +0.00 | -0.17 | -0.04 | -0.11 |
| 14 | 0.55 | +0.00 | -0.02 | -0.04 | -0.02 | +0.20 | +0.17 | -0.14 | -0.17 |
| 10 | 0.36 | -5.55* | +0.31* | +0.26 | +0.36* | +0.30* | +0.20 | +0.27* | -0.00 |
| 8 | 0.29 | -0.09 | +0.04 | +0.04 | -0.10 | +0.09 | +0.27* | -0.06 | -0.47* |
| 15 | 0.25 | -0.36* | +0.06 | +0.05 | -0.02 | +0.11 | +0.24* | +0.07 | -3.17* |
| 12 | 0.21 | +0.10 | +0.10 | +0.15 | +0.20 | +0.23 | +0.40* | +0.22 | -0.50* |
| 1 | 0.20 | -0.38 | +0.43* | +0.47* | +0.27* | +0.33* | +0.48* | +0.05 | -0.13 |
| 6 | 0.003 (unscored) | -1.36 | +2.69 | +2.48 | +1.21 | +0.91 | +2.22 | +1.18 | +2.69 |
| persistent basins (of 15 scored) | | 2 | 3 | 2 | 4 | 4 | 7 | 3 | 4 |
| KL(p‖q), mean of the same 8 evals (nats) | | 0.106 | 0.144 | 0.147 | 0.138 | 0.144 | 0.242 | 0.173 | 0.158 |

## Trends

1. U-Base hot start: the routes with the level at log Z (mest, head2, exactz) end at 0.015-0.021 nats on cw, cf and cfw rows (15 runs at LR 3e-4, 6000 steps, 2 MLE
   starts), against floor seeds 0.029 / 0.032. First and sustained crossings coincide at 0.27-0.33M calls (TB step 1050-1300, inside the 2000-step ramp); half-length
   arms (ramp 1000) cross at 0.20-0.27M.
2. U-Base hot start, level below log Z: on cf rows the routes 1.5-2.1 nats below (livepool, meandet, fk2, zc, exactk18) end at 0.115-1.085, T 0.48-0.81, pull_b -0.89
   to -1.19. On cw rows meandet, fk2 and zc end at 0.025-0.036 and livepool at 0.095, T 0.93-0.98, at 0.78-1.48M calls against 0.27M for the log-Z routes.
3. Between log-Z routes, endmed gaps are under the tie resolution on U-Base hot (0.015-0.021), U-Many cf (0.110-0.118), U-Str ch (0.077-0.084) and cf (0.094-0.108),
   U-Dim8 hot (0.087-0.094) and S_Uc (0.153 / 0.195 / 0.220, resolution 0.16). On U-Many mass copies (cfm) they spread: exactz 0.108, head2 0.176, mest 0.204
   (seed 0) and 0.127 (seed 1).
4. S_Uc: at 6000 TB steps every arm ends at 0.116-1.36, none stays under the bar in the held window, T 0.57-0.96. The 12000-step arm ends at 0.071; its held-LR KL
   was 0.335 at step 4550; evals over steps 8050-10550 range 0.103-0.315 (median 0.162, 11 evals). Its evals match seed 0's 6000-step run exactly up to TB
   step 4300. Fresh knees 5 and 10 end at 0.368 / 0.515 with lvl -0.7 / -1.1 and T 0.76 / 0.67.
5. LR on the harder problems: log-Z routes at LR 3e-4 on U-Many, U-Str, U-Dim8 have KLhold 0.12-0.40 and endmed 0.076-0.122 (cfm, U-Many cw, U-Many dec4, U-Str
   ch067 and the 64 + 16 arms aside; U-Many cw ends at 0.208 / KLhold 0.484, U-Many dec4 at 0.130, ch067 at 0.197). Judged whole (U-Many at bar 0.164), sustained
   crossings fall at 1.31-1.54M calls, inside the decay (from 1.15M), except U-Str ch at 1.0x (0.68-1.09M), ch15 (1.13M), U-Many cf head2 seed 0 (1.11M) and
   U-Many dec4 (1.11M; its decay starts at the ramp end, 0.51M); at the U-Many bar 0.202 they fall at 0.86-1.24M. Held LR 1e-4: U-Dim8 KLhold 0.182 against
   0.277-0.396 at 3e-4, endmed 0.088; U-Many endmed 0.141-0.156 against 0.110-0.118, KLhold 0.220-0.247 (per run) against 0.179-0.235.
6. U-Many floor choice: in the held window 2 of 18 arm families stay under bar 0.164 and 4 of 18 under bar 0.202.
7. U-Many per basin: basin 4 (p 4.3%) reads -0.23 to -0.66 in all 12 TB runs with the core readout (routes mest and head2; rows cf, cfm, cfw, cw; LR 1e-4, 3e-4 and dec4;
   256 and 64 per step; exactz and livepool on U-Many have no core readout) and -0.05 in the
   floor. Basin 10 (0.36%): -5.55 in the floor, +0.20 to +0.56 in 11 of 12 TB runs (cfm -0.00). Basin 1 (0.20%): +0.27 to +0.48 in 10 of 12. Basin 9 (3.6%): -0.01 to
   -0.07 at 256 + 64 on cf and cfm rows, -0.29 to -0.76 on cfw, cw and both 64 + 16 runs. cfm puts basin 15 at -3.17. Unscored basin 6: +0.9 to +2.7 in every TB run,
   -1.36 in the floor.
8. Row law: on U-Str, basin-shaped rows at 0.67x / 1.0x / 1.5x end at 0.197 / 0.077-0.089 / 0.088 and cf at 0.094-0.108. ch067's KLhold (0.135) lies inside the 1.0x
   range (0.123-0.178); its KL rose in the decay (global steps 6750 / 7000 / 8100: 0.124 / 0.483 / 0.197). On S_Uc, cf, cfw and cw end at 0.116-0.183. On U-Many, cw
   ends at 0.208 with pull_b -0.40 (largest magnitude among log-Z arms), cf and cfw at 0.110-0.122. On U-Base hot and U-Dim8 the row laws end within 0.006 and 0.011.
9. Draws per step, U-Base hot, equal steps: endmed 0.017-0.020 (256), 0.025-0.033 (64), 0.031-0.048 (32), 0.067-0.087 (16), all under the bar; haze 0.45 / 0.51 /
   0.60 / 0.98%. Sustained-crossing calls per run 0.27-0.33M (256, mest and head2), 0.20-0.26M (64),
   0.16M whole and 0.13M held (32, seed means). First crossings at TB step 1300-1550 for both 256 and
   64. At equal calls (x4), 64 + 16 ends at 0.122 (U-Dim8) and 0.169 (U-Many) against 0.087 and 0.110-0.118 at 256 + 64 (n = 1 at 64 + 16).
10. U-Sub: every route ends at 8.2-9.0 nats (3 found) or 20.4-22.4 (2 found), lost 1 or 2, T 0.82-1.01; on every row the unfound basins stay lost (q
    under 10% of p's mass). End KL against the start's: 0.00-0.85 nats above on 3 found (start 8.20), 3.6-5.6 above on 2 found (start 16.80).
11. Level and pull_b: on exactz, head2 and knee-2 mest arms, lvl -0.4 to 0.0 (-0.3 to -0.8 on U-Sub mest / head2) and pull_b -0.40 to +0.16. On livepool, pull_b / lvl:
    -1.19 / -1.5 and -1.29 / -1.5 (U-Base hot cf, cw), -1.39 / -1.7 and -1.72 / -1.8 (U-Many cf, cfm), -4.60 / -5.5 (U-Sub, 3 found), -7.28 / -9.2 (S_Uc), -9.56 / -10.4 and -10.31 / -11.0 (U-Str
    ch, cf), -16.52 / -17.5 (U-Dim8).
12. Haze by problem: 0.36-1.04% U-Base hot, 0.66-2.08% U-Many, 0.70-3.18% U-Str, 1.77-3.03% S_Uc, 2.18-3.02% U-Dim8.
13. Per-basin bias outside U-Many (same 8-eval test, no floor with the readout): U-Str basin 0 reads -0.15 to -0.23 on ch, ch15 and cf rows (persistent in 2 of 7
    runs: cf seed 1, ch15); U-Dim8 |mean| ≤ 0.09 on all 7 runs; S_Uc: basin 3 -0.32 on head2 seed 0, 2-3 persistent basins on each livepool run, none on the other 9
    runs.

14. Toy copies of the live level route (u10, n = 1 each): zcm80 ends at 1.220 (S_Uw) and 2.585 (S_Uc) with T 0.46, lvl -2.55 / -10.58, pull_b -1.35 / -7.13; zcl80
    ends at 0.107 (S_Uw) and 0.430 (S_Uc, haze 9.06%) with lvl 0.00.
15. Lift removed (nolift, mean pull_b 0.00-0.01): S_Uc 0.156 / 0.176 (2 seeds) against mest 0.122 / 0.183; S_Ul cl 0.134 against mest 0.134; U-Str ch067 0.080 against
    mest 0.197 (seed 0) and 0.084 (seed 1).
16. MLE start against TB end, U-Base mest on cf rows (n = 1 per start except S_Uc): Gaussian 2.5 / 1.5 / 1.0 sigma kicks (start T 5.6 / 2.26 / 1.00) end at 0.019 /
    0.080 / 0.059; log-uniform starts S_Uc / S_Ucw / S_Ul (start T 0.45 / 0.61 / 0.40, start KL 3.66 / 2.29 / 9.81) end at 0.122-0.183 / 0.185 / 0.132-0.134. Haze at
    the end: 0.45% from the 2.5-sigma start, 1.55-2.00% from the 1.0-1.5-sigma starts, 1.60-2.87% from the log-uniform starts.
17. Ramp: 256 + 64 with a 500-step ramp ends at 0.018 / 0.019 and stays under the bar from 0.20M calls (2 seeds), against 0.27-0.33M with the 2000-step ramp and
    0.20-0.26M at 64 + 16 per step.

## Not covered

- Seeds: most harder-problem rows are n = 1; multi-seed rows (except S_Uw1) are TB seeds from one MLE start. No MLE-seed variation outside U-Base. Readout-on and
  readout-off runs on one seed are different streams.
- Floors: U-Str and U-Dim8 one run each, no per-basin readout; U-Many two streams 0.039 apart, and `floor_UMs` itself carries 2 persistent basins (basin 10 at
  -5.55). U-Base hot TB arms end below the U-Base floor.
- Basin shape: every basin is Gaussian; cw on round basins and ch at 1.0x are exact draws of p's basins, ch15 / ch067 the same shape at another temperature. No
  anharmonic basin.
- Knee vs level: the S_Uc knee arms change the level with the knee; no arm holds the level fixed while varying the fresh knee.
- Ramp vs batch: one shorter ramp (500 steps, u10, 256 + 64 only); no 64 + 16 arm with a shorter ramp.
- Start heat: start laws varied on U-Base only (Gaussian 1.0 / 1.5 / 2.5 sigma; log-uniform S_Uc, S_Ucw, S_Ul), one TB seed per start except S_Uc; the harder
  problems have one start each (two on U-Dim8).
- Calls exclude stored-row energies (2048 per problem; 1536 / 1024 on U-Sub), the ch Hessians and the start's search (about 0.6% of 0.33M at 256 per step, about 2% of 0.09M at 16 per
  step).
- No exploration term on U-Sub. One condition, no replay buffer, exact log p.
- Live-trainer routes: the live `unconditional_tb` level is a mean of fresh draws with per-row TB at knee 80 (nearest toy route zc: u1b at stored knee 10, u10 zcm80 / zcl80 at knee 80, U-Base only;
  the toy has no replay buffer and no backward branch beyond the stored rows); `mest` is not in the live code. The live crystal prior's stored-row reach against the
  thermal radius was measured separately on CPU (2026-12-02); it is not part of this battery beyond setting the cl / S_Ul radii.
- The 0.1% scoring threshold excludes U-Many basin 6, which reads +0.9 to +2.7 inside its core in every TB run.
- The persistence test treats the 8 evals as independent; positive autocorrelation would make the true SE larger than sd/√8 and the borderline flags (U-Str basin 0)
  less firm.

