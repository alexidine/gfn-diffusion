# Exp-6 fitted to MACE-CSP as a generation energy (2026-12-02)

*Battery record. Closed 2026-12-02. Code at commit `7748d15d` (GFN), `05d02172` (MXtalTools). Not a finding.*

## Design

**Question.** Can 22 exp-6 numbers (Buckingham A, B, C for types C, HC, HN, HO, N, O, F under FIT typing and
combining rules, plus one scale on MMFF charges) be fitted to MACE-CSP-25.2 L + D3(BJ) so that exp-6 relative crystal
energies, cell gradients, minima and densities follow MACE-CSP? Protocol: `docs/design/exp6_calibration_plan.md`.

**Reference.** MACE-CSP-25.2 large + D3(BJ, PBE). Checked against the Day et al. DFT-corrected landscapes on 20
molecules (`eval/exp6_calibration/mace_day_check.py`): median within-molecule RMS 0.86 kJ/mol against 1.19 for the
paper's FIT + DMA force field; Spearman rho 0.76 against 0.68; the DFT-lowest structure is in MACE-CSP's top 3 for 15 of
20; one outlier molecule (txctdd, 24.7 kJ/mol). Outputs in `D:/crystal_datasets/mace_csp_defence_nov30/`.

**Molecules.** 208 Day-set molecules split once: 104 fit (88 fit + 16 validation inside `fit.py`) and 104 held out.
Each molecule has one of the 26 Day space groups (1, 2, 4, 5, 7, 9, 13, 14, 15, 18, 19, 20, 29, 33, 43, 56, 60, 61, 76,
86, 88, 96, 145, 148, 154, 169), four molecules per group.

**Data per molecule.** An exp-6 (published FIT) search of 40 starts; MACE-CSP relaxation of every exp-6 minimum within
10 kJ/mol of the lowest; frames = farthest-point picks under FD (30 within 80 kJ/mol, 30 within 20 kJ/mol) plus the exp-6
and MACE-CSP minima; MACE-CSP energy and cell gradient on every frame.

**Arms.**
- **FIT**: published FIT exp-6 + MMFF charges, unscaled.
- **tuned (v1)**: fit to energies and gradients within each molecule (weight max(exp(−ΔE/10 kJ/mol), 0.1)); run
  2026-12-01 on cluster jobs 25225491-3.
- **tuned_v2**: as v1 plus a term asking for zero cell gradient at MACE-CSP's minima (`--w_min 5`); step selected on
  validation energy below 10 kJ/mol plus gradient at those minima. Cluster jobs 25430903 (data redo), 25430904 (fit),
  25430906 (evaluation).

**Evaluation.**
1. Baseline errors on the held-out molecules' frames.
2. Round trip: each distinct MACE-CSP minimum within 10 kJ/mol of its molecule's lowest is relaxed under exp-6, then
   relaxed back under MACE-CSP. Kept = back in the same basin (symmetry-aware FD < 0.05 Å; identity-only FD for 3
   molecules over the 20,000-automorphism cap).
3. Known crystals: 50 experimental CSD Z' = 1 structures of Day-set molecules, none in the fit. Each is relaxed under
   each energy from experiment, and the MACE-CSP-relaxed structure is round-tripped through exp-6.

**Departures between v1 and v2.**
- MXtalTools `05d02172`: before it, MACE-CSP polishes in tetragonal, trigonal and hexagonal cells drifted to a ≠ b,
  failed the box test and stored no minimum. In v1, 23 of 32 fit and 21 of 32 held-out high-symmetry molecules had no
  MACE-CSP minima, and 24 held-out molecules (21 of these, plus 3 over the automorphism cap) were left out of the round trip. v2 redid
  those 44 molecules' relaxations, frames and labels.
- Exp-6 polish tolerance went from 1e-3 to 1e-2 kT. Under 1e-3, exp-6 relaxations stopped at real minima with Newton
  decrements of 1e-3 to 8e-3 kT and were discarded. In v1, 9 (FIT) and 3 (tuned) of the 50 exp-6 relaxations from experiment stored no minimum.

## Data

- v2: `D:/crystal_datasets/cluster_pull_dec02/exp6cal_v2/`. Contents: `tuned_v2.json`, `eval_baseline.json`,
  `eval_panel_energies.pt`, `eval_parts_v2/`, `eval_roundtrip_v2.json`, `known/eval_known_v2.json`,
  `volcheck/volume_check.json`, `fig_parity.png`. Logs are in `D:/crystal_datasets/cluster_pull_dec02/exp6cal_v2_logs/`.
- v1: `D:/crystal_datasets/cluster_pull_dec02/exp6cal/`.
- Local refits on v1 data: `D:/crystal_datasets/exp6cal_refit_dec02/`.
- Everything is on Torch under `/scratch/mk8347/data/crystal_datasets/exp6_calibration_nov30/`. This includes the set-aside
  empty relaxations in `superseded_empty_relax/`.

## Measurements

*Table 1. Exp-6 against MACE-CSP on the held-out molecules' frames. Energies are relative within each molecule, in kJ/mol.
Each cell is the median over 104 molecules of 39-107 frames each. v2 frames include the MACE-CSP minima of the 44 redone
molecules (8,365 frames against 8,265 in v1), so compare each fit with the FIT row on its own frames.*

| frames | parameters | energy RMS, frames within 10 kJ/mol (kJ/mol) | energy RMS, all frames (kJ/mol) | median gradient cosine |
|---|---|---|---|---|
| v1 | FIT | 4.76 | 5.75 | 0.54 |
| v1 | tuned (v1) | 2.25 | 3.56 | 0.78 |
| v2 | FIT | 4.96 | 5.87 | 0.54 |
| v2 | tuned_v2 | 2.41 | 3.68 | 0.84 |

The tuned_v2 fit selected step 400 of 1,500. At that step, on the 16 validation molecules, the energy RMS within 10 kJ/mol
was 2.59 kJ/mol and pair order within a molecule was right for 85.8% of 5,733 pairs. The hydroxyl-H type (HO) was held at
its previous values roughly every 120 steps throughout, because a step would have taken a pair's wall or well.

*Table 2. Round trip of MACE-CSP minima within 10 kJ/mol of each molecule's lowest, on the held-out molecules. v2 covers
all 104 molecules (492 minima, 26 space groups). v1 covered the 80 molecules that had MACE-CSP minima (384 minima). A
difference of 5 minima is about 1%.*

| run | parameters | minima | kept | lost | lost in a relaxation | molecules whose lowest minimum was kept |
|---|---|---|---|---|---|---|
| v1 | FIT | 384 | 312 | – | – | 56 / 80 |
| v1 | tuned (v1) | 384 | 330 | – | – | 68 / 80 |
| v2 | FIT | 492 | 472 (95.9%) | 17 | 3 | 98 / 104 |
| v2 | tuned_v2 | 492 | 467 (94.9%) | 25 | 0 | 102 / 104 |

*Table 3. v2 round-trip minima kept, by MACE-CSP energy above the molecule's lowest minimum (104 molecules).*

| band (kJ/mol) | minima | FIT kept | tuned_v2 kept |
|---|---|---|---|
| 0–2 | 164 | 157 | 159 |
| 2–5 | 107 | 102 | 102 |
| 5–10 | 221 | 213 | 206 |
| high-symmetry groups (76, 86, 88, 96, 145, 148, 154, 169), all bands | 95 | 92 | 91 |

The held-out molecules whose lowest minimum was not kept were panel002 (P2_1) and panel077 (P6_1) under tuned_v2. Under
FIT they were those two plus panel015, panel021, panel033 and panel095.

*Table 4. Known crystals (50 experimental CSD structures, 11 space groups: P2_1/c 25, the rest P1, P-1, P2_1, Pc, Cc, C2/c,
P2_12_12_1, Pca2_1, Pna2_1 and Pbca). Cell volume change on relaxing from experiment (%), and round trip of the MACE-CSP-relaxed
structure.*

| run | energy | relaxed | median signed ΔV vs experiment (%) | IQR (%) | ΔV < −5% | ΔV > +5% | round trip kept |
|---|---|---|---|---|---|---|---|
| shared | MACE-CSP | 50 | −1.9 | −3.5..−0.8 | 3 | 0 | – |
| v1 | FIT | 41 | +3.5 | +1.0..+4.6 | 0 | 9 | 42 / 50 |
| v1 | tuned (v1) | 47 | −5.6 | −7.9..−3.7 | 29 | 0 | 44 / 50 |
| v2 | FIT | 50 | +3.5 | +1.0..+4.5 | 0 | 10 | 49 / 50 |
| v2 | tuned_v2 | 50 | −3.6 | −5.8..−2.1 | 20 | 0 | 48 / 50 |

Lost in v2: kc_warpow (P2_1/c) under both FIT and tuned_v2, and kc_lergog (P2_1/c) under tuned_v2.

*Table 5. Cell volume of the exp-6 minimum reached from MACE-CSP's relaxed known crystal, relative to MACE-CSP's cell (%)
(`eval/exp6_calibration/volume_check.py`). The local refits used v1 data and selected step 1,100.*

| parameters | relaxed | median ΔV vs MACE-CSP (%) | IQR (%) | \|ΔV\| > 3% |
|---|---|---|---|---|
| FIT (v1 runs) | 43 | +5.5 | +4.5..+6.7 | 39 |
| tuned (v1) | 45 | −3.8 | −5.1..−2.8 | 31 |
| local refit, min-gradient weight 1 | 47 | −1.8 | −2.6..−0.8 | 11 |
| local refit, min-gradient weight 5 | 48 | −1.2 | −1.8..−0.1 | 8 |
| FIT (v2 runs) | 50 | +5.5 | +4.3..+6.4 | 43 |
| tuned_v2 | 50 | −1.8 | −2.8..−0.6 | 12 |

Figure: `D:/crystal_datasets/cluster_pull_dec02/exp6cal_v2/fig_parity.png`. It shows held-out parity of FIT and tuned_v2,
0–40 and 0–10 kJ/mol.

## Trends

- Across the four fitted sets, the min-gradient term moved the exp-6 cell volume from −3.8% to −1.2…−1.8% of MACE-CSP's.
  Energy RMS within 10 kJ/mol changed by under 0.2 kJ/mol (v1 to v2: 2.25 to 2.41 on different frames).
- tuned_v2 against FIT on the same v2 runs:
  - energy RMS halved and gradient cosine rose from 0.54 to 0.84;
  - lowest minimum kept rose from 98 to 102 of 104;
  - minima kept fell from 472 to 467, all of the difference in the 5–10 kJ/mol band;
  - known-crystal round trip fell from 49 to 48 of 50.
- From v1 to v2, the evaluation fixes changed FIT's known-crystal round trip from 42 to 49 of 50. They also changed the
  number of exp-6 relaxations stored from experiment from 41 to 50.
- Relaxed from experiment, FIT expands cells (+3.5%), MACE-CSP contracts them (−1.9%), and tuned_v2 contracts them
  further (−3.6%).

## Not covered

- Round trip starts at MACE-CSP minima. It does not measure whether an exp-6 search finds them (search recall).
- The known crystals cover 11 space groups, none of them tetragonal, trigonal or hexagonal. High-symmetry groups are covered only by
  the held-out round trip (95 minima).
- One fit seed; no repeat fits. Exp-6 is rigid-molecule and Z' = 1 only.
- No owner-agreed pass rule was fixed before the run.
- MACE-CSP's own errors are characterised only on the 20 Day molecules and against UMA-m
  (`mace-csp-transfer-2026-11-23.md`).
