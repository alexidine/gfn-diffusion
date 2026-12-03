# Exp-6 (tuned_v2) search recall of Day landscape basins (2026-12-03)

*Battery record. Closed 2026-12-03. Code: GFN `eval/exp6_calibration/recall_day.py` at `43a4d94a`, launch file at
`6d9340cc`; MXtalTools as checked out on Torch at run time (not recorded). Parameters
`energies/exp6_params/tuned_v2.json`. Not a finding.*

## Design

**Question.** Does a random-start exp-6 search under tuned_v2 (`exp6-calibration-2026-12-02.md`) reach the exp-6 basins
that the Day et al. FIT+DMA landscape structures relax into, and how many starts per space group does it take?

**Molecules.** The 20 Day molecules of `eval/exp6_calibration/mace_day_check.py` (none in the exp-6 fit): debfoi keqsoq
vanlax ocydeo tifxov magxav txctdd waptow spirdo ruhtev backey hermib eqixei ticjeu fafkom gilxad pigwek caxpun cpflur
izalom.

**Reference.** Per molecule, the 200 lowest Day structures within 20 kJ/mol of the FIT+DMA lowest, in the 26 Day space
groups, ingested on one shared rigid molecule; structures whose rebuild moves an atom by more than 0.1 Å are dropped
(186–200 of 200 kept per molecule). Each is relaxed under tuned_v2 exp-6.

**Search.** 2,000 random starts per (molecule, space group) under tuned_v2 exp-6, CPU, 358 groups (1,908–2,000 starts
reached a minimum per group). Torch cluster job 25461840 and resubmits after out-of-memory kills (completed groups
reused; `configs/exp6recall_dec02/recall.sbatch`).

**Readout.** Reference relaxations and search minima of a group are labelled into basins by symmetry-aware FD (no group
fell back to plain FD). A reference basin is one at least one Day structure relaxed into, within 10 kJ/mol of the
molecule's lowest exp-6 minimum; it is found within n starts if a search start with index < n reached it.

## Data

`D:/crystal_datasets/exp6_recall_day_dec02/recall_out/` (`<stem>_recall.json` per molecule, `summary_20.txt`). Inputs
and all minima on Torch under `/scratch/mk8347/data/crystal_datasets/exp6_recall_day_dec02/`.

## Measurements

*Table 1. Share of reference basins found within n random starts per space group, by exp-6 energy above the molecule's
lowest minimum. 20 molecules, 358 space groups, one search per group.*

| band (kJ/mol) | reference basins | 10 | 30 | 100 | 300 | 1,000 | 2,000 |
|---|---|---|---|---|---|---|---|
| 0–2 | 154 | 10% | 19% | 36% | 58% | 75% | 77% |
| 2–5 | 877 | 9% | 16% | 35% | 54% | 70% | 77% |
| 5–10 | 1,674 | 5% | 13% | 27% | 47% | 65% | 74% |
| all | 2,705 | 6% | 14% | 30% | 50% | 67% | 75% |

*Table 2. Recall at 2,000 starts in the most populated space groups (reference basins within 10 kJ/mol, 20 molecules).*

| space group | reference basins | found |
|---|---|---|
| P2_1/c (14) | 1,058 | 66% |
| C2/c (15) | 379 | 81% |
| Pbca (61) | 207 | 86% |
| P2_12_12_1 (19) | 159 | 52% |
| P-1 (2) | 152 | 91% |
| Pna2_1 (33) | 140 | 93% |
| P2_1 (4) | 92 | 49% |

*Table 3. Missed reference basins that have a search-only basin in the same group within 0.01 kJ/mol, against a null
with the search energies offset by 0.05 kJ/mol. Sohncke groups: 1, 4, 5, 18, 19, 20, 76, 96, 145, 154, 169.*

| groups | reference basins | missed | with a twin | with a twin, offset null | recall | recall adding twins above null |
|---|---|---|---|---|---|---|
| Sohncke | 352 | 148 | 108 | 12 | 58% | ≈ 85% |
| other | 2,353 | 528 | 191 | 134 | 78% | ≈ 80% |

Lowest reference basin of the molecule found: 17 of 20. The three misses: ocydeo (P2_1) and izalom (P2_12_12_1) each
have a search-only basin within 0.001 kJ/mol of the missed one in the same group; hermib's missed P2_1/c lowest is
0.19 kJ/mol below the lowest basin the search reached.

In-window basins the search reached that no Day structure relaxed into: 11,870.

## Trends

- Recall rises with starts across the whole range; between 1,000 and 2,000 starts it gains 2 points in 0–2 kJ/mol and
  7–9 points in 2–10 kJ/mol.
- The lowest recall is in P2_1/c, the group with the most reference basins, and in the Sohncke groups P2_1 and
  P2_12_12_1.
- In Sohncke groups, missed basins have a same-energy search-only basin about nine times as often as the offset null;
  in other groups about 1.4 times.

## Not covered

- The basin labels do not merge enantiomorphic (mirror) structures, so a structure and its mirror image count as
  separate basins in Sohncke groups. Table 3's twin count is an energy-coincidence proxy, not a structural check.
- The search-only basin count is inflated by the 200-structure cap on the reference and by mirror twins; whether those
  basins are minima under MACE-CSP is not measured.
- Recall is measured under exp-6 only. Under MACE-CSP it would be bounded by the round-trip keep rate (94.9% of MACE-CSP
  minima within 10 kJ/mol, `exp6-calibration-2026-12-02.md`); not measured here.
- One search per group; no repeat seeds. Rigid molecules, Z' = 1.
