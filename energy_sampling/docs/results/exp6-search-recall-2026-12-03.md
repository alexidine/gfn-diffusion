# Exp-6 (tuned_v2) search recall of Day landscape basins (2026-12-03)

*Battery record. Closed 2026-12-03. Code: GFN `eval/exp6_calibration/recall_day.py` at `43a4d94a` (search, cluster readout) and
`3feb2d76` (mirror merge), launch file at `6d9340cc`; MXtalTools as checked out on Torch at run time (not recorded). Parameters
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
fell back to plain FD). In the Sohncke groups whose operations are unchanged by inversion (1, 4, 5, 18, 19, 20) a
crystal and its mirror image (every atom inverted through the origin; same group and setting, same energy) are one
basin (`recall_day.mirror_labels`). In the other Sohncke groups of the set (76, 96, 145, 154, 169) the mirror image lies
in the enantiomorphic group, which is not searched; in the non-Sohncke groups it is the same crystal. A reference basin
is one at least one Day structure relaxed into, within 10 kJ/mol of the molecule's lowest exp-6 minimum; it is found
within n starts if a search start with index < n reached it.

The cluster readouts did not merge mirror images. The 78 merged groups were relabelled locally at `3feb2d76`; for each
of the 73 with in-window basins the unmerged labels reproduced the cluster readout exactly (energies to 1e-4 kJ/mol,
reference flags and first starts) before the merged labels were written.

## Data

- Merged readouts: `D:/crystal_datasets/exp6_recall_day_dec02/recall_mirror/` (`<stem>_recall.json`,
  `summary_20_mirror.txt`; per-group relabels in `parts/`).
- Cluster readouts without the merge: `D:/crystal_datasets/exp6_recall_day_dec02/recall_out/`.
- Minima of the merged groups: `D:/crystal_datasets/exp6_recall_day_dec02/sohncke_pull/`. All inputs and minima on
  Torch under `/scratch/mk8347/data/crystal_datasets/exp6_recall_day_dec02/`.

## Measurements

*Table 1. Share of reference basins found within n random starts per space group, by exp-6 energy above the molecule's
lowest minimum, mirror images merged. 20 molecules, 358 space groups, one search per group.*

| band (kJ/mol) | reference basins | 10 | 30 | 100 | 300 | 1,000 | 2,000 |
|---|---|---|---|---|---|---|---|
| 0–2 | 154 | 14% | 24% | 42% | 63% | 80% | 82% |
| 2–5 | 877 | 10% | 18% | 38% | 57% | 73% | 80% |
| 5–10 | 1,672 | 6% | 15% | 30% | 51% | 70% | 79% |
| all | 2,703 | 8% | 16% | 33% | 54% | 71% | 79% |

Without the merge, the same readouts give 75% overall at 2,000 starts (77%, 77%, 74% by band; 2,705 reference basins).

*Table 2. Recall at 2,000 starts by space group, mirror images merged (reference basins within 10 kJ/mol, 20 molecules;
groups with at least 40 reference basins). The unmerged column is the cluster readout.*

| space group | reference basins | found | found, unmerged |
|---|---|---|---|
| P2_1/c (14) | 1,058 | 66% | 66% |
| C2/c (15) | 379 | 81% | 81% |
| Pbca (61) | 207 | 86% | 86% |
| P2_12_12_1 (19) | 159 | 92% | 52% |
| P-1 (2) | 152 | 91% | 91% |
| Pna2_1 (33) | 140 | 93% | 93% |
| P2_1 (4) | 91 | 95% | 49% |
| Pca2_1 (29) | 69 | 94% | 94% |
| Pc (7) | 63 | 87% | 87% |
| Fdd2 (43), P2/c (13), C2 (5), Cc (9), Pbcn (60) | 44–61 each | 84–92% | 73–92% |

*Table 3. Missed reference basins with a search-only basin in the same group within 0.01 kJ/mol, against a null with the
search energies offset by 0.05 kJ/mol (mirror images merged).*

| groups | reference basins | missed | with a twin | with a twin, offset null |
|---|---|---|---|---|
| Sohncke | 350 | 30 | 9 | 3 |
| other | 2,353 | 528 | 191 | 134 |

Before the merge the Sohncke row was 352 / 148 / 108 / 12.

Lowest reference basin of the molecule found: 19 of 20. The miss is hermib: its P2_1/c lowest is 0.19 kJ/mol below the
lowest basin the search reached.

In-window basins the search reached that no Day structure relaxed into: 11,082 (11,870 without the merge).

## Trends

- Recall rises with starts across the whole range; between 1,000 and 2,000 starts it gains 2 points in 0–2 kJ/mol and
  7–9 points in 2–10 kJ/mol.
- With mirror images merged, recall in P2_1 and P2_12_12_1 (92–95%) is at or above the non-Sohncke groups; P2_1/c, the
  group with the most reference basins, is the lowest (66%) and holds 364 of the 558 missed basins.
- In ocydeo's P2_1 group the search reached all 15 in-window reference basins only as their mirror images.
- After the merge, missed basins in non-Sohncke groups still have a same-energy search-only basin 1.4 times as often as
  the offset null (191 against 134).

## Not covered

- The search-only basin count is inflated by the 200-structure cap on the reference; whether those basins are minima
  under MACE-CSP is not measured.
- Table 3's other-groups excess (about 57 basins) is an energy-coincidence proxy; whether those pairs are one structure
  split by the FD cut is not checked.
- Recall is measured under exp-6 only. Under MACE-CSP it would be bounded by the round-trip keep rate (94.9% of MACE-CSP
  minima within 10 kJ/mol, `exp6-calibration-2026-12-02.md`); not measured here.
- One search per group; no repeat seeds. Rigid molecules, Z' = 1.
