# Day benchmark molecule set: small tier (frozen 2026-12-16)

Owner decisions, 16 Dec 2026: small tier only for now (heavy atoms <= 8, every generator including ours); a
semi-random set; each molecule flagged yes / no per generator for whether that generator trained on it.

- `small_random_set.csv` is the frozen list (sha256 in `small_random_set.sha256`), written by `select_small_random.py`
  from `day_census.csv`. Rerunning the script reproduces the hash.
- Rule: eligibility E1-E4 (not linear; 20-500 minima within 8 kJ/mol under both FIT+DMA and Delta-ML; no Day
  stereoisomer sibling; one landscape per molecule; not in the development set, which is the pilot six plus segcai and
  xerbeb). Then every eligible molecule unseen by the Clari line or OXtal (19), plus a seeded random draw of 19 from
  the 69 eligible molecules both trained on (seed 20261216).
- Trained-on flags are at molecule level: the refcode family in the generator's list, or a CSD-wide search for the same
  molecule under another family. The search ran twice (Day's aromatic SMILES, then kekulized SMILES; each form missed
  hits the other found) and the flags use the union (`unseen_molecule_check_union.csv`). 22 molecules returned no hit
  in either form; for those, "unseen" rests on family absence alone (in this set: pinxal).
- "Unseen" means never seen as a pure crystal of the molecule; small molecules also occur in multi-component crystals
  (imidazole in 554 Clari training entries).
- SALA and MolCrystalFlow publish no training list: "unknown". Ours: no Day skeleton is in its training pools.
- Census scripts run in the order build_census, census_post, check_unseen, check_unseen_kekule, census_final, and read
  local data (Day's deposits on D:, the generators' lists under external_generators). The proposal behind this set is
  `docs/design/day_bench_molecule_set.md`; the run scripts are `eval/day_bench/generators/runs_small/`.
