Status: PROPOSAL, not adopted, not frozen (16 Dec 2026). Built by a design workflow (census, field precedent, power; three designs; adversarial critique; synthesis). Inputs and selection scripts live in the gitignored folder `artifacts/generator_scouting_oct19/panel_design_dec16/`; a freeze must move `select_combined.py`, `day_census.csv` and `combined_set.csv` into the repository in one dated commit. Observations here carry no authority over code.

# Day benchmark molecule set: recommended design (proposal, 16 Dec; not frozen)

## Topline
1. **Set.** The test set is 60 molecules picked by a fixed script from Day's 1,017 landscapes. It takes every eligible molecule that a generator's training list missed, and adds one seen molecule of matched difficulty for each. The six pilot molecules move to a separate development set.
2. **Strata.**
   - Tier S (8 or fewer heavy atoms, every generator including ours): 19 unseen + 19 matched seen = 38.
   - Tier L (9 or more heavy atoms, other generators only): 11 unseen by both Clari and OXtal + 11 matched = 22.
   - Development set D1: 8 molecules, scored but never tested.
3. **What it resolves that six molecules cannot.** On S, a gap of about 4–6 reach points between ours and a close competitor, after Holm (six molecules: about 14–18). Also a drop of about 6–7 points in a data-trained generator's advantage on molecules it never saw (S and L pooled), which six all-seen molecules cannot test at all.
4. **Compute.** S needs about 225 CPU-h + 67 GPU-h. L needs about 185–245 CPU-h + 58–77 GPU-h (inferred). Packora-L and SALA are about 89% of the GPU hours; without them S needs about 7 GPU-h.
5. **Ready for Monday 21 Dec 08:00 ET:**
   - the frozen rules, set and analysis plan, with the repaired leak census, power table and cost table;
   - pilot results relabelled as development;
   - an S leaderboard for the CPU generators (Clari-M, Clari-H, PackFlow, random search) on all 38, if CPU work starts Thursday morning;
   - ours and CrystAF on S as well, if the owner lends the GPU for about 1 h.

## Definitions
1. **FIT+DMA / Delta-ML.** Day's two published energies for each landscape.
2. **exp-6.** Our tuned_v2 potential. Every draw is relaxed under it, and our model trained on it.
3. **Window.** Day minima within 8 kJ/mol of the lowest under both FIT+DMA and Delta-ML, used as the selection proxy for the mode count. It was checked on 6 molecules, within 5%. When Delta-ML is missing it falls back to FIT+DMA.
4. **Mode.** A complete-linkage cluster of relaxed structures at the COMPACK-calibrated RDF tolerance.
5. **Reach.** Share of a molecule's window modes found by 500 relaxed draws, in percent. The panel figure is the mean over molecules. Differences are in reach points.
6. **All-group view.** Reach over all of Day's space groups. This is the headline.
7. **Four-group view.** Reach restricted to P-1, P2_1/c, P2_1 2_1 2_1 and Pbca, the groups ours draws in. This is development only.
8. **Share.** Fraction of a molecule's window lying in those four groups. Ours cannot exceed it; by inference, its all-group reach is about 0.6 × share.
9. **Clari line.** Clari-M, Clari-H, Packora-L and CrystAF-UMA, all trained on Clari's split. CrystAF's use of the split is inferred.
10. **Seen / unseen.** A generator saw a molecule if the molecule's 6-letter refcode family is in its training list, or if a CSD-wide same-molecule search finds it there under another family. This is judged at molecule level.
11. **U / M.** U = unseen stratum. M = matched seen stratum: an optimal 1:1 assignment of each U molecule to a molecule seen by both Clari and OXtal. It matches on standardised heavy atoms, log10 window size and share.
12. **R (reserve).** A second-round match in frozen order. It is used only by the extension rule (Tests, item 7).
13. **Control.** A sampler that trained on no Day molecule: ours (tier S only) or random search.
14. **d(m).** Reach of a generator minus reach of the control on molecule m.
15. **Leak contrast.** Mean d over the generator's seen molecules minus mean d over its unseen molecules.
16. **Holm.** Step-down correction for multiple comparisons within a declared family.
17. **Exact sign-flip test.** A permutation test over molecules on the paired differences.
18. **TOST.** Two one-sided tests for equivalence within a stated margin.

## Strata, rules and molecules
1. **Frame.** Every census row with a heavy-atom count (1,016; lovwoi has none).
2. **Eligibility.** The rules use only Day's data and the public training lists, never a generator's output.
   - E1: heavy atoms not all on one line. Drops sacbaa (CO2).
   - E2: window of 20–500 minima. 20 keeps reach in steps of 5 points or finer; 500 is the draw budget.
   - E3: no Day stereoisomer sibling. Every generator gets stereo-free input.
   - E3b: one landscape per molecule. Day holds duplicate landscapes of the same molecule (e.g. backey/pyrazi, kuvcip/prmdin); keep the alphabetically first.
   - E4: not in development set D1.
   - Low Delta-ML coverage is flagged, not excluded.
3. **Tier S U.** Every eligible molecule unseen by the Clari line, by OXtal, or by both.
4. **Tier L U.** Every eligible molecule unseen by both. Restricting to "both" is what keeps L near the owner's "~22".
5. **M.** One matched seen molecule per U molecule, same tier.
6. **Output.** Script select_combined.py produces combined_set.csv (sha256 ebb5e494…42f1), combined_reserve.csv and combined_excluded_unseen.csv. Nothing was edited by hand.

**Table 1. Test set and development set, by tier and stratum.** Source: combined_set.csv from day_census.csv. Pairs are written unseen→matched seen, with the match distance in SD units in brackets. Leak labels are at molecule level. Compare U against M within a tier.

| tier / stratum | molecules (count) | leak breakdown (count) | molecules (unseen→matched seen [distance, SD units]) |
|---|---|---|---|
| S, U + M | 19 + 19 | U: unseen by both 5, by Clari only 10, by OXtal only 4 | **unseen by both:** benzen→nikvuz [0.74], imazol→efumau [0.49], pahyon→oxazdo [0.21], uracil→hipxuz [0.27], xuldud→gesnib [0.35]. **Clari only:** bnzqui→cubane [0.35], cimnuh→sucanh [0.85], civxio→dufbov [0.98], cukciu→vacceh [0.39], cychex→cilwup [0.64], cyhexo→jedvet [0.43], ethlen→kemzil [0.28], facfaq→nehqau [0.48], furane→tetzol [0.47], zzzsae→tetdam [0.05]. **OXtal only:** jonsio→tfmeth [1.52], meoxal→mleica [0.76], pinxal→vobjeb [0.78], trizin→backey [0.35] |
| L, U + M | 11 + 11 | U: all unseen by both | admntb→ritnoy [0.32], boqqut→phalim [0.09], capryl→gocwea [0.19], dezduh→hdpdxz [0.26], fadxoa→cydeco [0.33], golhib→kukteq [0.12], huryuq→semmee [0.14], ihepug→pobxai [0.09], leczol→homquv [0.21], obequj→riqhii [0.15], qibcek→tmenbz [0.00] |
| S, reserve R (frozen order) | 19 | all seen by both | fajgus, glutim, yapmei, dikete, tekqab, reqqua, zasguy, koxriy, pyrdno, tetraz, hegsuk, tifxov, nuttif, kuvcip, itobau, satcul, trazol, ruvqii, fepnap |
| D1, development (not test) | 8 | all seen by both | dihixl, dunven, fowbau, lijfug, mexcup, xdhurc, segcai, xerbeb |
| D2, development for when ours reaches L | 6 | all seen by both | quhfuw, yitwoq, phthao, wudjua, mayxep, yigteo |

**Table 2. Balance of the strata.** Source: select_combined.log. Equal medians and means between U and M within a tier show that the matching worked.

| tier / stratum | molecules (count) | median heavy atoms (count) | median window (minima) | mean share in our 4 groups (fraction) | unseen by PackFlow (count) | estimated exp-6 reference cost (CPU h) |
|---|---|---|---|---|---|---|
| S U | 19 | 6 | 210 | 0.321 | 15 | 2.1 |
| S M | 19 | 6 | 221 | 0.320 | 7 | 1.9 |
| L U | 11 | 11 | 159 | 0.541 | 6 | 1.3 |
| L M | 11 | 11 | 151 | 0.548 | 3 | 1.7 |
| D1 (pilot six only) | 6 | 7–8 | 39–216 | 0.63 | 2 | done |

7. **Flags on named molecules:**
   - Weakest matches:
     - jonsio→tfmeth (1.52 SD; tfmeth has no Delta-ML coverage and an experimental rank of 288);
     - civxio→dufbov (0.98).
   - jonsio has share 0.078, so ours is capped at about 8% all-group reach on it.
   - Low Delta-ML coverage (below 0.75), so the window rests mostly on FIT+DMA: capryl, huryuq, ihepug, qibcek, gocwea, tfmeth.
   - qibcek's experimental form was not matched by Day, so it counts for landscape endpoints only.
   - imazol already has an exp-6 reference and a random-search run (15 Dec). Declared; no other generator has run on any test molecule.
   - 11 of the 19 S U molecules are in the CCDC Teaching Subset, on which Clari tuned its candidate budget.
   - 26 unseen molecules fail eligibility and are listed in combined_excluded_unseen.csv. Of those unseen by both: sacbaa (linear); hobbop and povzuw (windows over 500); cumjoj (stereo sibling); wexrey, gacgau, qopyok, qibcio, rohbul, udaliv and umimio (windows under 20).

## Endpoints and tests
The molecule is the unit of inference. Every sampler gets 500 draws and one seed. Everything below is frozen in an analysis plan before any new run.

1. **Primary.** All-group reach after exp-6 relaxation, per tier, never pooled across tiers.
2. **Tier S confirmatory families.** Each comparison uses a paired t-interval plus an exact sign-flip test, with Holm within its family.
   - F1 (close comparators): ours against Clari-H, Clari-M, CrystAF-UMA and PackFlow; OXtal joins once it can be scored.
   - F2 (gaps already 16–25 points): ours against random search, SALA, MolCrystalFlow and Packora-L.
   - Declared in advance: a ±3-point tie band, and TOST at ±5 points for ours against Clari-H.
   - No bootstrap: it undercovers at these sizes (92% at 20 molecules).
3. **Tier L.** A leaderboard with t-intervals. Each generator is compared with Clari-H and with random search, Holm within the tier.
4. **Leak contrast.** Holm over the 6 generators that have a list: Clari-M, Clari-H, Packora-L, CrystAF, PackFlow and OXtal.
   - The test is paired within matched pairs, with Welch plus a stratum-label permutation as a check.
   - The S control is ours, and random search as a second control. S and L are pooled, declared in advance, with random search as the common control.
   - Each generator is split by its own list:
     - Clari line: S 15 unseen / 23 seen; L 11 / 11.
     - OXtal: S 9 / 29; L 11 / 11.
     - PackFlow: S 22 / 16; L 9 / 13.
5. **Unseen-only head-to-head.** Ours against each generator that has a list, only on the S molecules that generator did not see (Clari line 15, OXtal 9, PackFlow 22). Reported as intervals, not a ranking.
6. **Experimental recovery (secondary).**
   - COMPACK 20/20 after relaxation.
   - The published criterion on raw draws, COMPACK 8/15 with RMSD15 < 2 Å, at k = 30 and k = 500.
   - Applies to all 38 S molecules and 21 of the 22 L molecules (qibcek is out). Reported seen against unseen per generator, since memorisation should show here first.
7. **Blinded extension rule.** After S is complete, if the pooled SD of the F1 paired differences exceeds 7.5 points, add reserve R molecules in the frozen order. The rule uses the SD only, never a mean.
8. **Endpoints that do not use exp-6 (owner decision 8):**
   - raw-draw coverage of Day's FIT+DMA window minima at 1×, 2× and 4× the tolerance;
   - raw-draw recovery (item 6);
   - an exp-6 agreement covariate per molecule (survival of Day's minima under exp-6, Spearman rank against FIT+DMA), with ours-minus-others plotted against it;
   - MACE-CSP relaxation of the same frozen draws, after the protocol is final.
   - Rule: a claim about ours stands only if its sign agrees between exp-6 reach and at least one exp-6-free endpoint.
9. **Robustness, declared now:**
   - tolerance ×1.25 and ×1.5;
   - Boltzmann-weighted reach at 300 K;
   - excluded unseen molecules added back;
   - CASP-style per-molecule rank aggregate;
   - without bnzqui and uracil, which sit in exp-6's calibration evaluation folder;
   - exp-6 gross failures (fewer than 20% of Day's minima surviving, or more than 8% cell contraction) reported as a flag, not an exclusion.
10. **Failures.** Failed or unextractable outputs count as misses, and failure rates are reported separately. OXtal extractor failures get their own row, charged to our extractor.

**Table 3. Smallest gap detectable at 80% power, two-sided.** Exact noncentral t. The SD of the paired difference is 5.7 points on the pilot. 7.5–10 points is the central case for S, because share varies about 1.6× more across molecules than in the pilot (SD 0.12–0.13 against 0.08). Compare the 6-molecule rows with the 38-molecule rows.

| test | molecules (count) | detectable gap at SD 7.5 (reach points) | detectable gap at SD 10 (reach points) | α |
|---|---|---|---|---|
| ours vs X, paired (pilot today) | 6 | 15.0 | 20.1 | 0.0125 (Holm over 4) |
| ours vs X, paired, tier S | 38 | 4.2 | 5.7 | 0.0125 (Holm over 4) |
| leak contrast, Clari line, S only | 15 + 23 | 9.1 | 12.1 | 0.0083 (Holm over 6) |
| leak contrast, Clari line, S + L | 26 + 34 | 7.0 | 9.4 | 0.0083 |
| leak contrast, OXtal, S + L | 20 + 40 | 7.4 | 9.8 | 0.0083 |

A 5-point memorisation effect is not resolvable. The write-up must say "drops of 7–10 points or more would have been detected", never "no leakage".

## Development track for our model
1. D1 (8 molecules) is where ours is tuned and compared run to run. The primary readout there is the four-group view, with the all-group view beside it. The other generators' draws already exist for the pilot six; segcai and xerbeb need a one-off baseline (about 8 CPU-h + 3.5 GPU-h, optional).
2. Checkpoint choices, knob tuning and protocol changes are judged on D1 only. The checkpoint that enters S (long_f30) is frozen with its hash before S is scored.
3. A later checkpoint enters as a new dated row, with its selection history.
4. S is scored only at declared milestones (Monday, then each model release), and every look is logged.
5. The four-group view on S is reported as development and is never tested.
6. Ours enters L on a date declared in advance, on all 22 molecules; D2 becomes its development set then. Before that, D2 runs are probes that never reach a leaderboard.
7. Check owed before S: whether long_f30 has the frame-rule fix for planar and symmetric molecules. S contains benzene, ethylene, triazine and cubane.

## Leakage handling per generator

**Table 4. Training exposure on the test set by generator.** Counts are test molecules, at molecule level (unseen / seen). "Status" says how well the list is known.

| generator | training list | S unseen / seen (count) | L unseen / seen (count) | status |
|---|---|---|---|---|
| Clari-M, Clari-H, Packora-L | csd_clari.csv (CSD to 1 May 2025, minus held-out families) | 15 / 23 | 11 / 11 | family flags verified against the raw list; CSD-wide re-check owed for 30 molecules |
| CrystAF-UMA | assumed the Clari split | 15 / 23 | 11 / 11 | inferred, not checked |
| OXtal | oxtal_train_ccdc_ids.txt | 9 / 29 | 11 / 11 | verified; antcen is seen through other families (not in the set) |
| PackFlow | repo data/refcodes lists | 22 / 16 | 9 / 13 | probable: the released checkpoints used earlier lists |
| SALA, MolCrystalFlow | no public list | unknown | unknown | reported as "leak status unknown", never stratified or pooled with the list-known generators |
| ours | pool8 train | 38 / 0 | not run | none of the 1,017 Day skeletons is in pool v1 or pool8 (rechecked) |
| random search | none | all unseen | all unseen | control |

1. In S, "unseen" means never seen as a single-component crystal. Small molecules still occur in multi-component CSD entries: imidazole is in 554 of Clari's training entries. State this in the write-up.
2. exp-6 itself: its fitting molecules share no skeleton with Day, but its evaluation folder holds bnzqui and uracil. These two get a sensitivity run without them.

## Cost

**Table 5. Estimated compute per stratum and sampler (CPU h / GPU h), 500 draws, one seed.**
- Per-molecule rates are measured on 7–8 heavy-atom pilot molecules:
  - generation: Clari-H 2.05 CPU-h, Clari-M 0.5, PackFlow 0.25; Packora-L 1.07 GPU-h, SALA 0.49, MolCrystalFlow 0.17, CrystAF 0.02, ours 0.003;
  - exp-6 relaxation: 0.25 CPU-h per sampler and molecule;
  - scoring: 0.15 CPU-h per molecule.
- L is scaled 1.5–2× for larger cells (inferred). Random search's all-group arm and its generation time are not measured.
- Compare the GPU column with the reserved GPU.

| sampler | S U, 19 (CPU h / GPU h) | S M, 19 (CPU h / GPU h) | L U, 11 (CPU h / GPU h) | L M, 11 (CPU h / GPU h) |
|---|---|---|---|---|
| ours | 4.8 / 0.06 | 4.8 / 0.06 | – | – |
| CrystAF-UMA | 4.8 / 0.4 | 4.8 / 0.4 | 4–6 / 0.3–0.4 | 4–6 / 0.3–0.4 |
| MolCrystalFlow | 4.8 / 3.2 | 4.8 / 3.2 | 4–6 / 2.8–3.7 | 4–6 / 2.8–3.7 |
| SALA | 4.8 / 9.3 | 4.8 / 9.3 | 4–6 / 8–11 | 4–6 / 8–11 |
| Packora-L | 4.8 / 20.3 | 4.8 / 20.3 | 4–6 / 18–24 | 4–6 / 18–24 |
| Clari-M | 14.3 / – | 14.3 / – | 12–17 / – | 12–17 / – |
| Clari-H | 43.7 / – | 43.7 / – | 38–51 / – | 38–51 / – |
| PackFlow | 9.5 / – | 9.5 / – | 8–11 / – | 8–11 / – |
| random search, four groups | 5.7 / – | 5.7 / – | 5–7 / – | 5–7 / – |
| random search, all groups (if approved) | 9.5 / – | 9.5 / – | 8–11 / – | 8–11 / – |
| exp-6 reference + scoring | 5.0 / – | 4.8 / – | 3–4 / – | 3–4 / – |
| **total** | **~112 / 33** | **~111 / 33** | **~92–122 / 29–38** | **~92–122 / 29–38** |

1. Relaxing the GPU arms on the GPU instead (0.11 GPU-h each) moves about 24 CPU-h to about 10 GPU-h in S.
2. Not costed:
   - OXtal: a cluster A100 array plus the lattice extractor (25–45 h of development);
   - nothing for PackFlow and SALA ingest: the shared conformer fit already exists (`eval/day_bench/conformer_fit.py`).

## Staging
1. **Thursday 17 Dec morning, before the freeze (CPU, about 1–2 h):**
   - re-run the CSD-wide same-molecule check with kekulized queries for the 30 molecules that returned nothing, and recompute flags;
   - check whether any test molecule spans more than 60 kJ/mol;
   - check the frame rule in long_f30;
   - run a 20-draw edge-case smoke per sampler on ethlen, kemzil, cubane and tfmeth;
   - then commit select_combined.py, day_census.csv, combined_set.csv with its hash, and the analysis plan in one dated commit.
2. **Thursday to Sunday, local CPU (3 processes × 3 threads):**
   - S references (4 CPU-h);
   - random search;
   - PackFlow;
   - Clari-M;
   - Clari-H on two slots from the start (the long pole, about 87 CPU-h);
   - relaxation and scoring.
   - In total about 175 CPU-h (about 194 with the all-group random arm), about 60–65 h of wall time with the slots fully packed. It fits by Sunday only if started Thursday morning and nothing else uses the slots.
3. **If the owner lends the GPU for about 1 h:**
   - ours (about 6 min) and CrystAF (about 0.8 h) on S, relaxed on the CPU;
   - otherwise ours is absent from S on Monday (CPU generation of ours is untested).
4. **Monday 21 Dec 08:00, ready:**
   - the frozen design, repaired census, Tables 1–5 and the D1 results labelled development;
   - the S leaderboard and the S leak contrast for every sampler finished on all 38 molecules, labelled as the first logged look. A sampler never appears on a subset of molecules.
5. **Monday, to be written:** SALA, MolCrystalFlow and Packora-L on S; all of L; OXtal; the exp-6-free endpoints; MACE-CSP.
6. **Week of 21 Dec:**
   - SALA, MolCrystalFlow and Packora-L on S (about 59 GPU-h, once the GPU is freed or on the cluster);
   - OXtal smoke, then the extractor;
   - raw-draw coverage (CPU, from stored draws);
   - full F1/F2 analysis and the extension check.
7. **Then:** L on the cluster for the other generators (their cluster installs do not exist yet; only OXtal has a kit), then MACE-CSP re-scoring of the frozen draws.

## Owner decisions
1. **Adopt this rule-selected set (S 38 + L 22) and freeze it by a dated commit before any new run?** Recommended: yes.
   - (a) S only now, L later. Cheaper, but no larger-molecule comparison to show the bosses.
   - (b) Make L every eligible molecule unseen by either list, about 55 molecules. More power for the leak contrast, but about 2.5× L's cost, cluster only.
   - Default if no answer: proceed with S + L and freeze.
2. **Move the pilot six (plus segcai, xerbeb) to development only?** Recommended: yes. They were picked with an exp-6 screen and a high four-group share (0.63 against 0.32 in S), and the protocol was tuned on them.
   - (a) Keep them in S: 6 more molecules, but the selection tilt toward ours returns.
   - Default: development only.
3. **Add an all-group random-search arm as the leak control?** Recommended: yes, about 19 CPU-h on S. Today's random arm draws only in our four groups, so it shares ours' ceiling, and pooling S with L needs one common control.
   - (a) Keep the four-group arm and rely on share matching. Cheaper; the pooled contrast then depends on the matching alone.
   - (b) No random control. Then L has no leak contrast.
4. **Lend the reserved GPU for about 1 h before Monday, for ours and CrystAF on S?** Recommended: yes.
   - (a) No. Monday shows CPU generators only, and ours is missing from its own headline.
   - (b) Free it for about 3 days. Packora-L, SALA and MolCrystalFlow on S (about 59 GPU-h) could also land by Monday.
5. **Window bounds 20–500 minima, and keep molecules with low Delta-ML coverage (flagged)?** Recommended: yes to both.
   - (a) Floor of 10. Adds wexrey, gacgau, qopyok and qibcio to L, but reach is then coarse (10-point steps).
   - (b) Drop coverage below 0.75. L loses 4 of its 11 unseen molecules (capryl, huryuq, ihepug, qibcek).

## Unverified
1. The SD of the paired difference on S. It is measured at 5.7 points on 6 pilot molecules; 7.5–10 is inferred from S's spread of share. The 0.6 × share scaling is inferred from pilot means.
2. The CSD-wide check failed silently on aromatic queries for 30 molecules. The kekulized re-run confirmed 6 of them. obequj and leczol (L unseen) still return nothing, so their status rests on family absence alone.
3. Exposure assumptions:
   - CrystAF uses the Clari split (inferred);
   - PackFlow's checkpoint lists match its repo lists;
   - SALA and MolCrystalFlow training sets are unknown;
   - whether the ZZZ pseudo-refcode (zzzsae) is a real CSD family;
   - stereoisomers are not distinguished outside Day's sibling pairs.
4. The window count stands in for the mode count (checked on 6 molecules, within 5%), so borderline molecules near 20 or 500 may shift.
5. Costs that are not measured:
   - the L scaling of 1.5–2×;
   - random-search generation and the all-group arm;
   - the thread count behind the Clari rates;
   - reference cost for larger molecules (extrapolated from 0.84 s per cell);
   - the OXtal extractor estimate.
6. Unchecked items:
   - whether long_f30 has the frame-rule fix;
   - whether protocol_random accepts all groups;
   - whether ours runs on CPU;
   - whether our Clari driver applies Clari's top-k filter;
   - whether exp-6 calibration selection used bnzqui or uracil;
   - the 60 kJ/mol span check.
7. Nothing is committed. The hash ebb5e494…42f1 is a pre-registration only once it is in a dated commit made before the first new run.

Files (all in C:/Users/mikem/Projects/mxt_gfn/gfn_diffusion/energy_sampling/artifacts/generator_scouting_oct19/panel_design_dec16/):
- select_combined.py and select_combined.log
- combined_set.csv and combined_set.sha256
- combined_reserve.csv
- combined_excluded_unseen.csv
- day_census.csv (input)
