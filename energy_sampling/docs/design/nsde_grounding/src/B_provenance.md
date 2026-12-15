## Appendix B. Provenance {: .newpage }

Each row names results of this note, their tag, where their content or numbers come from, and the script that checks or produces them. For [CITED] results the exact pointers are in the result's lead-in and Appendix A. Line numbers refer to the documents at the commit named on the title page. An older document is evidence, not authority; where this note corrects it, the row says so. "None" means the result rests on its proof or citation alone.

Abbreviations. BR: battery record `docs/results/nsde-half-bridge-toys-2026-12-03.md`. S0: Stage 0 record `docs/results/nsde-stage0-exact-2d-2026-12-05.md`. DN: design note `docs/design/neural_sde_enhanced_sampling.md`. SM: segment memo `docs/design/nsde_segment_losses.md`. `T/`: `analysis/nsde_toys/`. `D4/`, `D10/`, `N24/`: `SCRATCH/nsde_design_dec04/`, `_dec10/`, `_nov24/`. `G/`: `SCRATCH/nsde_grounding_dec14/checks/`. RPT: `SCRATCH/nsde_toys/doc/half_bridge_report.html`. `ou_checks`: `N24/check_owner_idea/ou_checks.py`. **‡ marks a path under `SCRATCH/`: local scratch, not in the repository.**

| result | tag | source | check script |
|---|---|---|---|
| §1.2 optimum specialises published theorems | CITED | lead-in; `SCRATCH/nsde_grounding_dec14/scout_result.json` ‡ | none |
| §1.2 no exact match found | OPEN | scout result ‡ (verifier); DN:817–849 | none |
| §1.4 defaults are not the recipe | MEASURED | Observations 9.1–9.2 | as there |
| Thm 3.2 half-bridge: minimiser, drift, cost, KL identities | CITED | lead-in; proof given; DN:174–196, :690–709 | `ou_checks` ‡ (OU values) |
| Cor 3.3 physical bridges; endpoint-only log w | PROVED | DN:770–777 (item 11); Léonard, Rœlly & Zambrini 2014 Thm 2.13 | `ou_checks` ‡ (item 11) |
| Cor 3.4 B-landing sub-ensemble | PROVED | DN:715–721 (item 5); proof new | none |
| Prop 3.5 soft-committor form (used in §7.4) | DERIVED | DN:719–721; epsilon from BR:11 | `T/stage0.py` (indirect) |
| Obs 3.6; Obs 7.8; Table 7.2 bias along B-landing paths | MEASURED | S0 Tables 1, 3 (:111–125), :207 | `T/stage0.py` 0b |
| Cor 3.7 only log p_T intractable | PROVED | DN:723–727 (DERIVED there) | none |
| Cor 3.8 no time-independent optimum | PROVED | new; replaces DN:336–357 (assumes bounded weight) | `G/object/check_03.py` ‡ |
| §3.3 size of the time dependence | MEASURED | SM:151–158; `D4/partition.md` Table 1 ‡ | `D4/partition/g_anatomy.py` ‡ |
| Cor 3.9 factor of two | PROVED | DN:511, :694 | none |
| Prop 3.10 readings of the exact cost | PROVED | chain rule; SM:143 | none |
| Remark after 3.10 | CITED | Chatterjee & Diaconis 2018 (abstract-level) | none |
| Prop 3.11 OU closed form; Prop 8.4; §8.2 table | PROVED | Gaussian KL; DN:331, :701–709 (Table 5a); `ou_checks.json` item 3 ‡ | `ou_checks` ‡; `G/toys_trained/ou_table.py` ‡ |
| Prop 3.12 long-horizon rate | DERIVED | own argument; nu_1 from `SCRATCH/nsde_toys/out/ladder/gt_base.json` ‡ | none |
| Table 3.1 basin-level part | MEASURED | BR:11, :377, :519–528; S0 Table 1; `D4/tests.md` Table 1 ‡ | `T/barrier_ladder.py`, `T/ground_truth.py`, `T/ground_truth_2d.py`; parts computed inline |
| §3.5 neighbouring objects (Schrödinger bridge, TPS, ASBS, Heng et al., PIS/DDS) | CITED | lead-ins; OU numbers DN:701–709 | `ou_checks` ‡ (OU numbers) |
| Prop 4.1 exact discrete half-bridge | CITED | lead-in; SM:58; proof given | `D4/theorist/segment_checks.py` ‡ (C0, C1) |
| Prop 4.2 twisted-kernel covariance | DERIVED | Bernton et al. §2.4.2; SM:59; DN:641 | `G/frame/check_01_10_A.py` ‡ |
| Lemma 4.3 | PROVED | this note | none |
| Prop 4.4 kernel-mismatch floor; Table 4.1 | DERIVED; MEASURED | DN:290; SM:59; `D4/theory.md`:44–48, Table B ‡; S0 Table 2 | `D4/theorist/segment_checks.py` ‡ (C2); `T/stage0.py` |
| Prop 4.5 Brownian-bridge pin | PROVED | `T/half_bridge_1d.py`:15–16, :381–397 | none |
| Prop 4.6 fixed-width floor | PROVED | DN:874 | `N24/helper_check/refuter/check_fixedvar_where.py` ‡ |
| Prop 4.7 OU pin | PROVED | `T/half_bridge_1d.py`:15–27, :289–304 | `T/pin_check.py` |
| Prop 4.8 harmonic-chain width | PROVED | `T/half_bridge_nd.py`:22–29, :314–323 | `T/var_floor_check.py` |
| Prop 4.9 the 0.70 kappa dt term; Table 4.2; Obs 4.10 | DERIVED; MEASURED | BR:413–445; S0 Table 2, :206 | `T/var_floor_check.py`; `T/stage0.py`; `G/discrete_losses/sec4_checks.py` ‡ |
| Prop 5.1 zero set, fixed helper | PROVED | DN:687–688; Lahlou et al. 2023 | none |
| Prop 5.2 combined loss, rho_a, Rényi form; Remark 5.3 | PROVED; MEASURED | DN:739–754; RPT:238 ‡ | `ou_checks` ‡; `G/discrete_losses/sec5_renyi_check.py` ‡ |
| Cor 5.4 on-policy gradient, centring | PROVED | Nüsken & Richter 2021; Malkin et al. 2023; `T/half_bridge_1d.py`:55–59 | none |
| Prop 5.5 helper not identified | PROVED | DN:755–758; Richter & Berner 2024 | `ou_checks` ‡ |
| Prop 5.6 refit and alternation | PROVED | DN:860–876 (Table 5c) | `N24/helper_check/refuter/check_alternation.py` ‡; `G/discrete_losses/sec5_renyi_check.py` ‡ |
| Cor 5.7 a = 1 fixed points | PROVED | `D4/theory.md`:102–105 ‡; DN:866 | none |
| Prop 5.8; Cor 5.9 route penalty | PROVED | DN:770–777; RPT:283 ‡ | `ou_checks` ‡ |
| Prop 5.10 off-policy zero sets | PROVED | Lahlou et al. 2023; Nüsken & Richter 2021 | none |
| Prop 5.11 noise separates laws | PROVED | DN:206 (Lemma C(c)) | none |
| Prop 5.12 sigma-residual on sigma_beh paths; Table 5.1 | DERIVED; MEASURED | SM:67–84, Table 1; `D4/theory.md` Table D ‡ | `D4/theorist/segment_checks.py`, `D4/coverage/dw_checks.py`, `D4/critic/hot_source_check.py` ‡ |
| Cor 5.13 force-scaled hot paths | PROVED | SM:82 (`D4/critic.md`:108 ‡ has the factor inverted) | `D4/critic/hot_source_check.py` ‡ |
| Remark 5.14 data paths are same-noise | DERIVED | corrects SM:71, `D4/theory.md` D6 ‡ | `G/discrete_losses/data_path_increments.py` ‡ |
| Prop 5.15 off-policy shift | DERIVED | DN:236–241 (Lemma D) | `N24/verify_simple/` ‡; `D10/theory/anneal_1d.py` ‡ |
| Props 6.1–6.3, 6.5–6.6, 6.10; Cor 6.4 | PROVED | SM:55–63, :86–92, :122–125, :149; `D4/theory.md` ‡ | `D4/theorist/segment_checks.py` ‡; `G/segments_readouts/algebra_checks.py`, `chain_checks.py` ‡ |
| Prop 6.7; Cor 6.8; Obs 6.9 Itô curvature bias | DERIVED; MEASURED | SM:123–135; `D4/critic.md`:65–82, `D4/partition.md`:73–84 ‡ | `D4/critic/seg_bias_check.py`, `D4/partition/window_bias.py` ‡; `G/segments_readouts/numeric_checks.py` ‡ |
| §6.4 neighbours | CITED | lead-ins | none |
| Prop 6.11; §6.5 D1–D6; §6.8 untied windows | DERIVED | SM:89–99; `D4/theory.md`:87–110, :132 ‡ | `T/stage0.py` 0c (D1 only) |
| §6.5 unanchored segments are blind | MEASURED | `D4/critic.md`:47–50 ‡ | `D4/critic/seg_bias_check.py` ‡ (Part C) |
| Props 6.12–6.13 collapsed fixed point, signal | PROVED | SM:28–39; `D4/tests.md`:44–66, `D4/coverage.md`:211–218 ‡ | `G/segments_readouts/chain_checks.py` ‡ |
| §6.6 ring signal; collapse excess | MEASURED | `D4/coverage.md` Table 2 ‡; S0 Table 1 | `D4/coverage/ring_collapse.py` ‡; `T/ground_truth_2d.py` |
| Obs 6.14; Table 6.1 calls to see the wall | MEASURED | S0 Tables 4–5 (:129–177), :194–205 | `T/stage0.py` 0c |
| Prop 7.1; §7.1 exact-control bias cost | PROVED; MEASURED | DN:779–781; S0 Table 2, :208 | `ou_checks` ‡ (item 12); `T/stage0.py` 0b |
| Prop 7.2 Girsanov variance; OU variances | PROVED; MEASURED | DN:785–799 (Table 5b); lower bound new | `ou_checks` ‡; `G/segments_readouts/gain_1d.py`, `chain_checks.py` ‡ |
| §7.1 lag-T probability and rate plateau | CITED; DERIVED; MEASURED | Dellago et al. 1998; `D4/why_at_all.md`:96 ‡ | none (grid json) |
| Props 7.3–7.4; Obs 7.5 reweighting | PROVED; DERIVED; MEASURED | `T/reweight_endpoints.py`:1–11; BR:336–348; RPT:487, :495 ‡ | `T/reweight_endpoints.py` |
| Prop 7.7; Table 7.1 channel split | PROVED; MEASURED | `D4/tests.md`:46–53, :98 ‡; S0:88–91 | `D4/tests/fh2d.py` ‡; `T/ground_truth_2d.py` split; `G/segments_readouts/chain_checks.py` ‡ |
| §7.3 TPT split; finite-T limit | CITED; OPEN | E & Vanden-Eijnden 2010; Helfmann et al. 2020 | none |
| Prop 7.9; Table 7.3 KL pass mark | PROVED; MEASURED | `D10/verify_record/zero_drift_revkl.txt` ‡; RPT:252 ‡ | `D10/verify_record/zero_drift_revkl.py` ‡; `G/segments_readouts/numeric_checks.py` ‡ |
| Props 8.2–8.3 grid chain; channel split | PROVED | `T/ground_truth.py`:156–164; `T/ground_truth_2d.py`:367–383 | `G/toys_trained/split_and_sep.py` ‡ |
| Ref. values 8.6–8.7 1D well, ladder | MEASURED | `SCRATCH/nsde_toys/out/ladder/*.json` ‡; BR:285–396, :508–515 | `T/ground_truth.py`; `T/barrier_ladder.py` |
| Prop 8.8; Ref. values 8.9 separable well | PROVED; MEASURED | `T/half_bridge_2d.py` docstring; S0 Table 1 | `T/ground_truth_2d.py` sep; `G/toys_trained/split_and_sep.py` ‡ |
| Ref. values 8.10–8.12 R, Rc, H, summary | MEASURED | S0 Tables 1–2, :208; `D4/tests.md` Table 1 ‡ | `T/ground_truth_2d.py` split; `T/stage0.py` 0b |
| Obs 9.1–9.2 defaults; recipe families | MEASURED | `T/half_bridge_1d.py`:599–661; BR:56, :254–266, :324–346 | `T/record_tables.py`; `T/scorecard.py`; `T/reweight_endpoints.py` |
| Obs 9.3 endpoint mass, generality | MEASURED | BR:175–181, :276–348, :383–386, :434–447 | `T/doc_figures.py --only redraw`; `T/reweight_endpoints.py` |
| Obs 9.4 ablations | MEASURED | BR:259–272, :392–396; RPT:394 ‡; `D10/biased_behaviour_review.json` ‡ | `T/w10_readout.py` |
| Obs 9.5 calls to a mark | MEASURED | `D10/calls_to_mark.txt` ‡; `T/half_bridge_1d.py`:789–862 | `D10/calls_to_mark.py` ‡ |
| Obs 9.6–9.7 O2; ladder | MEASURED | BR:449–540 | `T/o2_consistency.py`; `T/scorecard.py` |
| Obs 9.8–9.9 20 kT overshoot; seeded helper | MEASURED | `SCRATCH/nsde_toys/out/w14_ladder_dec04/beta20_s*.json` ‡; `D10/` review and helper jsons ‡ | `D10/theory/helper_prefit_1d.py`, `D10/adversarial_theory/helper_datapaths_check.py` ‡ |
| Open problems 10.1–10.8 | OPEN | as cited in each item; SM:24–50; S0 Tables 2, 4–6; DN:80, :119, :793–800, :965, :1134–1136 | `T/stage0.py`, `T/stage0d.py`; `G/frame/check_01_10_A.py` ‡ (10.7 floor) |

*Table B.1. Provenance of the tagged results, in order of appearance; rows that share a source are grouped, with tags in the order of the results named. An older document's label (often PROVED for "a derivation and a numerical check agree") is not carried over. Scripts marked ‡ can be rerun only on the owner's machine.*
