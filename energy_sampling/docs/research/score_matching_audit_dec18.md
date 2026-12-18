# Score (force) matching: why past tests were unclear (2026-12-18 audit)

*Observation, not policy. From a four-investigator audit (toy code, production code, the experiment record,
literature) and two design critiques. Workflow run wf_7d80e738-b71. Investigator scripts:
`C:/Users/mikem/AppData/Local/Temp/claude/s/495140950546/scratchpad/sm_press/` (s1_knots.py, s1_dyn.py).*

## Topline

**The force loss's autograd gradient through a rational-quadratic (RQ) spline flow is biased, and at MLE end states
it points the wrong way.** Every negative or null score-matching result on record used an RQ spline flow. The one
clean toy positive used a smooth model. This was already measured on Nov 26 on a production checkpoint (a bias of
9-72% of the gradient norm). Its smooth-flow control was never run.

## Mechanism (verified)

- **Where the toy's score comes from.** Toy rows have a uniform base, so q's score is entirely
  d/dx log(spline derivative) summed over blocks. RQ splines are only C1, so this score jumps at every knot
  (`energies/prior_flow.py`, logdet at about line 172).
- **What autograd misses.** The knots move with the weights. The exact gradient of E_p|r|^2 therefore has a
  knot-crossing term, roughly the sum over knots of p(k) x (r_left^2 - r_right^2) x knot speed. Bins are chosen by
  searchsorted on detached knot positions (`energies/prior_flow.py:153-173`), so autograd never sees that term.
- **Measured size** (finite differences of a quadrature loss; eps from 1e-3 to 1e-5 agree; the NLL control agrees
  to 3-4 digits):
  - 8-bin MLE flow: autograd +30.7, true about -72.
  - 32 bins, tied 2: +19.8 against about -7.6.
  - After force matching has shrunk the jumps: 89 against 102, nearly right.
- **Training (1-D, 2 basins):**
  - Spline at force weight 1: unstable. Score error swings up to 0.80 and NLL goes from -1.40 to +8.2.
  - Weight 0.1 on 32 bins: helps.
  - Smooth mixture model, same losses and optimiser: improves steadily (score error 0.03 at weight 1; 0.004 with
    force alone).
- **The spline can represent a smooth score.** The problem is the gradient, not expressivity.
- **Literature agrees.** Kohler, Kramer and Noe (NeurIPS 2021, arXiv 2110.00351) found RQ-spline force matching
  failed in 7-10 of 10 runs and blamed the spline's discontinuous forces. Hong and Chun (AAAI 2023, arXiv 2304.04555)
  found it diverged on RQ splines but trained stably on C2 B-spline and smooth flows. Both used force weight 0.001.

## Other suspects

- **Wrong target in production: refuted for the live path.** Every branch matched the gradient of the same log R
  that TB scores, in the flow's chart. A CPU finite-difference check on 12 rows gave relative error 1e-4 and cosine
  1.0. The prior's stored mol-energy-only force column was never trained on.
- **Production leftovers (unmeasured):**
  - `score()` runs through the bf16-autocast conditioner.
  - Replay legs with non-finite forces become flat (zero) targets.
  - Latent: the store route's bwd score temperature, and the missing clean_condition under cond_noise.
- **Dose and scale.**
  - Production residuals are 14 to 4,400 nats per chart unit against a Huber knee of 10. Nearly every row is in the
    linear regime, so the push is mostly along the stiffest coordinates.
  - The toy measures residuals in sigma = w_min, the narrowest width, so soft axes get a pull 1/18 to 1/900 of a
    stiff axis's.
  - The score term's raw gradient norm is 1e6 to 1e7 against about 3e2 for MLE. It shares the clip and the
    optimiser with TB.
- **Adam effect on mass: unsupported.** It rests on one double-well run that used the same biased spline gradient.
  It is probably a symptom of the bias above, not a separate cause.
- **Flat forces at minima: dropped.** A zero force at an exact minimum fits any width, and many store rows are not
  minima (owner).

## What the record does and does not show

- **The strongest positive is production pool8_smst_nov20.** Force matching closed the train/held-out gap within 50
  steps, more at higher weight, and the gain held to 10k steps.
- **On the toy, TB alone widens as fast or faster** whenever the narrowness is visible in q's own draws (Dec 5 test B,
  the Dec 8 double well).
- **fsm_dec12 (pinned cores) was null.** The stored-row force error fell from 3.9 to 0.16, but basin widths were
  unchanged.
- **The owner's preconditioning mechanism was measured only once**, on a smooth model (basin_fill g11, about 20%
  fewer calls).
- **No experiment ran the same arm on a spline flow and a smooth flow side by side.**

## Correction to the Dec 18 island test

The planted rows were drawn unrotated (mu + s sig z), but H3-24 basins are rotated and anisotropic (stiff/soft
ratio 8-30; `target.py` hier layout sets rot True). So the plant missed its intended widths, and most basins came
out too wide. The sensor-versus-truth correlations stand, because they compare each sensor with the width the
model actually has.

## Numerical checks (Dec 18, later; `D:/crystal_datasets/local_runs/sm_bias_dec18/README.md`)

- **The bias holds at full toy scale.** On the H3-24 MLE start (24 dims, 3 blocks, 32 bins, tied 2), along random
  parameter directions, finite differences of today's force loss came out 0.8 to 60 times autograd, with sign flips.
  The NLL control agreed to within 0.99-1.07.
- **The jump penalty fixes force matching in 1-D.** The penalty is the closed-form knot jumps of each spline, squared.
  With it, force matching at weight 1 was stable on 3 of 3 seeds, with score error 0.05-0.07 against MLE's 0.26-0.31
  and unchanged NLL. Without it, 1 of 3 seeds blew up. The finite-difference force term alone was bad on 1 of 3 seeds.
- **Pathwise gradients are heavy-tailed at the MLE start.** Draws whose path crosses a near-flat stretch of spline
  (f' <= e^-5, about 1% of draws) have per-draw gradient norms of about 7.5e5 at the median and up to 3.2e10, against
  about 6e3 for typical draws. The inverse map is steep there.
