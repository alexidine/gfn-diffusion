# Spline construction panel (2026-12-18)

*Observation and proposals, not policy. A five-lens panel (expressivity, cost, convergence, score and pathwise
stability, miscellaneous) followed by two skeptic critiques. Workflow run wf_f49ad8d5-948. The full result is in
`D:/crystal_datasets/local_runs/spline_mle_dec18/panel_dec18.json` and the scripts in `.../panel_scripts/`. Most
evidence is 1-D or 2-D with an MLP conditioner, plus mid-run reads of the `spline_mle_dec18` H3-24 battery (one
seed, budget-limited). Owner constraint (2026-12-18): no expensive solvers inside the flow pass.*

## Topline

- **No production change now.** Production trains neither a score term nor a pathwise term: `score` is absent from
  mk_dev and pathwise is 0.0 on every branch. Keep the RQ spline with tied slopes (F=2) and the 1e-7 height floor.
- **The knot-jump penalty stays a toy loss term** until a score or pathwise term is approved. It would then port as
  one bundle with that term:
  - a pad-slot mask;
  - a production weight unit (the toy multiplies by the squared basin width, which has no production analogue);
  - F=2 or F=4, chosen from the battery.

## Firm results (several lenses agree)

- **Free slopes without a penalty are bad.** H3-24: held KL 1.151 against 0.909, and the jump RMS grows to 10,259.
  Oct 20 production record: ELBO gap 2.22 against 0.44 nats, and pre-clip gradient median 136 against 59. In 1-D,
  TB collapsed on 3 of 3 seeds.
- **The detached bin lookup biases only score and force losses.** MLE and TB are unaffected, because f' is continuous
  at the knots.
- **The pathwise heavy tail is intrinsic to transport.** With a uniform base, dx/dz = 1/q, so the tail appeared under
  every construction, smooth ones included. In 1-D the tail from leaked mass is signal, and a 10x-median cap removed
  93-100% of the mean gradient. The tail from near-flat stretches is noise.
- **The penalty is cheap:** about +1% CPU, no second backward pass and no energy calls. The transformer conditioner
  dominates step cost: the spline is about 2% of an MLE forward and backward on CPU at the production shape.
- **Tying and C2 conflict on multimodal rows.** At fitted C2 optima, 9-67% of knot slopes fall outside the tied band.
  Tied slopes plus a penalty therefore lose most on multimodal rows (1-D 4-mode: KL 0.017 against 0.005); F=4
  recovers about half of that loss.
- **The penalty's cost depends on its weight.** At weight 0.1 it costs nothing in 1-D. At weight 1 it costs up to 3x
  KL on multimodal rows under tying. At weight 100 it costs 0.02-0.37 nats per dim.
- **The 1e-7 floor carries weight in production.** Oct 20: on the same weights, moving the floor from 1e-5 to 1e-7
  cut the P99.9 excess energy from 266 to 33 kT. At 1e-5, 68 of 127 clashes sat in bins below 3e-5 mass. Raising the
  floor is out.

## Provisional results

- **The penalty's fit cost at H3-24 is unsettled.** End held KL was 0.909 (T2), 0.912 (weight 0.1) and 0.909
  (weight 1), against a 2-seed spread of 0.04. But the runs had not converged, and weight 1 was 0.37 nats worse at
  step 6,000.
- **The penalty's score benefit at scale is unproven.** The jump RMS fell 9x, but score error only went from 0.181
  to 0.172. The jump readout is unweighted; the score readout is weighted by p and was taken in bf16.
- **bf16 is plausible as a score-noise floor but unconfirmed.** By CPU emulation on the 3-block toy it is about 0.08
  basin widths. A code note says one block round-trips like fp32.
- **The B-spline is unranked.** The lens numbers come from a quadratic M-spline stand-in. At bounded walls its score
  is zero (1-D near-wall score error 5.8-8.0, against 2.1 for tied RQ).

## Excluded

- C2-solved slopes: a mid-flow solver.
- Mixture-of-logistics with a bisection inverse: a solver in every rollout.
- Raising the height floor.
- Per-draw clipping in TB: it removes the signal.
- `pathwise_row_cap`: 17-34x a backward at 16-32 rows.

## Test plan adopted (toy, within the 40% GPU share)

1. Read the queued arms against pre-registered margins.
   - Free slopes plus penalty (F_J1) stays only if its held KL beats T2_J1 by more than 0.04 nats, with flat_frac at
     most 2x the tied arms.
   - The B-spline (B) advances only if its score error beats T2_J1 by more than 3x the seed spread, at held KL within
     0.04 nats.
2. Saved pair at seed 1 (T2, T2_J1, plus B), then:
   - an fp32 rescore;
   - a p-weighted jump readout;
   - the score error split near knots against mid-bin.
3. The force-loss boundary term measured directly on 1-D slices, with the B-spline as the zero-bias control.
4. Deferred: pathwise against VarGrad alone at equal energy calls. VarGrad is already the score-function gradient
   with a control variate. Also deferred: a wall check, needed if the B-spline or a penalty port comes into play.
