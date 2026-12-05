# Segment-memo Stage 0 on exact 2D grids: solver checks, exact-control references, the collapsed state's losses, and the bias as a committor readout

*Battery record. Closed 2026-12-05. Code at commit `e04615eb`. Not a finding.*

## Design

The questions, from `docs/design/nsde_segment_losses.md` §7 (Stage 0, no training) and the owner's CV readout of 2026-12-05 (`docs/design/neural_sde_enhanced_sampling.md` §3.19):
- **0a.** Do the 2D finite-horizon tables reproduce an independent answer and the symmetric split?
- **0b.** What do the exact control's paths give at the trainer's step, for the quantities a trained forward is scored on?
- **0c.** At the collapsed state (one channel walled off, with the exact bias of that problem), does each loss term see the wall? For each consumer of route data, how many force calls does it take to see it?
- **0d.** Under the exponential random horizon, where does the minimum bias go on a barrier problem?
- **CV readout.** Along the exact control's B-landing paths, does the bias point along a committor gradient, and where along the path does it act?

Harness, `analysis/nsde_toys/`:
- `ground_truth_2d.py`: SqRA generator on a node grid anchored on A; Crank–Nicolson with a Rannacher start; tables at every trainer time slice. Grown from the design agents' prototype `SCRATCH/nsde_design_dec04/tests/fh2d.py`.
- `stage0.py`: 0b, the CV readout and 0c, by Euler–Maruyama paths with bilinear table lookups.
- `stage0d.py`: 0d, a dense Euler–Maruyama kernel in 1D.

All on CPU, one process with 2 threads.

Toys (`SCRATCH/nsde_design_dec04/tests.md` §1.1):
- **sep:** the 2D trainer's rotated separable well. U = (s² − 1)² + 0.25s + 2y² in the frame rotated by 30°; β = 5, T = 2, dt = 2e-3. Its exact answer factorises into the 1D table `SCRATCH/nsde_toys/out/gt_adw_b5_T2.npz` (grid 0.0025) and a closed-form OU part.
- **R:** symmetric ring, U = 5(r² − 1)² + 2y² + 0.5x; β = 3, T = 2, dt = 2e-3. A = (−1.012, 0); B is the basin of (0.987, 0). The two passes sit at (0.125, ±0.886), 7.0 kT above A. The cut is x = 0.118; channels split at y = 0.
- **H:** three-hole (Metzner–Schütte–Vanden-Eijnden); β = 3, T = 5, dt = 5e-3. A = (−1.048, −0.042); B is the mirror basin. The cut is at x = 0.002. The upper channel (y > 0.519 at the cut) runs over two saddles at (±0.617, 1.103) through an intermediate minimum at (0, 1.537).
  - Box [−2.6, 2.6] × [−2.2, 3.0]: its edge is at least 35.9 kT above the minimum at β = 3, and 20.0 kT at β = 1.67 for hot paths.
  - `tests.md` used [−2, 2] × [−1.5, 2.5].

Grid spacing h = 0.02 throughout. The Crank–Nicolson step equals the trainer's dt unless a row says otherwise.

Objects:
- **Exact:** the minimum-bias half-bridge.
  - h = E_phys[π/p_T(X_T|A) | X_t = x], drift u* = σ²∇log h.
  - Physical reversal rev* = b + σ²∇log(p_t/π). It is masked where p_t/π < 1e-8 or p_t < 1e-13.
- **Collapsed (kill_upper):** the same construction with the upper channel's cut column absorbing (a one-node-wide wall). This is the exact optimum of the problem with that channel blocked, with drift u_c, reversal rev_c and log h_c.
  - Gradients next to the wall are one-sided, so u_c is large but finite there.
  - A trained forward would carry a smooth repulsive bias instead of this grid-resolution wall.

Scores, defined once (`stage0.py` docstring):
- D_d = Σ [e_k·u_d − |u_d|² dt/2]/σ², with e_k = x_{k+1} − x_k − b(x_k)dt. This is log P_F/P_phys under state d.
- Tied residual r_d = D_d − [log h_d(end) − log h_d(start)].
  - Over a whole path from A it is the route residual, the route penalty with the exact endpoint function.
  - Over a piece of L steps it is a tied segment residual.
- δ_d = D_d + log P_phys + βU(x_T) − log P_B,d. This is the trajectory-balance residual. P_B,d is the trainer's backward kernel built from rev_d:
  - before t_min = 25h²/σ², and where rev_d is masked, the OU pin of A's Hessian is used instead;
  - the step variance is k/(k+1)σ²dt (half_bridge_2d.py's, here "bridge width") or, per eigendirection of A's Hessian, the harmonic chain's exact width (half_bridge_nd.py `--helper_var ou`, here "exact width").
- Channel split: net crossings of the cut per channel among B-landing paths. Reweighted, the same with self-normalised weights exp(−δ).
- **Signal of a consumer on a source:** the paired loss gap Δℓ = ℓ(collapsed) − ℓ(exact) per sample. The force calls to see the collapse at 3σ are 9 × (calls per sample) × Var(Δℓ)/mean(Δℓ)².

Sources in 0c (same σ unless named):
- **fwd_exact, fwd_collapsed:** each state's own forward from A.
- **hot:** force-scaled hot physics from A, at β_hot = 1.5 (R) or 1.67 (H) and the model's σ.
- **data_exact, data_collapsed:** π endpoints noised back to A through each state's reversal with the trainer's kernel. These are the helper's data paths at a refit helper.
- **Seeded pieces of L steps** (L = 25, 100, 250, N/2), with time label uniform on [0, T − L dt]:
  - physics from a seed disc (radius 0.15);
  - the collapsed forward from the same disc.
- **Seed discs:**
  - R `pass`: the upper pass, which sits on the wall.
  - R `gap`: the upper arc at 120°, about 0.6 along the channel from the wall on the A side.
  - H `pass`: the two upper saddles, about 0.6 from the wall.
  - H `wall`: the intermediate minimum, on the wall.
- **Composites:** two-way physics shots from the pass disc, built as follows.
  - The backward half runs until it enters A's core (A's basin, β(U − U_A) < 2) within min(t_s, T/2). Shots that do not get there are dropped and counted.
  - An OU-pin bridge from A to that state completes the path, and the forward half runs to T.
  - The seed time t_s is uniform on [T/4, 3T/4], one per 5,000-seed chunk.
  - A composite counts as N force calls.

Sample sizes: 0b, 1e5 exact-control paths per toy (H at dt = 2.5e-3: 5e4). 0c, 2e4 per full-path source, 2e4 per seeded-piece cell and 2e4 composite seeds. Seeds are fixed by a deterministic hash of the cell name.

## Data

Local only (`SCRATCH/` is git-ignored): `energy_sampling/SCRATCH/nsde_toys/stage0/` holds `0b_R.json`, `0b_H.json`, `0b_H_dt0.0025.json`, `0c_R.json`, `0c_H.json`, `0d.json` and their logs. The 0a numbers are from runs of `ground_truth_2d.py sep` and `ground_truth_2d.py split` (printed, not saved; reproducible in under a minute each). No tables are saved; each script re-solves its grid in 8–30 s per object.

## Measurements

### 0a. Solver checks

**Table 1.** 2D grid (h = 0.02) against independent references.
- On sep, errors are weighted by the half-bridge marginal p_t·h_t at 20 slices, t = 0.1 to 2.0. The barrier region is |s − s_saddle| < 0.5, which holds 0.04–4.6% of that weight.
- Σ_x p_t h_t = 1 within 6e-8 at t = 0, T/2 and T on every grid, and h(A, 0) = 1 within 1e-13.

| check | 2D grid | reference (source) |
|---|---|---|
| sep: RMS error of u* along e | 2.0e-4 to 3.4e-4, against an RMS u* of 0.10–0.39 (0.08–0.19%) | 1D table, grid 0.0025 |
| sep: the same, barrier region | 8.0e-4 to 1.7e-3, against 1.40–2.09 (0.06–0.10%) | 1D table |
| sep: RMS u* across e | 4e-5 to 1.6e-4 | at most 9e-7·\|y\| (closed form) |
| sep: RMS log h error about its mean (nats) | 2e-5 to 9e-5 | 1D table |
| sep: KL(π‖p_T) (nats); p_T(B\|A); π(B) | 0.24550; 0.002440; 0.085206 | 0.24551; 0.002424; 0.085195 |
| R: upper share of Q_A's B-landing paths | 0.499995 | 0.5 by symmetry |
| R: exact cost; collapse excess, upper walled (nats) | 0.1567; 0.0510 | `tests.md` Table 1: 0.157; 0.051 |
| H, widened box: upper share of Q_A; of physics | 0.2164; 0.2255 | `tests.md` (old box): 0.216; 0.226 |
| H: exact cost; collapse excess, upper; lower (nats) | 1.9077; 0.1524; 0.8075 | `tests.md`: 1.908; 0.152; 0.808 |
| H: the same at half the Crank–Nicolson step | identical to 4 digits | — |

### 0b. Exact-control references at the trainer's step

**Table 2.** Exact-control Euler–Maruyama paths from A.
- Shares and fractions carry 1 SE. Var δ uses the exact reversal as the helper, at both step widths.
- Compare each column with the grid value in brackets; differences under 2 SE are noise.
- ESS share is (Σw)²/(nΣw²) of exp(−δ).

| toy, dt | paths | upper share (grid) | reweighted share | B fraction (π(B)) | bias cost, nats (grid KL) | Var δ, bridge width (nats²) | Var δ, exact width (nats²) | ESS share |
|---|---|---|---|---|---|---|---|---|
| R, 2e-3 | 1e5 | 0.507 ± 0.007 (0.500) | 0.509 | 0.0570 ± 0.0007 (0.0578) | 0.158 ± 0.002 (0.157) | 0.106 | 0.038 | 0.91 |
| H, 5e-3 | 1e5 | 0.2188 ± 0.0019 (0.2164) | 0.2171 | 0.4956 ± 0.0016 (0.4979) | 1.950 ± 0.006 (1.908) | 0.242 | 0.184 | 0.79 |
| H, 2.5e-3 | 5e4 | 0.2176 ± 0.0026 (0.2164) | 0.2175 | 0.4998 ± 0.0022 (0.4979) | 1.942 ± 0.008 (1.908) | 0.117 | 0.089 | 0.89 |

- **R at dt = 1e-3** (4,000 paths, smoke size): Var δ 0.048 with the bridge width and 0.018 with the exact width, against 0.105 and 0.038 at 2e-3 on the same 4,000.
- **Curvatures at A:** R 4.5 and 41.5, H 8.5 and 13.6.
- **Pin sensitivity:** using the OU pin 4× longer before switching to the grid reversal (t_min × 4) gave Var δ 0.163 on R (against 0.106) and 0.240 on H (against 0.242).

### CV readout: the exact bias along B-landing paths

**Table 3.** Exact u* at every point of the B-landing paths from Table 2 that lies in the transition region, 0.1 < q < 0.9 of the stationary committor (cores: basin nodes within 2 kT of each minimum).
- q_B(x, t) = P_phys(X_T ∈ B | X_t = x) is the finite-horizon committor.
- R's size ratio comes from a rerun on 2e4 paths. The other R cells come from Table 2's 1e5 paths: 1.0e6 points, of which 2.1e5 are in the rerun.
- The upper and lower rows split H's points by channel at the cut's ridge.

| toy | points in the region | cos(u*, ∇q_B(·, t)): median; 10th pct | cos(u*, ∇q_stationary): median; 10th pct | \|u*\| / (σ²\|∇log q_B\|): median [10th, 90th pct] | share of the paths' Σ\|u*\|²dt in the region | share of their points in the region |
|---|---|---|---|---|---|---|
| R | 1.0e6 | 0.99996; 0.9986 | 0.99996; 0.9987 | 1.03 [0.89, 1.57] | 0.62 | 0.18 |
| H | 4.6e6 | 0.99997; 0.9994 | 0.9966; 0.961 | 1.02 [0.97, 1.11] | 0.44 | 0.09 |
| H, upper channel | 3.3e6 | — | 0.991; 0.949 | — | — | — |
| H, lower channel | 1.3e6 | — | 0.999999; 0.9996 | — | — | — |

The H rows at dt = 2.5e-3 agree to 3 digits.

### 0c. The collapsed state's losses, and signal per force call

**Table 4.** Whole paths from A, 2e4 per source, scored at the exact state and at the collapsed state (upper channel walled).
- "Touched" is the share of paths that cross the cut in the walled channel.
- Calls to 3σ = 9 × 1,000 × Var(Δℓ)/mean(Δℓ)², with Δℓ the per-path loss gap, collapsed minus exact. "Route" is the route penalty r²; "Var δ" is (δ − mean δ)².
- The two loss columns give the collapsed state's mean loss against the exact state's on the same paths.
- Compare the collapsed-state rows (its own forward, its data paths) with the outside sources below them.

| toy | source | touched | route: loss collapsed / exact | route: calls to 3σ | Var δ: collapsed / exact (nats²) | Var δ: calls to 3σ |
|---|---|---|---|---|---|---|
| R | collapsed forward | 0 | 0.0042 / 0.0023 | 2.6e7 | 0.1042 / 0.1042 | 1.6e10 |
| R | data paths, collapsed reversal | 1e-4 | 0.0036 / 0.0023 | 1.3e7 | 0.0940 / 0.0934 | 7.6e7 |
| R | hot, β 1.5 | 0.029 | 45 / 0.008 | 1.1e6 | 1.50 / 0.12 | 1.6e6 |
| R | exact forward | 0.029 | 35 / 0.0024 | 9.9e5 | 1.44 / 0.105 | 1.1e6 |
| R | data paths, exact reversal | 0.031 | 35 / 0.0022 | 1.0e6 | 1.47 / 0.092 | 1.0e6 |
| R | composites, pass seeds (9,360 of 20,000 kept) | 0.94 | 2,903 / 0.025 | 1.8e4 | — | — |
| H | collapsed forward | 0.0011 | 0.139 / 0.109 | 5.1e6 | 0.288 / 0.251 | 3.4e7 |
| H | data paths, collapsed reversal | 0.0012 | 0.162 / 0.110 | 1.1e7 | 0.277 / 0.239 | 8.3e6 |
| H | hot, β 1.67 | 0.069 | 577 / 0.23 | 5.5e5 | 8.1 / 0.32 | 5.7e5 |
| H | exact forward | 0.122 | 1,048 / 0.10 | 3.1e5 | 14.6 / 0.24 | 4.3e5 |
| H | data paths, exact reversal | 0.118 | 1,102 / 0.10 | 2.9e5 | 14.8 / 0.24 | 4.1e5 |
| H | composites, saddle seeds (6,896 of 20,000 kept) | 0.54 | 9,134 / 0.15 | 3.5e4 | — | — |

- **Composite cost.** The composite rows count N calls per kept composite. Adding the dropped shots' backward halves (at most N/2 calls each) raises calls to 3σ to at most 2.9e4 (R) and 6.7e4 (H).
- **B fractions** of the sources: R collapsed forward 0.0553, its data paths 0.0594, hot 0.0304; H 0.5006, 0.4962, 0.0769.

**Table 5.** Seeded pieces of L steps, 2e4 per cell. Calls to 3σ = 9 × L × Var(Δℓ)/mean(Δℓ)², with Δℓ the tied segment residual² at the collapsed state minus that at the exact state.
- Physics pieces are same-σ shots from the disc. Forward pieces use the collapsed forward from the same disc.
- The exact-state segment loss (the floor) rose with L: R pass 0.0012 to 0.011, H saddles 0.0054 to 0.042, H wall 0.0012 to 0.036.
- Compare the physics and forward columns within a row, and the calls with Table 4.

| toy, seed disc (distance to the wall) | L (steps) | physics: touched | physics: calls to 3σ | collapsed forward: touched | collapsed forward: calls to 3σ |
|---|---|---|---|---|---|
| R pass (on it) | 25 | 0.635 | 595 | 0.097 | 4.5e3 |
| R pass | 100 | 0.762 | 2.5e3 | 0.107 | 1.4e4 |
| R pass | 250 | 0.792 | 7.8e3 | 0.103 | 3.7e4 |
| R pass | 500 | 0.796 | 2.1e4 | 0.105 | 7.3e4 |
| R gap (about 0.6 along the arc) | 25 | 0.001 | 5.9e5 | 0 | 1.4e10 |
| R gap | 100 | 0.023 | 9.9e4 | 0 | 6.6e6 |
| R gap | 250 | 0.050 | 1.4e5 | 0.001 | 4.7e6 |
| R gap | 500 | 0.054 | 2.8e5 | 0.001 | 1.0e7 |
| H saddles (about 0.6) | 25 | 0.031 | 1.8e4 | 0.001 | 9.8e4 |
| H saddles | 100 | 0.285 | 8.3e3 | 0.005 | 1.5e5 |
| H saddles | 250 | 0.427 | 9.9e3 | 0.007 | 3.8e5 |
| H saddles | 500 | 0.440 | 1.8e4 | 0.007 | 5.8e5 |
| H wall (on it) | 25 | 0.778 | 420 | 0.096 | 2.4e3 |
| H wall | 100 | 0.932 | 1.2e3 | 0.108 | 7.9e3 |
| H wall | 250 | 0.969 | 2.5e3 | 0.109 | 1.8e4 |
| H wall | 500 | 0.973 | 5.1e3 | 0.107 | 3.9e4 |

When the touching samples' loss is much larger than the floor, calls to 3σ is set mainly by the touch share: about 18 × L / touched for a gap with a coefficient of variation near 1. For R pass at L = 25 this predicts 709, against 595 measured.

### 0d. Exponential random horizon, 1D double well

**Table 6.** Exact dense-kernel solve of the geometric horizon (`stage0d.py`) on the 1D toys' well (6.3 kT barrier), dt = 2e-3, 1,481 nodes.
- The fixed-horizon KL uses the same kernel at the physical mean horizon.
- The barrier region is |x − x_saddle| < 0.3.
- The rows at dt = 4e-3 (741 nodes) agree to 3 digits.
- Reference for the stop share and the stop ratio at A: the OU check in the memo (§3.6), 0.86–0.96 and about 2e-4.

| mean physical horizon (γ) | KL(π‖p_γ) (nats) | fixed-T KL (nats) | stop share of path KL | stop probability ratio at A | biased / physical mean horizon | stop-law mass in the barrier region (π's) | share of the move KL in the barrier region |
|---|---|---|---|---|---|---|---|
| 2 (0.5) | 0.2353 | 0.2455 | 0.075 | 0.89 | 2.23 / 2.0 | 0.0035 (0.0035) | 0.49 |
| 5 (0.2) | 0.1456 | 0.1429 | 0.048 | 0.91 | 5.42 / 5.0 | 0.0035 (0.0035) | 0.60 |

## Trends

- **The collapsed states hid the wall from their own paths.** On the collapsed state's own forward paths and its data paths, the walled channel was touched in 0–0.12% of paths, and the route penalty and Var δ sat within 0.06 of the exact state's values. Seeing the wall at 3σ from these sources took 1.3e7 calls or more on R (12× the hot paths) and 5.1e6 or more on H (9× the hot paths).
- **Ranking of sources, both toys.** The order by calls to 3σ was roughly as follows, from cheapest (neighbouring ranges overlap):
  1. physics pieces seeded on the wall: 420–2.1e4;
  2. physics pieces seeded 0.6 from it (H saddles): 8.3e3–1.8e4;
  3. composites from the pass discs: 1.8e4–3.5e4 (≤ 2.9e4–6.7e4 counting dropped shots);
  4. hot paths: 5.5e5–1.1e6;
  5. the exact state's own forward and data paths: 2.9e5–1.1e6;
  6. gap-disc pieces on R: 9.9e4–5.9e5;
  7. the collapsed state's own paths.
- **Piece length.** For seeds on the wall, calls to 3σ rose with L (25 cheapest). For H's saddle seeds, 0.6 away, L = 100–250 was cheapest and L = 25 touched 3%. On R's gap disc, no length touched more than 5.4%.
- **Forward pieces.** The collapsed forward rolled from the same discs touched 0–11% and needed 3.5× to 2.4e4× the calls of physics pieces from the same disc and length.
- **Composites.** 53% (R) and 66% (H) of two-way shots did not reach A's core in time and were dropped.
- **Step-size floor.** Var δ at the exact control halved with dt on both toys. The bridge width added 0.058–0.068 nats² over the exact width at the trainer's dt, against 0.70 × (sum of A's curvatures) × dt = 0.064 (R) and 0.077 (H).
- **CV readout.** Along B-landing paths in the transition region, the exact bias was parallel to the finite-horizon committor gradient (10th-percentile cosine ≥ 0.9986), with size σ²|∇log q_B| to a median ratio of 1.02–1.03. Against the stationary committor the cosine was as close on the ring and lower in H's upper channel, the one with the intermediate minimum (10th percentile 0.949). The region held 9–18% of the B-landing paths' points and 44–62% of their Σ|u*|²dt.
- **H bias cost.** The exact control's bias cost exceeded the grid KL by 2.2% at dt = 5e-3 and 1.8% at 2.5e-3, while split and B fraction stayed within 1.4 SE.
- **0d.** On the double well, 5–8% of the minimum path KL went into stop decisions, against 86–96% on the OU check. The exponential horizon's cost was within 0.011 nats of the fixed horizon's at the same mean length.

## Not covered

- **No training.** The signals are loss gaps at two fixed states, not gradient steps. Whether a trainer moves off the collapsed state is Stage 1's question.
- **The wall.** It is one grid node wide, so the losses of touching samples reflect its sharpness. Calls to 3σ follow mainly the touch share (see Table 5's note), which does not depend on the wall's shape.
- **The tied G.** Segments are scored with each state's exact log h. A learned G, its anchoring error, untied segments and their gradients were not represented.
- **Seeds.** They are oracle discs at known saddles or on the wall; no saddle search or NEB was run, and its cost (memo Table 5, about 1e3 calls per pass) is not added.
- **Composites.** The bridge into A's core is the bare OU pin, not a learned helper. There was one seed time per 5,000-seed chunk (4 per toy).
- **Scope.** Only the upper channel was walled, at one β and one T per toy. Rc, the tilted ring, was not run. Hot paths ran at one β each.
- **Grid.** Spacing was 0.02 for 0b and 0c; halving it moved H's split by 7e-4 in `tests.md`. The H bias-cost excess shrank only about 20% when dt halved; its source was not traced.
- **CV readout.** It reads the exact u*, not a trained forward's bias.
- **0d.** 1D only: one well, two γ, one start.
