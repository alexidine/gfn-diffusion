# The ray kick: what it gets right, what it misses, and the ray as a sensor (2026-12-17, part 2)

*Observation and proposal, not policy. Continues `docs/research/flow_fill_dec17_interim.md` (the first fill-kernel
results). One seed throughout unless stated. Owner decisions and directions from this stretch are recorded in
`docs/wiki/row-store.md` (Owner choices). Run records: `D:/crystal_datasets/local_runs/flow_fill_dec17/README.md`,
`toy_ladder_oracle_dec17/README.md`, `ray_check_dec17/README.md`, `toy_ladder_ray2_dec17/README.md`.*

## 1. The fill grid, finished (seed 0)

The owner asked for one seed only, for a qualitative read. Outer-quarter coverage (1 = as good as 256 exact draws per
basin) and waste at 64 / 128 / 256 calls per basin, H3-24 with the real spline flow:

| kernel | MLE refits | TB refits | waste at 256 (MLE / TB) |
|---|---|---|---|
| production two-point ray | 0.20 / 0.35 / 0.58 | 0.18 / 0.34 / 0.57 | 9% / 9% |
| latent-gradient trial + production second point | 0.13 / 0.22 / 0.37 | 0.14 / 0.23 / 0.39 | 14% / 14% |
| random latent kick | 0.01 / 0.03 / 0.06 | 0.06 / 0.10 / 0.16 | 6% / 38% |
| latent residual gradient | 0.02 / 0.03 / 0.05 | not run | 6% |
| MALA (identity metric) | 0.00 / 0.02 / 0.08 | not run | 0% |
| exact draws (reference) | 0.34 / 0.61 / 1.00 | | |

What this showed:
- **The ray is the only kernel that fills.** Training on energies (TB) widened q enough to help the latent kick
  (0.06 to 0.16), but in the wrong shape: 38% of its calls landed above the window.
- **The TB fit drains 9-10 of the 72 basins from its start onward**, before any filling. MLE drains none.
- **Why MALA failed (a correction).** Parents are drawn uniformly from a store that grows from 65 to 321 rows per
  basin, so a row sits only about ln(321/65), roughly 1.6 steps, from the starting store. A diffusive kernel gets one
  or two steps out of the core. A kernel that jumps to the thermal shell in one step can fill it, and the ray does
  exactly that.
- **The stopping rule.** On the owner's revision it is read with the production ray as the bar. No model-informed
  kernel came close under either fit.

## 2. Why the ray works: exact in energy, wrong in angle

For a harmonic basin entered from its minimum, the ray's second point sits at exactly the drawn thermal energy,
whatever the anisotropy (outside commentary): r2 = sqrt(2 eps / kappa_u) gives E = eps. The coverage numbers match
that: at 64 / 128 / 256 calls (32 / 64 / 128 completed rays) the ray covers 0.18 / 0.34 / 0.57, against
0.18 / 0.34 / 0.61 for the same number of exact draws. That is one exact thermal draw per completed ray.

The direction is the weak part. A random direction in d dimensions has curvature close to the basin's mean
curvature, which the stiff axes dominate. So every ray gets a stiff-sized step, and the soft axes are starved. Measured
on outer-half rows, whitened by each basin's widths (a thermal draw puts 1x on every axis):

| where | share on the 3 softest axes | share on the 3 stiffest axes |
|---|---|---|
| H3-24 toy (72 basins, 24-D, widths 1-25) | 0.06x | 3.5x |
| real exp-6, 200 store anchors (9-12 coordinates) | 0.07x | 2.4x |

On exp-6 the width ratios (square root of the largest over the smallest curvature) are 9.5 / 16.3 / 33.5 at
p10 / median / p90, as anisotropic as the toy. Low dimension does not save the ray. 114 of the 200 anchors also have
1-2 slightly negative curvatures (median -0.5% of the largest): near-flat soft modes, or anchors (sharp-cutoff minima)
slightly off the minimum of the smooth-envelope energy. The NN-coverage readout is blind to this, because 3 of 24
axes barely move it. The harness now has an angular readout.

**Does the angle matter for training?** TB on H3-24 with kicks shaped by each basin's exact widths (an oracle),
against the ray, same start and config:

| run | final KL(p||q) | median abs ln(q/p) per basin | basins drained (q/p < 0.1) | p-mass in them |
|---|---|---|---|---|
| ray | 7.86 | 1.59 | 6 | 4% |
| oracle-shaped kicks | 4.71 | 0.55 | 6 | 15% |

Correct directions bought 3.1 nats and cut the per-basin mass error threefold. That is the ceiling for any direction
fix on this toy. The prediction that it would drain fewer basins was wrong. Owner: the angular deficit means "less
bang for our buck, per noising call", not starvation.

## 3. The ray's length on real exp-6 crystals, and the trial calibration

6,000 fresh production rays per setting were fired on the real exp-6 store: the trainer was built on CPU, the store
loaded with the sharp cutoff, then the energy switched to the 1.0 A envelope with anchors re-scored. Realised over
target rise of the second point (1 = the quadratic held):

| trial range (A) | within +-25% | median | above 2x | below 0.5x | trials above the window room |
|---|---|---|---|---|---|
| 0.10-0.40 (current) | 0.65 | 1.05 | 3.9% | 0.9% | 3% |
| 0.16-0.45 | 0.70 | 1.02 | 2.9% | 1.7% | 7% |
| 0.25-0.71 | 0.66 | 0.99 | 1.8% | 10.3% | 28% |

The error grows with the extrapolation r2/r1: the miss is about 7% when the second point lands inside the trial
distance and about 38% beyond 4x. Misses skew high, from stiffening walls. A trial that is too long measures the
curvature across a wall and makes the second point under-shoot. Sharp cutoff and envelope gave the same numbers here:
energies along these rays differ by at most 0.08 kJ/mol. Owner direction (recorded): calibrate the trial range as
part of the ray protocol. 0.16-0.45 A is best on this store; the config key is the owner's.

The owner's point on anharmonicity: a cubic fitted from the trial's force corrects the length along a direction but
not the direction itself.

## 4. Fixing the direction: what was tried

- **Regional Hessian from stored forces in a neighbourhood: shelved** ("another sinkhole of engineering effort").
  Neighbourhoods, metrics, regularisation, anharmonicity and upkeep are all needed, and force noise is worst along
  exactly the soft directions it exists to find.
- **A remembered length per anchor: dropped.** It is blind to direction.
- **One dimer rotation step, handed to the next ray.** Named in the literature as the dimer method's rotation
  (Henkelman & Jonsson 1999): v = u - (u.Hu / |Hu|^2) Hu, from the trial's force difference. The step size is the
  Barzilai-Borwein short step, and v is H-conjugate to u. Simple and robust, but on the toy it only doubles the
  soft-axis share (0.06x to 0.12-0.13x). Letting the parent keep v does not compound: repeated single steps zigzag,
  as the harmonic simulation predicted. Owner: rays must not converge onto one soft direction.
- **Lanczos-style (Rayleigh-Ritz on each lineage's last 48 secant pairs (u, Hu)): works**, but needed a second fix.
  The production second-point cap (3 x the trial's top radius) truncates rays along soft directions.

| arm (H3-24, 256 calls per basin) | cap | outer q4 | waste | soft-3 share | stiff-3 share | rays capped |
|---|---|---|---|---|---|---|
| random ray (production) | 3x | 0.58 | 8.8% | 0.06 | 3.56 | (0.8% on exp-6) |
| dimer step | 30x | 0.56 | 11.7% | 0.10 | 2.69 | 0% |
| Ritz directions | 3x | 0.49 | 3.9% | 0.20 | 2.58 | 60% |
| Ritz directions | 30x | 0.63 | 8.7% | 0.31 | 1.98 | 0% |
| exact-width directions (oracle) | 3x | 0.25 | 1.6% | 0.65 | 1.33 | 86% |
| exact-width directions (oracle) | 30x | 0.65 | 9.0% | 0.92 | 1.16 | 0% |

With the cap relaxed, the energy window bounds overshoot instead, and waste stays at about 9%. The owner's verdict
on the online Ritz buffer: still big engineering overhead (per-anchor state in the store and checkpoints).

**Owner's idea: use the search's own descent trajectories.** The store was built from thousands of descents with
stored gradients (`<run>_slim.pt`; `data_processing/store_forces.py` already matches rows to their descent states).
Late gradient descent runs along the slow, soft modes, so a descent's tail spans soft directions for free: L-BFGS's
memory at convergence, computed once at store build. Its bias is in which soft subspace gets found, not in the
curvatures measured within it. Patches: pool descents that end in the same minimum, keep only directions the Ritz
solve calls soft, and aim the random rays at the complement. Owner: one basin's bias does not matter across millions
of conditions, but anything deployed must be "basically bulletproof". The safe form proposed:
- a store column of up to k soft vectors per anchor, filled offline;
- a mixing rule: half the rays use a random combination of the vectors, the rest stay uniformly random;
- the ray keeps measuring its own length, so a wrong vector costs efficiency, never correctness;
- the cap is relaxed for soft-vector rays.

Correction from the owner: kicking from children is allowed (the Dec 16 sharpening permits append-only walkers) and is
useful for basin filling. Children would use their anchor's vectors.

## 5. Back to the goal: overfit detection and counterattack

The owner's reframing: fast local coverage is a proxy and a bonus. The goal is to detect overfit and counter it.
- **lambda is not a mass sensor.** lambda is the ray's ratio of energy curvature to model curvature, free with each
  ray. On the fill runs its per-basin median does not track ln(q/p) (Spearman -0.03 to +0.02). It read the MLE island
  (lambda about 0.1) and the over-wide TB fit (lambda 1.5-3) the right way round in aggregate. So it is a shape
  (local overfit) signal, matching the owner's Dec 16 split between mis-weighting and local overfit.
- **d_mass is not available on crystals.** It was the best mass sensor on the toy (Spearman 0.91-0.97 against
  ln q/p), but it needs each basin's curvature determinant.
- **The fresh-child level failed because of the kick kernel** (owner: "what got us in to all this mess"). Its sign
  flipped with narrow kicks and recovered with full-width probes.
- **The owner's proposal: a ray plus a second ray in a soft-ish direction as the sensor**, with N samples for N calls.
  A ray's second point always sits at the thermal energy along its direction, so reading the level there is a
  full-width probe built into the kernel. The second ray (along the dimer direction) reaches the soft directions,
  where islands hide, and each ray also gives lambda. Four calls per probe group give four rows, two level readings
  (mass) and two lambdas (shape).

**Test running now (`toy_ladder_ray2_dec17`):**
- **Setup:** `run.py` `fresh_probe_ray2` (commit 258df6cd) adds the two-ray probes as a readout only. Training is
  identical to the Dec 16 planted-failure parents: mis-weighted (sdW), narrow-kick (sdN) and healthy (sdH) stores.
  Seed 0, GPU at the 50% cap.
- **Truth:** per-basin ln(q/p) for mass, and t_true (q's spread over thermal) for narrowness.

Predictions, written before the runs:
- **Mis-weighted store:** the level ranks mass at Spearman >= +0.6, and lambda does not.
- **Narrow-kick store:** the level does not flip sign (> +0.3), and lambda tracks narrowness (Spearman with t_true
  > +0.5).
- **Healthy store:** median ln(lambda) is near 0.

**Result (read Dec 18; seed 0; per-basin Spearman over 72 basins, TB steps 5,000-12,000; mis-weighted run stopped
at its time bound at step 7,000):**
- **The level works, and it holds its sign where the old readings flipped.** Mis-weighted store: +0.67 to +0.76.
  Narrow-kick store: +0.40 to +0.82. On that same store the stored-row level reads -0.22 to -0.33 and the
  single-ray level -0.27 to -0.54.
- **Lambda carries no information.** Against narrowness on the narrow-kick store it reads -0.30 to +0.16 (target
  > +0.5). The median ln(lambda) is -0.41 to -0.49 in all three stores, the healthy one included, so it is a
  measurement offset rather than a signal.
- **A store-level alarm appears:** the 90th percentile of the level ends at 2.3-2.6 on the healthy store and 3.9-4.4
  on both failure stores. This is one seed.
- **Cost:** probe calls were twice the store-refresh calls. The probes were a readout only; their points were not
  stored as rows.
- **Correction:** the narrow-kick store never produced narrow models. TB restored every basin to within about 15% of
  thermal width, so the lambda null there says nothing about islands.

**Island test (Dec 18, `D:/crystal_datasets/local_runs/toy_ladder_island_dec18`):** widths and masses were planted
per basin, independently, by an MLE fine-tune on a planted mixture. Absolute widths came out mostly too wide, so this
is a relative-width test: about 20% of basins ended narrower than thermal. Spearman over 72 basins at fine-tune
steps 1,500 and 3,000:
- **The slope ranks narrowness and ignores mass.** Slope = shell shortfall minus centre shortfall. Against narrowness
  it reads +0.84 and +0.87; against mass, +0.21 and +0.16.
- **The centre reading alone nearly matches it at no extra energy call** (the minimum's energy is known): +0.84 and
  +0.86 against narrowness, +0.30 and +0.24 against mass.
- **The shell level alone loses its mass signal** when large width errors are present: +0.32 and +0.27.
- **Lambda sees width here**: +0.73 and +0.81, with the right sign. Its null in the two-ray battery is unexplained.

## 6. Housekeeping

- **The machine hard-froze at about 13:50 and rebooted at 14:04** during an unpaced GPU grid; the unclean shutdown was
  logged with no driver error. `flow_fill.py` now caps GPU duty per optimiser step and readout chunk (measured mean
  about 33-47%). The MLE start is paced at 50%. A memory cap of 0.25 crashed one toy run (OOM) and was rerun at 0.4.
- **Commits** (local, unpushed): `flow_fill.py` kernels and readouts (9940e65d through 302693d3 and the cap option),
  the wiki Owner choices (3aeaec67, 3d8264b9), and `toy_ladder` `fresh_probe_ray2` (258df6cd).
