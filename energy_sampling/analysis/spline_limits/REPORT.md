SPLINE LIMITS vs REAL CRYSTAL ROWS (2026-12-02)
Observation, not policy. Delegated analysis; nothing committed. Every floor is KL(p||q) of the best 1-D fit of ONE
spline row to a known density: an UPPER BOUND on what the crystal NF's row can do (crystal settings: 32 bins,
bin-height floor 1e-7, tied knot slopes factor 2, bin-width floor _MIN_BIN 1e-3 = 0.002 latent units).
Widths are Gaussian sigma in latent units (the row interval is [-1, 1]; fraction of interval = sigma / 2).
Full tables: out/tables.txt. Figures: fig/.

TOPLINE
The real target landscape sits well inside what 32 bins can do. The spline has one real limit, the bin-width floor:
it stops basins narrower than ~0.001 latent and adds 0.001-0.002 nats per row for basins narrower than ~0.005. The
rows that break it are prebuilt dataset rows, not the target: tight clusters of anchors and point masses piled
against a bounded wall. Adding bins does not fix those.

FINDINGS
1. Limits at 32 bins (Part A, crystal settings; each "N_max" is a lower bound because the floors are upper bounds).
   - Count, separated Gaussian basins: N_max = 8 for <= 0.005 nats and 4 for <= 0.001 at sigma 0.02; 8 and 2 at
     sigma 0.005; 4 and 0 at sigma 0.0025. Rule: about 3-4 bins per basin. 16 bins handles 4 / 2 basins; 64 bins
     handles >= 16 basins at sigma 0.02, and 16 basins at sigma 0.005 (<= 0.005 nats).
   - Width (X_min): one basin stays <= 0.005 nats down to sigma 0.00125 (0.0022 nats). It fails at 0.0006 (0.0072)
     and at 0.0003 (0.059), the same at every bin count from 16 to 64. Four basins fail at 0.00125 (0.040).
     For <= 0.001 nats you need sigma >= ~0.01. At sigma 0.005-0.00125 the floor is 0.001-0.002 nats and not
     monotone in bins (64 bins is often worse than 16), so it is partly an optimiser effect.
   - Internal detail: sub-basins (sigma 0.003, spacing 0.008) on a broad basin cost about 0.5-2 bins each for
     <= 0.005 nats and about 1-3 bins each for <= 0.001. Four big basins with 8 sub-basins each (32 sub-basins):
     32 bins gives 0.0033 nats, 64 bins 0.0004. Skewed and flat-topped bumps are no harder than Gaussians.
   - Wall pile-up: a point-like mass m against a bounded wall costs about 0.21 m nats (width 0.0005) or 1.6 m nats
     (width 0.0001). That cost is the same at 32 and 64 bins (m 0.16: 0.034 / 0.034 at width 0.0005).

2. The narrow-basin floor belongs to the spline's bin-width floor (_MIN_BIN), not to the optimiser. This settles
   open item 2 of analysis/spline_floor.
   Floor at 32 bins, one basin (nats per row, upper bound, one fit per cell; base = crystal settings):
     sigma     base    more effort  free slopes  tied factor 8  width floor 1e-4  width floor 1e-5
     0.005     0.0012  0.0007       0.0059       0.0040         0.0002            <1e-4
     0.0025    0.0019  0.0017       0.0085       0.0160         0.0004            <1e-4
     0.00125   0.0022  0.0029       0.0133       0.0182         0.0019            0.0009
     0.0006    0.0072  0.0070       0.0108       0.0051         0.0048            0.0045 (0.0013 with more effort)
     0.0003    0.0593  0.0593       0.0622       0.0620         0.0018            0.0007
   More effort means 29 starts, 500 Adam steps and LBFGS 5000 on 6 starts. Free slopes means untied knot slopes.
   The width floor was set at runtime on the library's module global; no library file was edited. Each fit ran on a
   grid with step <= half the smallest allowed bin and was checked on an 8x finer grid.
   - Lowering the width floor 10x removes the floor. More effort leaves it in place. Free slopes and a looser tie
     make it worse (they are harder to optimise).
   - With 4 basins of sigma <= 0.0006, even width floor 1e-5 stays at 0.003-0.03 nats. Those fits are
     optimiser-limited.

3. Every MIPCAS energy-scan slice is far inside the 32-bin region (Part C, the owner's 1-D scans). Setup: 8 anchors
   spread over the prior (farthest-point sampling from the lowest-energy one), 12 rows each, 4,000 + ~3,000-15,000
   points per slice. Each slice is scored with mk_dev's eLJ (MolecularCrystal.batched_analyze_crystal_batch, total
   energy including the Jacobian and penalties) and gives a density exp(-E/kT) with kT 2.5 kJ/mol. All of it ran on
   CPU; the GPU was not used.
   - Each slice has 1-3 basins. The narrowest sigma is 0.0068 (row 10); most are 0.01-0.08, i.e. 3.4-40x the
     width floor.
   - No basin has internal structure: no extra density peak with a barrier >= 0.05 kT on any slice.
   - Worst floor over the 8 slices of each row: <= 0.0002 nats at 32 bins, <= 0.0013 at 16 bins.
   - Rows 7 and 8 (centroid y and z) show two equal basins 1.0 apart on nearly every slice: the half-cell
     translation image.
   - Rescored anchors sit ~1.2 kJ/mol above their stored energies, and slice minima lie up to 1.65 kJ/mol below the
     anchor. Cause: the prior was built with a hard cutoff, while mk_dev uses lj_envelope 1.0. The prior's own
     identity check names that as the only difference.

4. The target's flow-order conditionals also fit at 32 bins (Part B'). A slice is only the conditional on ALL other
   rows, so I also modelled p(x_j | x_<j) directly. Model: one Gaussian blob per MIPCAS anchor (4,012), with each
   row's width set to the median own-basin sigma from the slices (0.010-0.057) and the half-cell image on rows 7-8.
   Exact conditionals at 24 draws.
   - Up to 10 basins (row 7), narrowest sigma 0.0077.
   - Worst 32-bin floor: 0.0036 nats, on Boltzmann-weighted row 7 (inside 0.005, outside 0.001). Everything else
     is <= 0.001. Row 7 at 64 bins: 0.0002.
   - Caveat: the slice widths are conditional on all other rows, so the model is if anything too sharp. The
     Boltzmann weights use the stored anchor energies and assume every basin has the same volume.

5. The prebuilt data rows are where the spline really falls short. These are the MLE rows, not the target (Part B:
   KDE of the data, bandwidth by held-out likelihood). At 32 bins the worst fitted density per row exceeds
   0.005 nats on:
   - MIPCAS anchors: rows 4-8, 10 and 11 (0.007-0.064).
   - MIPCAS children (the MLE rows): rows 6, 7, 8, 10, 11 (0.007-0.069).
   - Acridine anchors in all 8 images (what train.py loads): all 10 live rows (0.006-0.26).
   64 bins leaves most of these above 0.005 (MIPCAS anchors row 6: 0.050; acridine row 7: 0.17). There are two
   causes, both below the width floor:
   (a) Point masses at a bounded wall. MIPCAS anchors row 6 (centroid x): 16% within 5e-4 of +-1, 3.1% exactly at
       it; children 9.4% / 4.3%. Acridine row 7 (centroid y): 40% of anchors within 5e-4, 27% exactly at +-1. The
       circular centroid rows have smaller piles at the seam. My guess is that out-of-box centroids get clamped to
       the wall when the latents are built. I have not checked this.
   (b) Clusters of anchors with nearly equal values on one row (MIPCAS row 4: 34% of anchors in one cluster of
       sigma 0.003; many clusters with KDE sigma 0.0005-0.002, which is the bandwidth limit). Children are kicked
       by only 10^-2.5 to 10^-1.125 Angstrom, so they stay inside these clusters.
   Neither feature appears in the target slices: the thermal basins are 0.007-0.08 wide.
   The earlier MIPCAS "needs 32-64 bins on rows 7-8" (analysis/spline_floor) is the same data effect.

WHERE EACH REAL ROW SITS AND THE CHEAPEST FIX
Floors are the worst over each source's fitted densities, nats per row, upper bounds. The <= 0.005 and <= 0.001
columns say whether 32 bins meets that threshold.
  source                         rows      floor @32       <=0.005  <=0.001  cheapest fix
  MIPCAS energy slices (C)       all 12    <= 0.0002       yes      yes      none
  target model, flat (B')        all 12    <= 0.0009       yes      yes      none
  target model, Boltzmann (B')   row 7     0.0036          yes      no       fold the half-cell image out of rows 7-8
                                                                             (halves the basins), or 64 bins (0.0002)
  target model, Boltzmann (B')   others    <= 0.0007       yes      yes      none
  MIPCAS anchors/children (B)    6 (wall)  0.043-0.064     no       no       chart: no point mass at the wall
                                                                             (bins do not help: 64 bins 0.035-0.050)
  MIPCAS anchors/children (B)    4,5,7,8,  0.007-0.069     no       no       lower _MIN_BIN to 1e-4 (removes the
                                 10,11                                        sub-floor term in Part A); 64 bins only
                                                                              partly (0.0006-0.036)
  acridine anchors x8 (B)        0-11      0.006-0.26      no       no       as above; row 7 wall pile-up 40%
Acridine has data rows only (no energy scans), so its target-side position is not measured.

FIGURES (fig/)
  A1_count_sigma{0.02,0.005,0.0025}.png  floor vs basins, one line per bin count, 0.005 / 0.001 lines
  A2_width_N1.png, A2_width_N4.png       floor vs sigma, with the narrow-floor arms at 32 bins as markers
  A3_detail.png                          floor vs sub-basins per basin
  C_slices.png                           the 96 MIPCAS slice densities
  overlay_needs_vs_limits.png            real rows on the A1 map (a), the A2 map (b), and the (basins, sigma)
                                         region of 16/32/64 bins (c)

METHOD NOTES
- Fitter: analysis/spline_floor/spline1d.py, which calls the library spline (parity 4.7e-12 re-checked). Fits use
  13 standard starts, Adam, then LBFGS. KL is computed on a grid with >= 12 points per sigma. Narrow arms also run
  on a grid finer than half the smallest bin. A first pass at width floor 1e-4/1e-5 had exploited a coarse grid
  (negative KL); it was discarded and rerun.
- A1 at sigma 0.02 with N = 32 and 64 is overlapping (spacing < 4 sigma), so it is excluded from N_max. The
  separated-count limit at 32-128 bins comes from the A1n maps (sigma 0.005, 0.0025).
- Part B data KDEs pick their bandwidth by group-held-out likelihood: an anchor's children or a state's symmetry
  images stay on one side. A basin sigma close to h means the cluster is narrower than measured.
- Conditionals use one block in the chart's identity order (one-block unconditional 'auto' order).

COULD NOT DO / OPEN
1. Acridine energy scans were not run: the request named MIPCAS for Part C, and acridine scores on the old MACE
   model, not the eLJ route. Acridine appears only as data rows (Part B).
2. The wall-pile-up cause is untested: clamping in latent_params is my guess. Check it before changing the chart.
3. The data-row fix "lower _MIN_BIN" is shown only in 1-D. Lowering it in the NF (a library constant) is untested
   in training; tiny bins may also destabilise MLE.
4. Fits are single-seed per cell. Values near 0.001-0.002 at sigma <= 0.005 scatter by about +-0.001 between bin
   counts (optimiser).
