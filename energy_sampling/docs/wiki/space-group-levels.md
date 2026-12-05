# Space-group levels across lattice families

*Drift: **T** (theory). Verified against commit `2360c1ad` (mxtaltools `9e19516e`), 2026-11-30. Sources at the end.*

A conditional run over several space groups learns one level per condition, $L(m, g) \approx \log Z(m, g)$, and `models/group_draw.py::level_group_logits` reads it for a molecule $m$ under each candidate group $g$. The policy's space-group distribution is $p(g \mid m) = \mathrm{softmax}_g L(m, g)$. This page is about one question: on what scale the levels of different groups sit, why groups of different lattice families are not on a common scale, and how `models/group_draw.py::centered_group_logits` turns the levels into group shares without needing one. How the level is trained, and its bias while the flow is unconverged, are on [z-calibration](z-calibration.md) and [conditional-route](conditional-route.md); the cell domains each group's chart covers are on [cell-fundamental-domains](cell-fundamental-domains.md).

## The measure each level integrates

On the FD coordinate route (`cfg:energy_config.crystal_coordinates` `fd`) the reward of a chart point $s$ is $\log R = -E/T + \log \rho_{\mathrm{ref}}(s)$: `energies/molecular_crystal.py::MolecularCrystal.generator_energy` sets the Jacobian term to $-T$ times the row's `fd_log_reference`, the log density of the reference measure relative to Lebesgue measure on the chart. With `cfg:energy_config.energy_reference` null the level of a converged flow is therefore

$$L(m, g) = \log Z_g, \qquad Z_g = \int_{\mathrm{FD}_g} e^{-E/T}\, d\mu_g,$$

over the group's fundamental domain, which holds each crystal once (`mxtaltools/crystal_fd/measure.py::images_per_crystal`, domain `fundamental`). The measure is the product `mxtaltools/crystal_fd/measure.py` defines,

$$d\mu_g = \mathrm{Haar}(dR) \times V\, d^{k}t \times \mu_{\mathrm{cell}}(dc).$$

- **Pose.** Normalised Haar measure on the orientation, and Lebesgue measure on the $k$ fractional centroid coordinates that are not continuous origin shifts, times the cell volume $V$ (a centroid coordinate along a polar axis integrates to 1 over its period). In every group the block is dimensionless apart from one factor of $V$, which depends on the cell; $k = 3$ in the four groups sg 2, 14, 19 and 61, none of which has a polar axis.
- **Cell.** The `latent_v1_lebesgue` measure, flat in each free log length and each free angle (radians) of the group's lattice family, with no factor for a length or angle the family fixes (`mxtaltools/crystal_fd/measure.py::log_cell_density` returns 0 for it). The free counts per family (mxtaltools `LATTICE_TYPE`) are: triclinic 3 lengths and 3 angles, monoclinic 3 and 1, orthorhombic 3 and 0, tetragonal and hexagonal (trigonal and R groups on hexagonal axes) 2 and 0, cubic 1 and 0.

## Why levels of different families are not comparable

The cell block integrates over as many coordinates as the family has free ones, so $Z_g$ carries the conventions of those coordinates: the angle unit for each free angle, and the base of the logarithm for each free length (a measure per $\log_{10}$ length differs from one per natural-log length by $\ln 10$ per free length). Measuring the angles in degrees instead of radians multiplies the cell measure by $180/\pi$ per free angle:

$$\log Z_g \;\to\; \log Z_g + n_{\mathrm{ang}}(g) \log(180/\pi).$$

Between a triclinic and an orthorhombic group the difference of levels moves by $3 \log(180/\pi) \approx 12.1$ nats, between monoclinic and orthorhombic by $4.05$ nats, and $p(g \mid m)$ moves with it, while no crystal has changed. Families with the same free lengths differ only through the angle convention; families with different numbers of free lengths also differ through the length convention.

## The per-molecule quantity

Write the integral over the cell last: $Z_g = \int \mu_{\mathrm{cell}}(dc)\, Z_g(c)$, with $Z_g(c)$ the pose integral at fixed cell, including the factor $V(c)$. $Z_g(c)$ carries one factor of volume in every group and no cell-coordinate convention.

A crystal of $N$ molecules has one cell and $N$ copies of the asymmetric unit's pose freedom. Taking the $N$ pose integrals as independent at fixed cell (an approximation: in a crystal the copies couple through their contacts), its configurational integral is $\int dc\, Z_g(c)^N$, and by Laplace's method

$$\frac{1}{N} \log \int dc\, Z_g(c)^N \;\to\; \log Z_g(c^\star), \qquad c^\star = \arg\max_c Z_g(c),$$

as $N \to \infty$: under that approximation the cell contributes no per-molecule entropy. The level $L(m, g)$ is the $N = 1$ integral and includes the cell's spread.

For one basin, Laplace's method in the cell alone, with the cell Hessian approximated as diagonal, gives

$$Z_g = Z_g(c^\star) \prod_{i \in \mathrm{free}(g)} \sqrt{\frac{2\pi T}{k_i}} \,\big(1 + O(T)\big),$$

where $k_i$ is the curvature of $-T \log Z_g(c)$ along free cell coordinate $i$ in the measure's units (energy per log length squared, or per radian squared); at low $T$ it is the curvature of $E$ with the pose relaxed. Removing each free coordinate's thermal width,

$$\tilde L(m, g) = L(m, g) + \sum_{i \in \mathrm{free}(g)} \kappa_i, \qquad \kappa_i = \tfrac{1}{2} \log \frac{k_i}{2\pi T},$$

leaves $\log Z_g(c^\star)$, which carries no cell-coordinate convention. Under a change of angle unit by a factor $u$, $L$ gains $n_{\mathrm{ang}} \log u$ and each angular $k_i$ becomes $k_i / u^2$, so $\kappa_i$ loses $\log u$ and $\tilde L$ does not move. With one $\kappa$ per coordinate kind,

$$\tilde L(m, g) = L(m, g) + n_{\mathrm{ang}}(g)\, \kappa_{\mathrm{ang}} + n_{\mathrm{len}}(g)\, \kappa_{\mathrm{len}}.$$

For groups with the same number of free lengths (sg 1 to 74, three each) the $\kappa_{\mathrm{len}}$ term shifts every group of a molecule equally and leaves $p(g \mid m)$ unchanged, so only $\kappa_{\mathrm{ang}}$ separates them.

A group with several basins sums $Z_g(c^\star_b) \prod_i \sqrt{2\pi T / k_{i,b}}$ over its basins $b$, each with its own optimal cell and curvatures; one $\kappa$ per coordinate kind replaces the per-basin widths by a common one.

Every group's measure is a slice: a crystal of the group, displaced away from its symmetry, is a crystal of a lower-symmetry group with more independent molecules, and those displacements are outside $\mu_g$. Both the derivation and the code compare groups within their own slices.

## What the code does

The code does not estimate $\kappa$. It removes every per-group constant at once by centring each group's level on a reference panel and supplying the group-average preference from a baseline distribution $b$:

$$p(g \mid m) = \mathrm{softmax}_g \big[\log b_g + L(m, g) - \mu_g\big], \qquad \mu_g = \frac{1}{|\mathcal R|} \sum_{r \in \mathcal R} L(r, g),$$

over a fixed panel $\mathcal R$ of molecules read from the same checkpoint. The odds of $g$ against $h$ are $b_g / b_h$ times the molecule's $Z(m, g) / Z(m, h)$ over the panel's geometric mean of that ratio, so $p(g \mid m)$ does not move under $L(m, g) \to L(m, g) + a_m + c_g$. A molecule whose levels equal the panel means gets $b$.

- `models/group_draw.py::centered_group_logits` returns $\log b_g + L(m, g) - \mu_g$ from the levels, the panel means and $\log b$; it raises on mismatched lengths or a non-finite panel mean, and a $-\infty$ entry of $\log b$ excludes a group.
- `eval/day_bench/level_panel.py::main` builds the panel file of one checkpoint: the levels of a seeded sample of the prior's molecules with a training-split anchor row, under every group the checkpoint was trained on, with their means and standard deviations.
- `eval/day_bench/protocol_model.py::group_shares` with weights `level` uses the panel file (`eval/day_bench/level_panel.py::read_panel` refuses one built from another checkpoint or another group list) and takes $b$ as the CSD frequencies of the population renormalised over the checkpoint's groups.

The trainer does not call it: `train.py::Modeller._level_group_draw` and `train.py::Modeller.log_zsg_panels` read the uncentred levels, and `eval/sg_readouts.py::ZSG_CAVEAT` captions those panels.

## What the centring removes and what it keeps

- Removed: anything constant per group over molecules. That includes the cell-coordinate convention ($n_{\mathrm{ang}} \log u$ for an angle unit $u$, $n_{\mathrm{len}} \log$ base for the lengths), a cell-width correction with one $\kappa$ per coordinate kind, and the panel-average unconverged gap $\mathrm{KL}_g$.
- Removed with it: the model's own group-average preference, which $b$ replaces. The result cannot test whether the model's group thermodynamics are right on average.
- Kept: the molecule-to-molecule variation of everything in the level. Besides $\log Z_g(c^\star)$, that is the variation of the cell widths $\kappa_i$ (one value per molecule and basin in the derivation above) and of the unconverged gap $\mathrm{KL}_g(m)$; a molecule the flow fits worse than the panel's average in one group looks less favourable in it.
- Not invariant to a scale: $L \to \beta L$ changes $p(g \mid m)$. The level differences scale as $1/T$ at fixed energies, so the sharpness of $p(g \mid m)$ is the Boltzmann one only when $E/T$ is in physical units at the physical temperature.

## Owner choices

*No owner decision recorded yet. Three buckets: bullets bitten, design choices, priorities.*

## Config keys

None. `cfg:energy_config.crystal_coordinates` selects the FD route the measure above belongs to, and `cfg:energy_config.energy_reference` null leaves the level unreferenced; no key reads the correction.

## Could be tooling

A per-molecule $\kappa$ from the relaxed-pose curvatures at each group's lowest known structure, which would remove the cell-width variation the centring keeps.

## Sources

`energy_sampling/models/group_draw.py`, `energy_sampling/eval/day_bench/level_panel.py`, `energy_sampling/eval/day_bench/protocol_model.py`, `energy_sampling/energies/molecular_crystal.py`, `energy_sampling/eval/sg_readouts.py`, `energy_sampling/train.py`, `mxtaltools/crystal_fd/measure.py`, `mxtaltools/constants/space_group_info.py`; `energy_sampling/tests/models/test_group_draw.py` for the invariance under per-molecule and per-group constants and the odds identity.
