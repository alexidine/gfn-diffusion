# P1 boxes

*Drift: **M** (mixed). Verified against commit `77b579f2` (mxtaltools `2e7578876`), 2026-12-11. Sources at the end.*

A P1 box is a periodic box holding $N$ rigid molecules with no imposed symmetry: space group $P1$ with $Z' = N$, every molecule placed on its own. This page covers how a known crystal is written as a P1 box (the *expansion*), the counting that relates the probabilities of a sampler over P1 boxes to per-molecule free energies of infinite crystals, the row layout that P1 training data, P1 searches and P1 analysis share, the loader from store files, and the identity and count-weight helpers. The space-group charts these boxes are compared with are on [cell-fundamental-domains](cell-fundamental-domains.md) and [asymmetric-unit-reduction](asymmetric-unit-reduction.md); the store files the loader reads are on [row-store](row-store.md).

## A crystal in a box of N molecules

Let crystal $A$ have $Z_A$ molecules in its primitive cell (its smallest repeat; for a centred space group fewer than the conventional cell holds). $A$ fits a box of $N$ molecules only if $Z_A$ divides $N$, and then the box holds $k = N / Z_A$ primitive cells. The box lattice, the lattice of the box's repeats, must be a sublattice of $A$'s lattice of index $k$. There are

$$a(k) = \sum_{d \mid k} d\, \sigma_1(d), \qquad a(1)=1,\ a(2)=7,\ a(3)=13,\ a(4)=35,\ a(8)=155,$$

of them, with $\sigma_1(d)$ the sum of the divisors of $d$ (`p1_expansion.py::n_box_lattices`). `p1_expansion.py::sublattice_bases` lists each once as a lower-triangular column Hermite normal form $H$ (diagonal $(a,d,f)$ with $adf = k$, $0 \le H_{10} < d$, $0 \le H_{20}, H_{21} < f$). Each is a different box shape holding the same crystal.

`p1_expansion.py::primitive_content` reads the centring from the operators themselves: the operators whose rotation part is the identity are the centring translations, so $Z_A$ is the number of operators over the number of centring translations, and a primitive basis $B$ (its columns in the conventional fractional coordinates) comes from a Hermite reduction of the integer lattice spanned by the conventional axes and the centring vectors (denominator 6, which covers C, I, F and R in hexagonal axes).

`p1_expansion.py::expand_params` builds the box on lattice $B H$, puts that lattice in its tri_niggli reduced basis with `crystal_fd/ops.py::triclinic_basis` (the triclinic convention of [cell-fundamental-domains](cell-fundamental-domains.md)), and maps every molecule of the crystal into it: each operator image of the first molecule, under each of the $k$ coset representatives of the primitive lattice modulo the box (the points $0 \le x_i < H_{ii}$ in primitive coordinates), wrapped into the box and merged where two coincide modulo the box. A molecule's pose is $R\,\mathrm{diag}(\chi,1,1)$, with $R$ the rotation of its rotation vector and $\chi = \pm 1$ its hand; $T_{fc}$ is a cell's fractional-to-Cartesian matrix in the MXtalTools frame (first cell vector along $x$, second in the $xy$-plane). An operator $(W, w)$ moves a centre $f$ to $W f + w$ and a pose to $T_{fc} W T_{fc}^{-1} R\,\mathrm{diag}(\chi,1,1)$, as `crystal_ops.py::MolCrystalOps._transform_aunit_params` does; the new cell's frame is reached by the rotation $\Theta = T_{fc}^{\text{new}} V^{-1}$, with $V$ the new lattice vectors in the old frame; `zp_doubling.py::proper_rotvecs` splits each pose into a canonical rotation vector and a hand. Molecules come out in operator order, then translation order. `p1_expansion.py::expand_rows` does the same for many crystals of one space group and setting without building a crystal object per row, and `p1_expansion.py::expand_crystal` builds the P1 `MolCrystalData` and, by default, checks it with `p1_expansion.py::expansion_deviation`: every atom of the P1 unit cell must lie within a tolerance (default $10^{-3}$ Angstrom) of an atom of the same element of the parent crystal, and no two P1 atoms may lie within 0.1 Angstrom of each other modulo the box. The box holds $N$ times the molecule's atoms in $k$ primitive volumes, the number of the parent's atoms in that volume. A parent with $Z' > 1$ is refused.

`p1_expansion.py::reduce_p1_rows` puts any P1 box (a search output, a model draw) in its reduced basis with the crystal unchanged: a basis change $C$ (new vectors $=$ old vectors times $C$) maps a centre to $C^{-1} f$, wrapped, and a pose to $\Theta$ times the pose.

## Counting: from box probabilities to per-molecule free energies

The ensemble is $N$ labelled rigid molecules, $N_+$ of one hand and $N_-$ of the other, in a periodic box with cell matrix $h$ (columns the box vectors) and volume $V = \det h$, at temperature $T$ and pressure $P$, with $U$ the total energy of the box. Integrating out momenta (a factor $c$ per molecule) and writing positions as $r = h s$,

$$Q_h = \frac{c^N}{N_+!\,N_-!}\, V^N \!\int ds\, d\Omega\, e^{-\beta U}, \qquad Q = \int_{\text{reduced } h} d\mu(h)\, e^{-\beta P V} Q_h .$$

Restricting $h$ to one basis per lattice is exact when $d\mu$ is unchanged by a change of basis $h \to h M$; the volume element of the metric $G = h^{\mathsf T} h$ times any function of $V$ has that property (the map $G \to M^{\mathsf T} G M$ on symmetric $3 \times 3$ matrices has Jacobian $|\det M|^{4} = 1$), a flat measure on $(a,b,c,\alpha,\beta,\gamma)$ does not. A polymorph $A$ is the region $R_A$ of states whose periodic repeat is $A$; with $Q_A$ the integral over it, $p_A = Q_A / Q$ and, for two polymorphs of the same $(N, N_+, N_-)$,

$$G_A(N) - G_B(N) = -k_B T \ln (p_A / p_B),$$

with no counting factor. While molecules keep their sites, $R_A$ is a union of disconnected copies, each fixed by a choice of box lattice ($a(k)$ choices) and of labelling, the assignment of labels to sites with each label on a site of its own hand ($N_+!\,N_-!$ choices). The proper space-group operations of $A$, taken modulo the box lattice, number $\sigma_A = k\,|\mathrm{Rot}_A|$, with $|\mathrm{Rot}_A|$ the proper rotations of $A$'s point group; two choices give the same copy when one of these operations maps one onto the other, and only the identity maps a choice onto itself, so each copy arises from $\sigma_A$ of the $a(k)\,N_+!\,N_-!$ choices. Improper operations map a labelled state to its mirror image, a different state. With $q_L$ the integral of $d\mu(h)\,ds\,d\Omega\,e^{-\beta PV} V^N e^{-\beta U}$ over one copy on box lattice $L$ (every labelling gives the same value) and $\bar q_A$ its mean over the $a(k)$ box lattices, the labellings cancel the prefactor $1/(N_+!\,N_-!)$:

$$Q_A = \frac{c^N}{N_+!\,N_-!} \cdot \frac{a(k)\,N_+!\,N_-!}{\sigma_A}\, \bar q_A = c^N\, n_A\, \bar q_A, \qquad n_A = \frac{a(k)}{k\, |\mathrm{Rot}_A|} .$$

Defining the per-molecule free energy $g_A$ of the infinite crystal as the limit over boxes that grow in every direction, and the finite-size remainder $\varphi_A$ by $-k_B T \ln(c^N \bar q_A) = N g_A + k_B T \varphi_A$,

$$\frac{N (g_A - g_B)}{k_B T} = -\ln\frac{p_A}{p_B} + \ln\frac{n_A}{n_B} - (\varphi_A - \varphi_B).$$

$\varphi_A$ holds the $\ln N$ terms of the free translation and the volume fluctuations, the vibrations a box can carry (each box lattice samples its own wavevector grid), and box lattices that stay one primitive cell thick in some direction at every $k$, whose free energy per molecule does not converge to $g_A$.

`p1_expansion.py::rotation_count` counts the distinct proper rotation parts of a crystal's operators and `p1_expansion.py::count_weight` returns $n_A$. `p1_expansion.py::box_symmetry` reads off a P1 crystal's atoms with spglib: $k$ (the pure translations it finds inside the box), the space group number, $|\mathrm{Rot}_A|$ as `rotation_count` of that group's `SYM_OPS`, and $n_A$; `rotations_in_box`, the rotations spglib lists on the box's own basis, counts only those that keep that box lattice. `p1_rows.py::count_weights` gives $n$ for reference crystals and `p1_rows.py::count_corrected_gap` the right-hand side without $\varphi$.

## P1 rows

`p1_rows.py` defines the layout (`p1_rows.py::FORMAT`, `p1_rows.py::ROW_COLUMNS`): per row the reduced box cell (6), $N$ fractional centres in $[0,1)$, $N$ canonical rotation vectors, $N$ hands ($\pm 1$), a condition index into keys (identifier, $N_+$, $N_-$), the energy per molecule, the source row and the box-lattice index ($-1$ for a box that was not expanded); `p1_rows.py::bytes_per_row` is 242 at $N = 8$. A file holds rows of one $N$, the molecules (one `MolData` per identifier) and a flag `std_orientation`, the frame the poses act on. A molecule's atoms are $R\,\mathrm{diag}(\chi,1,1)\,X + T_{fc} f$ with $X$ the molecule recentred on its heavy-atom centroid and, under `std_orientation` true, aligned to its principal axes. MXtalTools' builders read the hand only under `std_orientation` true (`crystal_building.py::MolCrystalBuilding.pose_aunit`); under false they pose the stored coordinates, so `p1_rows.py::crystals_from_rows` builds a hand $-1$ molecule there from a mirrored copy (`p1_rows.py::mirrored`, $\mathrm{diag}(-1,1,1)$ about the heavy-atom centroid). A file's poses hold only in its own frame; nothing converts between the two. Rows pin no molecule: every centre is stored.

`p1_rows.py::store_to_p1` is the loader from store files. Each stored chart point becomes its crystal through `store_file.py::chart_params` on the condition's stored molecule, and is expanded by `p1_expansion.py::expand_rows` on one box lattice drawn uniformly with a given generator (`boxes='random'`) or on all $a(k)$ (`boxes='all'`). The stored energy per molecule is copied; rows of a space group whose $Z_A$ does not divide $N$ are left out and counted per space group in the record. Store rows are posed on the stored molecule as it is, so the loader's files have `std_orientation` false. `p1_rows.py::rows_from_crystals` writes P1 crystals of one $Z'$ (each $N$ copies of one molecule, refused otherwise) as rows with their boxes reduced, `std_orientation` given by the caller.

## Identity

`p1_rows.py::rdfs` computes the radial distribution fingerprint of `crystal_search/coordinator.py::compute_rdfs` (its `RDF_KW`, in the `envwise` channel mode) in the frame a file names, and `p1_rows.py::assign` gives each row the nearest reference crystal under `coordinator.py::rdf_distance_matrix`, or $-1$ when that distance is at or above a cut the caller passes. The fingerprint is computed on the infinite crystal around the box's molecules, so the boxes of one crystal share it; `tests/crystal/test_p1_rows.py` asserts that every box of two $P\bar 1$ crystals is assigned to its own crystal at a distance (dimensionless, as `rdf_distance_matrix` returns it) below $10^{-3}$. No code sets the cut. The atomwise RDF mode has atom pairs of the asymmetric unit as channels, so its fingerprints of a $Z'=1$ crystal and of a P1 box have different shapes.

## Where the derivation and the code differ

- The derivation subtracts $\varphi$; `p1_rows.py::count_corrected_gap` does not, and no code estimates $\varphi$.
- The derivation's target weights each box lattice by its own integral $q_L$; the loader draws box lattices uniformly.
- The derivation needs a box measure unchanged by a change of basis; no code chooses a box measure for P1 boxes.

## Owner choices

Design choices:
- No model reads the ordered list of molecules except in a permutation-invariant way (owner decision, 2026-12-10).
- Translation: pin one molecule; chirality: the hand composition as a condition (owner decision, 2026-12-10).
- No FD-type description (the fundamental-domain chart of the space-group route) for these objects: "something simpler like our bare latent or cell params description in P1" (owner decision, 2026-12-10).
- Known crystals are kept in a compact store; the P1 unit cell for the target Z is instantiated for scoring, analysis and model input, not stored (owner decision, 2026-12-10).
- Training data picks one of a crystal's box lattices uniformly at load; free-energy evaluations merge a crystal's boxes and subtract the count term: "that sounds tolerable" (owner decision, 2026-12-11).

Priorities:
- The accounting is "very important for us to get right if we want to claim to get physical free energy differences" (owner decision, 2026-12-11).

## Config keys

No config key reads this code.

## Could be tooling

- Converting P1 rows between the two `std_orientation` frames (each molecule's principal-axes rotation).
- Expansion of parents with $Z' > 1$.
- Box length limits in the loader, with $a(k)$ counted over the admitted box lattices.
- An estimate of $\varphi$ per box lattice from harmonic lattice dynamics.

## Sources

Code, gfn_diffusion: `p1_rows.py::FORMAT`, `::ROW_COLUMNS`, `::bytes_per_row`, `::build`, `::store_to_p1`, `::rows_from_crystals`, `::mirrored`, `::crystals_from_rows`, `::rdfs`, `::assign`, `::count_weights`, `::count_corrected_gap`, `::save`, `::load`; `store_file.py::chart_params`, `::crystal_rows`; tests `tests/crystal/test_p1_rows.py`.

Code, mxtaltools (paths from that repo's root): `mxtaltools/crystal_building/p1_expansion.py::n_box_lattices`, `::sublattice_bases`, `::primitive_content`, `::expand_params`, `::expand_rows`, `::reduce_p1_rows`, `::rotation_count`, `::count_weight`, `::box_symmetry`, `::expansion_deviation`, `::expand_crystal`; `mxtaltools/crystal_building/zp_doubling.py::proper_rotvecs`; `mxtaltools/crystal_fd/ops.py::triclinic_basis`; `mxtaltools/dataset_utils/data_class_methods/crystal_ops.py::MolCrystalOps._transform_aunit_params`; `mxtaltools/dataset_utils/data_class_methods/crystal_building.py::MolCrystalBuilding.pose_aunit`; `mxtaltools/crystal_search/coordinator.py::compute_rdfs`, `::rdf_distance_matrix`, `::RDF_KW`; tests `tests/test_p1_expansion.py`.

The counting section is derived from the canonical and isothermal-isobaric partition functions; `tests/test_p1_expansion.py` checks its weight $n_A$ against spglib's reading of expanded boxes. Memory file project_p1_high_z_design_dec10 located the owner's statements and was not used as evidence for code.
