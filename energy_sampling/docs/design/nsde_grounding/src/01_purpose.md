## 1. Purpose and reading order {: .newpage }

File paths are relative to `energy_sampling/`.

### 1.1 The object

The sampler is the neural SDE (2.2): overdamped Langevin dynamics from a point $A$, with the physical drift $b=-\nabla U$, the physical noise $\sigma$ and a learned bias $u_\theta(x,t;A)$. It is trained so that $X_T\sim\pi$ at a fixed horizon $T$ and so that, among processes with that endpoint law, its path law $F_\theta$ minimises $\mathrm{KL}(F_\theta\,\|\,P)$. The start is a network input, so one model serves a range of starts. The optimum is the half-bridge $Q^*$ of §2, with bias $u^*=\sigma^2\nabla\log h$ and cost $\mathrm{KL}(\pi\,\|\,p_T(\cdot\mid A))$; given its endpoint, each of its paths is a physical bridge (§3). Because $p_T(\cdot\mid A)$ is intractable, training uses a learned backward kernel, the helper $\overleftarrow P_\eta$, and data paths that carry Boltzmann endpoints back to $A$ (§5). The object offers Boltzmann samples from any start in its range, paths into any basin $B$, $p_T(B\mid A)$ by Girsanov reweighting, and its bias along those paths as a collective-variable readout (§7; so far read on the exact bias only).

### 1.2 What is classical and what is ours

**The optimum specialises published theorems [CITED: Raginsky 2024, §5.2, eqs (26)–(28); Tzen & Raginsky 2019, Thm 2.1, eqs (2.7)–(2.10); Bernton et al. 2019, §2.4.2].** The first two treat a general-drift diffusion reference from a nonrandom start, the third a discrete-time bridge with Euler–Maruyama Langevin kernels; start $A$, physics as reference and target $\pi$ give $u^*$ and the cost above (for the third, their discrete-time analogues). Their drift assumptions exclude the quartic wells of §8; §3.1 states what its own proof needs.

**No exact match was found [OPEN].** A literature search (`SCRATCH/nsde_grounding_dec14/scout_result.json`, local scratch, not in the repository; it extends the search in `docs/design/neural_sde_enhanced_sampling.md`:817–849) found no work that combines a Langevin reference with a drift, a point start, a Boltzmann law at finite $T$, minimum path KL to physics and amortisation over the start. The nearest (TPS-DPS, PIPS, Doob's Lagrangian, ASBS, Heng et al. 2025, Chen–Georgiou–Pavon 2015) each lack at least one piece; §3 compares them. The search did not crawl citation graphs, so this is not a proof of absence.

| section | classical content (cited there) | content with no published statement found |
|---|---|---|
| §3 | half-bridge, its drift and cost; shared physical bridges; conditioning on $X_T\in B$ | when the $B$-landing paths are physics conditioned on $X_T\in B$ |
| §4 | EM path densities; the twisted EM kernel and its covariance | the fixed-variance floor; the helper step-variance fixes |
| §5 | log-variance and TB losses and their off-policy validity; non-uniqueness of a jointly learned forward and backward; a backward half-bridge fitted by maximum likelihood | the combined-loss identity and $\rho_a$; why the squared residual cannot identify the helper, so it is refit by maximum likelihood; the route penalty as a certificate that the bridges are physical; the same-noise rule; the finite-$\Delta t$ off-policy shift |
| §6 | adjacent only: detailed-balance and SubTB GFlowNets; finite-horizon value matching | tied, anchored segment residuals; the Itô curvature bias; the collapsed-channel fixed point |
| §7 | Girsanov reweighting of fixed-length paths; transition path theory | variance of the reweighted $p_T(B\mid A)$; the finite-horizon channel split; per-start readouts |
| §8–§9 | the conditioned OU process | all reference tables and training observations |
| §10 | – | the hot-reference cost floor |

*Table 1.1. Classical and own content by section, from the search record above with its checker's corrections applied.*

### 1.3 Status tags

Each result carries one of the five tags defined on the title page, in its bold lead-in; a [CITED] result states its adaptation to our setting beside it. Appendix B maps every result to its source and check script. Scripts that exist only in the git-ignored `SCRATCH/` folder are marked (local scratch, not in the repository); reference pointers not checked against the paper are marked [pointer unchecked]. The older documents (translation table in §2) use PROVED for "a derivation and a numerical check agree", often on one OU chain, so an older PROVED may appear here as [DERIVED] with a [MEASURED] check. Their labels are evidence, not authority.

### 1.4 Reading order

1. §2 and §3, with Appendix A, items A.1–A.3: the object and why it is the optimum.
2. §4 and §5, with A.4–A.5: what the trainer computes.
3. §8, then §9. Reproduce the OU closed form of §8 first.
4. §7, then §6 (needed only for coverage), with A.6.
5. §10.

**The trainer's defaults are not the working recipe [MEASURED: Observations 9.1–9.2].** Run without flags, `analysis/nsde_toys/half_bridge_1d.py` assembles components that failed in training; set the flags of §9.2 explicitly.

### 1.5 Not covered

Crystal systems and the production trainer (`train.py`), on which nothing here has run; underdamped dynamics, which crystals need (§10); the design note's other formulations (`docs/design/neural_sde_enhanced_sampling.md` §3.1–3.18).
