## Appendix A. Reading list {: .newpage }

Read A.1–A.6 in order. Pointers were checked against the papers (search record `SCRATCH/nsde_grounding_dec14/scout_result.json`, local scratch, not in the repository), with the checker's corrections applied. Translate symbols with §2.

**A.1** S. Särkkä, A. Solin, *Applied Stochastic Differential Equations*, Cambridge University Press (2019); author PDF <https://users.aalto.fi/~ssarkka/pub/sde_book.pdf>.

- *Read:* §7.3, Thm 7.4 (likelihood ratio of two Itô processes, eqs (7.35)–(7.38)) and Thms 7.7–7.8 (Girsanov); §7.5, the h-transform (eq (7.78)), Thm 7.11 (endpoint conditioning, eq (7.79)) and Ex 7.12 (the conditioned OU process); §8.2 (Euler–Maruyama).
- *Gives:* the log-weight (2.6), the h-transform behind $u^*$, and the first exact toy to reproduce. Thm 7.4 assumes a common, constant, non-singular diffusion matrix; the book does not state that different diffusions give mutually singular laws, the root of the same-noise rule (§5).

**A.2** B. Tzen, M. Raginsky, COLT 2019, PMLR 99:3084–3114, <https://arxiv.org/abs/1903.01608>; then M. Raginsky, arXiv:2405.00126 (2024), <https://arxiv.org/abs/2405.00126>.

- *Read:* Tzen & Raginsky §2.1 (eqs (2.1)–(2.3); Thm 2.1; (2.7)–(2.10)) and §2.2; Raginsky §3 (assumptions R1, R2) and §5.2 (eqs (26)–(28)).
- *Gives:* $u^*=\sigma^2\nabla\log h$ and the minimum cost for a drift reference and a point start (Tzen & Raginsky's part is about six pages). Rescale unit noise and horizon 1 to $\sigma^2=2/\beta$ and $T$, with terminal function $\varphi$. Raginsky's normalising function at the start (time 0) is our $h(A,0)=1$. Their drift assumptions (bounded Lipschitz; globally Lipschitz with linear growth) exclude quartic wells.

**A.3** C. Léonard, Discrete Contin. Dyn. Syst. A 34(4):1533–1574 (2014), <https://arxiv.org/abs/1308.0215>. Y. Chen, T.T. Georgiou, M. Pavon, SIAM Review 63(2):249–313 (2021), <https://arxiv.org/abs/2005.10963>. F. Vargas, P. Thodoroff, A. Lamacraft, N. Lawrence, Entropy 23(9):1134 (2021), <https://arxiv.org/abs/2106.02081>.

- *Read:* Léonard §2 (Prop 2.3, eq (2.2)) and eq (A.8); his Thm 2.12 fails for a point start. Chen–Georgiou–Pavon §4.4 (eqs (4.16)–(4.22)), §4.6 (general prior drift, eqs (4.26)–(4.32)) and §9.1 (Thm 9.3). Vargas et al. §2, eqs (8)–(9), App D Thm 3 (time-0 constraint; time $T$ by symmetry), and their double well with prior drift $-\nabla U$ (§5.1).
- *Gives:* the half-bridge as a KL projection with an explicit density, its shared physical bridges, its control form for a general drift, and the discrete bridge kernel: the ground for §3's corollaries.

**A.4** N. Nüsken, L. Richter, Partial Differ. Equ. Appl. 2:48 (2021), <https://arxiv.org/abs/2005.05409>. N. Malkin et al., ICLR 2023, <https://arxiv.org/abs/2210.00580>. S. Lahlou et al., ICML 2023, <https://arxiv.org/abs/2301.12594>.

- *Read:* Nüsken & Richter §2–4 (Thm 2.2; eqs (43)–(44); Def 3.4; Props 3.10, 4.3, 4.6) and Prop 5.3. Malkin et al. §2.3, Prop 1, eqs (7)–(8) (their (9) is an on-policy rewrite, not an off-policy result). Lahlou et al. Thm 1 (§3.3), Props 1–2 (§3.4), Thm 2 parts 2 and 4 (§3.5).
- *Gives:* log-variance and TB losses for a drift reference, a point start and a fixed horizon; on-policy equivalence to the reverse-KL gradient; off-policy validity under full support; the learned $\log Z$. Their terminal cost is known; ours contains $\log p_T$, hence the helper (§5). Cite Malkin et al. from the ICLR proceedings.

**A.5** E. Bernton, J. Heng, A. Doucet, P.E. Jacob, arXiv:1912.13170 (2019), <https://arxiv.org/abs/1912.13170>. V. De Bortoli, J. Thornton, J. Heng, A. Doucet, NeurIPS 2021, <https://arxiv.org/abs/2106.01357>.

- *Read:* Bernton et al. §1.3 (eqs (6)–(8)), §2.2 (eqs (26)–(31); (30)–(31) is the discrete h-recursion), §2.4 (eqs (43)–(49)) and the paragraph after (49). De Bortoli et al. §3.1–3.3, Props 2–3.
- *Gives:* the exact discrete half-bridge with EM Langevin kernels (initial law a point mass at $A$, target $\pi$); the optimal backward kernel that the helper approximates; the second-order twisted kernel, a Gaussian with covariance $\sigma^2\Delta t\,(I+\sigma^2\Delta t\,\Lambda)^{-1}$ in our notation (§4), from a second-order expansion of $\log h$ that is exact when $\log h$ is quadratic; the backward refit as a regression (Prop 3).

**A.6** G.-H. Liu, J. Choi, Y. Chen, B.K. Miller, R.T.Q. Chen, "Adjoint Schrödinger Bridge Sampler" (ASBS), NeurIPS 2025, <https://arxiv.org/abs/2506.22565>. J. Heng, V. De Bortoli, A. Doucet, J. Thornton, Biometrika 112(4):asaf048 (2025), <https://arxiv.org/abs/2111.07243>. Y. Du et al., "Doob's Lagrangian", NeurIPS 2024, <https://arxiv.org/abs/2410.07974>.

- *Read:* ASBS §3 (Thm 3.1; eqs (13)–(15); Thm 3.2) and §4 (Thms 4.1–4.2). Heng et al. §2.1–2.2 (Props 1–2, eq (8); the amortised score at the end of §2.2) and App C. Du et al. §2.2 (Prop 1, eqs (6)–(7)) and §3.1 (Thm 1).
- *Gives:* ASBS Thm 4.2 is the helper refit, a backward half-bridge fitted by maximum likelihood; its experiments use a zero base drift, and its corrector target needs a closed-form base transition, which a Langevin base lacks. Heng et al. learn $\nabla\log p_t(\cdot\mid A)$ for a general drift from forward paths, amortised over the start, with a score written as a Brownian-bridge pin plus a learned residual: a precedent for the helper. Du et al. give the h-transform that conditions physics on $X_T\in B$ (§3, §7).

**Also cited.** Every other work the note cites. Richter & Berner was read in full; the rest were checked as noted in the text, "abstract-level" meaning only the abstract.

- L. Richter, J. Berner, ICLR 2024, <https://arxiv.org/abs/2307.01198>: §3, first paragraph (a jointly learned forward and backward has infinitely many solutions; fixing the backward restores uniqueness); App A.4.1 (point-start half-bridges). Support for §5.
- TPS-DPS: Seong et al., ICLR 2025, arXiv:2405.19961. PIPS: Holdijk, Du, Hooft, Jaini, Ensing, Welling, NeurIPS 2023, arXiv:2207.02149. Learned biases on physical Langevin from $A$ to $B$ (§3).
- Dellago, Bolhuis, Csajka, Chandler, J. Chem. Phys. 108:1964–1977 (1998). Fixed-length transition path sampling; rate from a plateau (§7, §10).
- W. E, E. Vanden-Eijnden, Annu. Rev. Phys. Chem. 61:391–420 (2010); J. Lu, J. Nolen, Probab. Theory Relat. Fields 161:195–244 (2015), arXiv:1303.1744; L. Helfmann, E. Ribera Borrell, C. Schütte, P. Koltai, J. Nonlinear Sci. 30:3321–3366 (2020), arXiv:2002.07474. Transition path theory, reactive trajectories, finite-time TPT (§3, §7).
- C. Léonard, S. Rœlly, J.-C. Zambrini, Probability Surveys 11:237–269 (2014), arXiv:1308.0576. Reciprocal processes; shared bridges (§3, §5).
- C. Hartmann, L. Richter, C. Schütte, W. Zhang, Entropy 19(11):626 (2017). Cost decomposition and zero-variance proposals (§3, §7). L. Donati, C. Hartmann, B.G. Keller, J. Chem. Phys. 146:244112 (2017), arXiv:1703.05498. Girsanov path reweighting (§7).
- Q. Zhang, Y. Chen, Path Integral Sampler, ICLR 2022, arXiv:2111.15141; J. Lehec, Ann. Inst. H. Poincaré Probab. Statist. 49(3):885–899 (2013); F. Vargas, W. Grathwohl, A. Doucet, arXiv:2302.13834 (2023, abstract-level); A. Havens, B.K. Miller et al., Adjoint Sampling, ICML 2025, arXiv:2504.11713. Driftless and Dirac-start neighbours (§3).
- Y. Chen, T.T. Georgiou, M. Pavon, Fast cooling, J. Math. Phys. 56(11):113302 (2015), arXiv:1411.1323 (abstract-level) (§3).
- S. Chatterjee, P. Diaconis, Ann. Appl. Probab. 28(2):1099–1135 (2018), arXiv:1511.01437 (abstract-level). Importance-sampling sample size (§3).
- J. Berner, L. Richter, M. Sendera, J. Rector-Brooks, N. Malkin, TMLR, arXiv:2501.06148; S. Sanokowski et al., NeurIPS 2025, arXiv:2506.10982 (abstract-level); Y. Du, J. He, D. Zhang, E. Vanden-Eijnden, C. Domingo-Enrich, REACT, arXiv:2604.13213 v4. Losses and segment analogues (§5, §6).
- Kieninger & Keller, J. Chem. Phys. 154:094102 (2021), arXiv:2011.12849. Path-probability ratios for underdamped integrators (§10).
- For further reading: Chetrite & Touchette, Ann. Henri Poincaré 16:2005–2057 (2015), arXiv:1506.05291 (generalised Doob transform); Earle & Van Koten, arXiv:2502.04605 (path-KL committor drift); guided proposals, Delyon & Hu, Stoch. Proc. Appl. 116(11):1660–1675 (2006), and Schauer, van der Meulen, van Zanten, Bernoulli 23(4A):2917–2950 (2017) (pinned bridges with closed-form likelihood ratios, the precedent for the helper's pin).
- Pointers not checked: Lie, Fackeldey, Weber, SIAM J. Matrix Anal. Appl. 34(2) (2013) (SqRA, §8); Metzner, Schütte, Vanden-Eijnden, J. Chem. Phys. 125:084110 (2006) (three-hole potential, §8); Madan et al., arXiv:2209.12782 (SubTB, §6); Liptser & Shiryaev, *Statistics of Random Processes I*, Ch. 7 (§5).
