## 7. Readouts

A trained forward is read through two weights on its own paths: the Girsanov weight $w$ of (2.6), which needs no helper and turns forward paths into **physics** (§7.1), and the loss weight $e^{-\delta}$, $\delta=\delta_1$ of (2.7), which uses the helper and gives **Boltzmann endpoints with the helper's bridges** (§7.2).

### 7.1 Girsanov estimates of physics

**Proposition 7.1 [PROVED].** For any $u_\theta$ and path functional $\Phi$, $\mathbb E_{F_\theta}[w\,\Phi]=\mathbb E_P[\Phi]$. So $\hat p:=\frac1n\sum_iw_i\mathbf 1_B(x^i_N)$ is unbiased for $p^{\rm EM}_N(B\mid A)$, which differs from $p_T(B\mid A)$ at order $\Delta t$ (§4), and $-\mathbb E_{F_\theta}\log w=\mathrm{KL}(F_\theta\,\|\,P)$, the bias cost, equal to the exact cost at $F_\theta=Q^*$. *Proof.* $w$ is the ratio of two normalised path densities (2.4), and $F_\theta$'s Gaussian kernels have full support. ∎

This is the likelihood ratio of two diffusions with common noise [CITED: Särkkä & Solin 2019, §7.3 Thm 7.4], used for path reweighting in molecular dynamics [CITED: Donati, Hartmann & Keller 2017; section numbers unchecked]. At the exact control it read the exact cost without any $\log Z$: 0.158 ± 0.002 nats on the ring R (grid 0.157) and 1.950 ± 0.006 on the three-hole H (grid 1.908; the 2.2% excess is untraced) [MEASURED, `docs/results/nsde-stage0-exact-2d-2026-12-05.md` Table 2].

**Proposition 7.2 [PROVED] (variance).** Let $p:=p^{\rm EM}_N(B\mid A)$, $P_B:=P(\cdot\mid X_T\in B)$ (not the code's `P_B`, which is the helper) and $F_B:=F_\theta(\cdot\mid X_T\in B)$. Then

$$ \frac{\operatorname{Var}_{F_\theta}(w\mathbf 1_B)}{p^2}=\frac{\mathbb E_{P_B}[w]}{p}-1\;\ge\;\frac{e^{\mathrm{KL}(P_B\,\|\,F_B)}}{F_\theta(X_T\in B)}-1. \tag{7.1}$$

At $F_\theta=Q^*$ the per-sample variance is $\operatorname{Var}_\pi(\mathbf 1_B\,p_T(\cdot\mid A)/\pi)$; if $p_T(\cdot\mid A)/\pi$ is constant on $B$, the relative variance is $(1-\pi(B))/\pi(B)$, against $(1-p)/p$ for direct simulation.

*Proof.* $\mathbb E_{F_\theta}[w^2\mathbf 1_B]=\mathbb E_P[w\mathbf 1_B]=p\,\mathbb E_{P_B}w$. On $\{X_T\in B\}$, $\log w=\log\frac{\mathrm dP_B}{\mathrm dF_B}+\log p-\log F_\theta(X_T\in B)$; apply Jensen. At $Q^*$, $w=1/\varphi(X_T)$ with $X_T\sim\pi$ (§2.4); a constant ratio $\alpha$ on $B$ gives $p=\alpha\pi(B)$ and second moment $\alpha^2\pi(B)$. ∎

Training sets only the variance, which grows at least exponentially in the KL between physics' and the forward's $B$-landing path laws. At the optimum, with $p_T/\pi$ near-constant on $B$, the gain over direct simulation is the ratio of relative variances, about $\pi(B)/p_T(B\mid A)$ when both are small. The 1D toy ($\pi(B)=0.0852$, $p_T(B\mid A)=0.00242$, battery record, Design section) is not in that regime: its $B$ starts at the barrier top and $p_T/\pi$ varies across it, so the exact relative variance at $Q^*$ is 39.1 against 412 for direct simulation, a factor 10.5, not the factor 38 of the constant-ratio formula (grid, computed here: `SCRATCH/nsde_grounding_dec14/checks/segments_readouts/gain_1d.py`, local scratch). $Q^*$ is not variance-optimal for a given $B$; $P_B$ itself, drift $b+\sigma^2\nabla\log q_B$, has zero variance [CITED: Hartmann, Richter, Schütte & Zhang 2017, §3.1.2 Thm 2]. On OU with a non-rare $B$ ($p=0.29911$, 1e5 paths) the per-sample variance was 0.655 at $Q^*_{\rm EM}$ (predicted 0.653 with $p^{\rm EM}_N$ at $\Delta t=0.02$, §2.3; $p_T$ would give 0.666, `SCRATCH/nsde_grounding_dec14/checks2/segments_readouts/mc_checks.py`, local scratch), 0.598 for a non-optimal blend, 3.16 with Brownian-bridge routes and 0.210 for direct simulation [MEASURED, design note Table 5b; `ou_checks.py`, local scratch].

**Transition probabilities and rates.** Transition path sampling reads $C_{\mathcal AB}(t)=\langle\mathbf 1_{\mathcal A}(x_0)\mathbf 1_B(x_t)\rangle/\langle\mathbf 1_{\mathcal A}\rangle$ (equilibrium averages) and a rate from the plateau of $\mathrm dC_{\mathcal AB}/\mathrm dt$ [CITED: Dellago, Bolhuis, Csajka & Chandler 1998; section numbers unchecked]. $p_T(B\mid A)$ is $C_{\mathcal AB}(T)$ from the point $A$ instead of the equilibrium average over $\mathcal A$, which needs starts drawn from $\pi$ on $\mathcal A$ (the start-amortised forward, §9) [DERIVED]. A rate needs two or more horizons on the plateau $1/\nu_2\ll T\ll1/\nu_1$; the 1D toy's $T=2$ is not on it ($p_T(B\mid A)/T=0.00121$ against $\pi(B)\nu_1=0.00158$) [MEASURED, `SCRATCH/nsde_design_dec04/why_at_all.md` §2.4, local scratch].

### 7.2 Endpoint reweighting by $e^{-\delta}$

**Proposition 7.3 [PROVED].** Let $\Gamma(x_{1:N}):=\tilde\pi(x_N)\overleftarrow{P}_\eta(x_{1:N-1}\mid x_N)$, so $\Gamma=Z_U M_1$ with $M_1=\pi\otimes\overleftarrow{P}_\eta$ of (5.1). For any normalised helper, $\Gamma$ has mass $Z_U$ and $x_N$-marginal $\tilde\pi$, and $e^{-\delta}=\Gamma/F_\theta$. So for any forward and helper

$$ \hat\mu_f:=\frac{\sum_ie^{-\delta_i}f(x^i_N)}{\sum_ie^{-\delta_i}} \tag{7.2}$$

is consistent for $\mathbb E_\pi f$. For a route functional in place of $f$ it is consistent for the mean under $\pi\otimes\overleftarrow{P}_\eta$, which is $Q^*$'s only if the helper's bridges are physical. *Proof.* (2.7) at $a=1$ gives $\mathbb E_{F_\theta}[e^{-\delta}\Phi]=\int\Gamma\Phi$; law of large numbers for numerator and denominator; batch-centring constants cancel. ∎

**Proposition 7.4 [DERIVED] (bias, variance, ESS).** With $\bar W:=e^{-\delta}/\mathbb E_{F_\theta}e^{-\delta}=\mathrm dM_1/\mathrm dF_\theta$ and $\bar f:=\mathbb E_\pi f$, to first order in $1/n$, $\mathbb E\hat\mu_f-\bar f\approx-\frac1n\mathbb E_{F_\theta}[\bar W^2(f-\bar f)]$ and $\operatorname{Var}\hat\mu_f\approx\frac1n\mathbb E_{F_\theta}[\bar W^2(f-\bar f)^2]$. The ESS fraction $(\sum_ie^{-\delta_i})^2/(n\sum_ie^{-2\delta_i})$ tends to $1/\mathbb E_{F_\theta}\bar W^2\le e^{-\mathrm{KL}(M_1\,\|\,F_\theta)}$ (Jensen), and to $e^{-\operatorname{Var}\delta}$ if $\delta$ is Gaussian under $F_\theta$. *Argument:* delta method for the ratio. **Gap:** asymptotic in $n$; needs finite moments of $\bar W$.

**Observation 7.5 [MEASURED].** Over the 62 runs of the 1D working recipe with the OU pin (§9.2; battery record, "Endpoint reweighting" addendum; `analysis/nsde_toys/reweight_endpoints.py`, 2e4 fresh paths per run), reweighting raised the runs with $B$ fraction within 2 SE of $\pi(B)$ from 35 to 59 and cut the run-to-run SD of $\log(B/\pi)$ from 0.048 to 0.022, at median ESS fraction 0.975 and median $\operatorname{Var}\delta$ 0.027 nats² ($e^{-0.027}=0.973$). At the exact control: ESS 0.91 on R ($\operatorname{Var}\delta=0.106$), 0.79 on H (0.242) (Stage 0 record Table 2). Where the forward never samples the routes carrying the target's $B$ mass (no helper refits), reweighting missed by up to 227 SE, one run at ESS 0.67 (`SCRATCH/nsde_toys/doc/half_bridge_report.html` §5.5, local scratch): a high ESS does not certify the estimate.

### 7.3 Channel split: finite horizon against stationary

**Definition 7.6.** Let a cut $S$ separate $A$ from $B$, split into channel parts $S_i$, and let $\mathrm{net}_i$ be a path's net number of crossings of $S_i$ toward $B$ (so $\sum_i\mathrm{net}_i=1$ on a $B$-landing path). The split of a path law $F$ is $\Pi_i(F):=\mathbb E_F[\mathrm{net}_i\mid X_T\in B]$; on a grid, the time-integrated net probability current of the $B$-conditioned process through $S_i$.

**Proposition 7.7 [PROVED].** With $\overline{\mathrm{net}}_i(y):=\mathbb E_P[\mathrm{net}_i\mid A,X_T=y]$, $\Pi_i(Q^*)=\mathbb E_\pi[\overline{\mathrm{net}}_i\mid B]$ and $\Pi_i(P)=\mathbb E_{p_T(\cdot\mid A)}[\overline{\mathrm{net}}_i\mid B]$; they coincide if $\varphi$ is constant on $B$. *Proof.* $Q^*$ and $P$ share their bridges (§3); condition on $X_T$. ∎

A trained forward is scored against $\Pi_i(Q^*)$; $\Pi_i(P)$ follows from any forward with weights $w\mathbf 1_B$. The stationary split of transition path theory is the share through $S_i$ of the reactive current, $J=\frac{\sigma^2}{2}\pi\nabla q_{\rm st}$ for reversible overdamped dynamics, $q_{\rm st}$ the stationary committor from $\mathcal A$ to $B$ [CITED: E & Vanden-Eijnden 2010, overdamped TPT; section numbers unchecked]. It averages stationary reactive trajectories of unbounded duration; ours starts at a point, lasts $T$ and weights $B$-endpoints by $\pi$, so a channel that needs dwell time (an intermediate minimum) is suppressed at short $T$.

*Table 7.1. Share of $B$-landing paths in the upper channel, exact grid solves (spacing 0.02, converged to about 1e-3). Sources: `SCRATCH/nsde_design_dec04/tests.md` Table 1 (`tests/fh2d.py`, local scratch; box $[-2,2]\times[-1.5,2.5]$ for H) and, for H at $T=5$, `docs/results/nsde-stage0-exact-2d-2026-12-05.md` Table 1 (`analysis/nsde_toys/ground_truth_2d.py`; box $[-2.6,2.6]\times[-2.2,3.0]$). Compare $Q^*$ with the stationary column. The tilted ring Rc is in §8.*

| toy, $\beta$, $T$ | $Q^*$ | physics, $B$-landing | stationary (TPT) |
|---|---|---|---|
| ring R, 3, 2 | 0.499995 | 0.5 | 0.5 |
| three-hole H, 3, 2 | 0.087 | 0.102 | 0.401 |
| H, 3, 5 | 0.2164 | 0.2255 | 0.401 |
| H, 3, 10 | 0.305 | 0.307 | 0.401 |
| H, 6.67, 2 | 0.011 | 0.017 | 0.629 |

Exact-control paths gave upper shares within 2 SE of the $Q^*$ column (R $0.507\pm0.007$, H $0.2188\pm0.0019$; Reference values 8.10–8.11). Whether this split tends to the stationary one as $T\to\infty$ is [OPEN] here; the H values rise toward it, and the analogous limit is proved for finite-time TPT of discrete chains [CITED: Helfmann, Ribera Borrell, Schütte & Koltai 2020, §5 Thm 5.7].

### 7.4 The CV (committor) readout

The owner's proposed readout (design note §3.19, 2026-12-05) keeps the forward's $B$-landing paths and reads the bias along them. The forward carries $u^*$; its $B$-landing sub-ensemble has bias $u^*+\sigma^2\nabla\log q^*_B$ (Corollary 3.4); Stage 0 read $u^*$. Physics conditioned on $X_T\in B$ has drift $b+\sigma^2\nabla\log q_B$ [CITED: Du et al. 2024, §2.2 Prop 1, eqs (6)–(7)]; stationary reactive trajectories have $b+\sigma^2\nabla\log q_{\rm st}$ [CITED: Lu & Nolen 2015, §1.1 eqs (1.4)–(1.10)]. If $\varphi$ is two-valued, Proposition 3.5 makes $u^*$ exactly parallel to $\nabla q_B$, with size ratio $|u^*|/(\sigma^2|\nabla\log q_B|)=q_B/(\epsilon+q_B)<1$.

*Table 7.2. Exact $u^*$ at points of exact-control $B$-landing paths in the transition region $0.1<q_{\rm st}<0.9$; 1e5 paths per toy (R's size ratio from a 2e4-path rerun). Source: `docs/results/nsde-stage0-exact-2d-2026-12-05.md` Table 3; `analysis/nsde_toys/stage0.py 0b`. Compare the two cosine columns, and the energy share with the point share.*

| toy | $\cos(u^*,\nabla q_B)$: median; 10th pct | $\cos(u^*,\nabla q_{\rm st})$: median; 10th pct | $\lvert u^*\rvert/(\sigma^2\lvert\nabla\log q_B\rvert)$: median [10th, 90th pct] | share of points | share of $\sum\lvert u^*\rvert^2\Delta t$ |
|---|---|---|---|---|---|
| R | 0.99996; 0.9986 | 0.99996; 0.9987 | 1.03 [0.89, 1.57] | 0.18 | 0.62 |
| H | 0.99997; 0.9994 | 0.9966; 0.961 | 1.02 [0.97, 1.11] | 0.09 | 0.44 |

**Observation 7.8 [MEASURED].** In the transition region the exact bias is a finite-horizon committor push (Observation 3.6), carrying 44–62% of the bias energy on 9–18% of the points (Table 7.2). It follows the stationary committor on the ring but less closely in H's upper channel, which has an intermediate minimum (median cosine 0.991, 10th percentile 0.949; Stage 0 record Table 3, upper-channel row). No trained forward has been read this way.

### 7.5 Calibrating the KL pass mark

The records score training by $\mathrm{KL}(F_\theta\,\|\,Q^*)=\frac{1}{2\sigma^2}\mathbb E_{F_\theta}\int_0^T|u_\theta-u^*|^2\mathrm dt$ on forward paths, with a pass mark of 0.05 nats that has no derivation.

**Proposition 7.9 [PROVED].** At $u_\theta=0$, $\mathrm{KL}(F_\theta\,\|\,Q^*)=\mathrm{KL}(p_T(\cdot\mid A)\,\|\,\pi)$ and $\mathrm{KL}(Q^*\,\|\,F_\theta)$ is the exact cost (Proposition 3.10(a), (c)). For any forward, $\mathrm{KL}(F_\theta\,\|\,Q^*)\ge\mathrm{kl}(F_\theta(X_T\in B)\,\|\,\pi(B))$, with $\mathrm{kl}(x\,\|\,y):=x\log\frac xy+(1-x)\log\frac{1-x}{1-y}$. So the untrained value is at least $\mathrm{kl}(p_T(B\mid A)\,\|\,\pi(B))\to-\log(1-\pi(B))$ as $p_T(B\mid A)\to0$, whatever the barrier. *Proof.* Data processing for the map to $\mathbf 1_B(X_T)$; the limit uses $\pi(B)$ fixed. ∎

*Table 7.3. Path KLs of the untrained forward to the half-bridge on the 1D barrier ladder ($T=2$; tilt $1.25/\beta$ keeps $\pi(B)$ near 0.08), from the grids. Source: `SCRATCH/nsde_design_dec10/verify_record/zero_drift_revkl.py` and `.txt`, local scratch. Compare the reverse column with the marks 0.1, 0.05 and 0.01 nats.*

| barrier above $A$ (kT) | reverse, $\mathrm{KL}(p_T\,\|\,\pi)$ (nats) | forward, $\mathrm{KL}(\pi\,\|\,p_T)$ = exact cost (nats) |
|---|---|---|
| 6.31 | 0.0789 | 0.2455 |
| 10 | 0.0834 | 0.5471 |
| 15 | 0.0817 | 0.9477 |
| 20 | 0.0809 | 1.3443 |

At the base rung (6.31 kT) $\mathrm{kl}(0.00242\,\|\,0.0852)=0.0778$ nats and $-\log(1-0.0852)=0.0890$ (computed here, `numeric_checks.py` of Observation 6.9, local scratch): almost all of the untrained 0.0789 is the missing $B$ mass. So a reverse-KL mark of 0.1 is met by $u_\theta=0$, 0.05 is 63% of the untrained value, and only marks near 0.01–0.02, or the forward KL, discriminate. With $\pi(B)=0.0852$ the bound allows $F_\theta(X_T\in B)\in[0.0455,0.1316]$ at 0.012 nats (the largest final value of the 62 recipe runs, §9) and $[0.0133,0.1858]$ at 0.05 (same script), so "B within 2 SE" (SE about 0.002) is far stricter. Two other criteria of the first training stage, O1 (§9), are also met by $u_\theta=0$. Calibrate every pass mark against its value at $u_\theta=0$ and at the exact control at the same $\Delta t$.
