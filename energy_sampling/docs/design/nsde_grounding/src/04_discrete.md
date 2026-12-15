## 4. Discrete time

The trainers work on the Euler–Maruyama (EM) chain (2.4), not on the diffusion (2.1). This section gives the chain's exact half-bridge, the floor that fixed-variance Gaussian kernels leave against it, and the helper's step variances.

### 4.1 The exact discrete half-bridge

**Definition (discrete Doob function).** Set

$$
\varphi^{\rm EM}(x) := \frac{\pi(x)}{p^{\rm EM}_N(x\mid A)},\qquad h_N := \varphi^{\rm EM},\qquad h_k(x) := \int P(y\mid x)\,h_{k+1}(y)\,\mathrm dy\quad(k = N-1,\dots,0),
$$

and $\Lambda_k(x) := -\nabla^2\log h_{k+1}(x)$. $h_k$ is the chain's counterpart of $h(\cdot,t_k)$. It is not equal to $h(\cdot,t_k)$, because $p^{\rm EM}_N\neq p_T$. By Chapman–Kolmogorov, $h_0(A)=\int p^{\rm EM}_N(y\mid A)\,\varphi^{\rm EM}(y)\,\mathrm dy=1$. The discrete half-bridge is $Q^*_{\rm EM}(x_{1:N}):=P(x_{1:N}\mid A)\,\varphi^{\rm EM}(x_N)$.

**Proposition 4.1 [CITED: Chen, Georgiou & Pavon 2021, §9.1 Thm 9.3, eq. (9.7); Bernton et al. 2019, §2.2 eqs. (28)–(31)].**
(i) $Q^*_{\rm EM}$ is a Markov chain from $A$ with kernels

$$
Q^*_k(y\mid x) = P(y\mid x)\,\frac{h_{k+1}(y)}{h_k(x)}. \tag{4.1}
$$

(ii) For every pair of states, $\log Q^*_k(y\mid x)-\log P(y\mid x)=\log h_{k+1}(y)-\log h_k(x)$.
(iii) Among path laws with endpoint law $\pi$, $Q^*_{\rm EM}$ is the unique minimiser of $\mathrm{KL}(\cdot\,\|\,P)$, and the minimum is $\mathrm{KL}(\pi\,\|\,p^{\rm EM}_N(\cdot\mid A))$.

The sources state this on a finite graph (Chen et al.) and for a distributed start (Bernton et al.); in our setting:

*Proof.* Each $Q^*_k(\cdot\mid x)$ is normalised by the definition of $h_k$. The product $\prod_kQ^*_k(x_{k+1}\mid x_k)$ telescopes to $P(x_{1:N}\mid A)\,h_N(x_N)/h_0(A)=Q^*_{\rm EM}$, which gives (i); (ii) is (4.1) in logarithms. For (iii), the chain rule gives $\mathrm{KL}(\mu\,\|\,P)=\mathrm{KL}(\mu_N\,\|\,p^{\rm EM}_N)+\mathbb E_{\mu_N}\mathrm{KL}\big(\mu(\cdot\mid x_N)\,\|\,P(\cdot\mid x_N,A)\big)$ for any path law $\mu$ with endpoint law $\mu_N$. The first term is fixed at $\mu_N=\pi$. The second vanishes iff the bridges are physical, which holds for $Q^*_{\rm EM}$ because its ratio to $P$ depends on $x_N$ alone. ∎

Item (ii) holds whatever process produced the states; it was checked to 9.5e-12 nats or better on five sources, hot and deterministic ones included (`SCRATCH/nsde_design_dec04/theory.md` Table A, `theorist/segment_checks.py`; local scratch, not in the repository). Because the chain's minimum cost is $\mathrm{KL}(\pi\,\|\,p^{\rm EM}_N)$, not the exact cost, the trainers score readouts against the exact control run through the same EM evaluator (`analysis/nsde_toys/half_bridge_1d.py` docstring).

### 4.2 Local Gaussian form of the twisted kernel

**Proposition 4.2 [DERIVED].** Let $m_k(x):=x+b(x)\Delta t$. Replace $\log h_{k+1}$ by its second-order Taylor polynomial at $m_k$, and assume $I+\sigma^2\Delta t\,\Lambda_k\succ0$. Then $Q^*_k(\cdot\mid x)$ is Gaussian with

$$
S^*_k=\sigma^2\Delta t\,\big(I+\sigma^2\Delta t\,\Lambda_k\big)^{-1},\qquad\text{mean}=m_k+S^*_k\nabla\log h_{k+1}, \tag{4.2}
$$

with everything evaluated at $m_k(x)$. To first order the mean is $x+[b+\sigma^2\nabla\log h_{k+1}](x)\,\Delta t+O(\Delta t^2)$, and the covariance is $\sigma^2\Delta t\,(I-\sigma^2\Delta t\,\Lambda_k)+O(\Delta t^3)$. The gap is the Taylor step. It is exact when $\log h_{k+1}$ is quadratic, which holds at every $k$ for OU (linear $b$, Gaussian $\pi$).

*Proof.* $\log Q^*_k(y\mid x)=-\lvert y-m_k\rvert^2/(2\sigma^2\Delta t)+\log h_{k+1}(y)+\text{const}(x)$. Expand $\log h_{k+1}$ to second order at $m_k$ and complete the square: the precision is $(\sigma^2\Delta t)^{-1}I+\Lambda_k$. ∎

This is the second-order twisted kernel of Bernton et al. 2019 (§2.4.2, after eq. (49)). Its step covariance differs from $\sigma^2\Delta t\,I$ wherever $\Lambda_k\neq0$: smaller where $\log h_{k+1}$ is concave, larger where convex. The design note's "variance below $\sigma^2dt$" (`docs/design/neural_sde_enhanced_sampling.md:237`) is the concave case only. The OU check of Table 4.1 is convex: there the curvature of $-\log h$ runs from −1.58 to −2.79 (`theory.md` Table C, local scratch), so $Q^*_k$'s steps are wider than $\sigma^2\Delta t$.

### 4.3 The fixed-variance floor

**Lemma 4.3 [PROVED].** If the helper is the chain's physical bridge, $\overleftarrow{P}_\eta(\cdot\mid x_N)=P(\cdot\mid x_N,A)$, then $\delta=\log F_\theta-\log Q^*_{\rm EM}-\log Z_U$ on every path.

*Proof.* $\tilde\pi(x_N)P(x_{1:N-1}\mid x_N,A)=Z_U\,\pi(x_N)P(x_{1:N}\mid A)/p^{\rm EM}_N(x_N\mid A)=Z_U\,Q^*_{\rm EM}$; insert in (2.7) with $a=1$. ∎

**Proposition 4.4 [DERIVED] (kernel-mismatch floor).** Let $F_\theta$ have the fixed-variance kernels (2.4), and let $\alpha_{k,i}$ be the eigenvalues of $\sigma^2\Delta t\,\Lambda_k$. Under the Gaussian form (4.2):
(i) per step, $\mathrm{KL}(F_\theta(\cdot\mid x)\,\|\,Q^*_k(\cdot\mid x))\ge\tfrac12\sum_i[\alpha_{k,i}-\log(1+\alpha_{k,i})]$, with equality iff the means agree;
(ii) at equal means, on the forward's increment $y=\text{mean}+\sigma\sqrt{\Delta t}\,\xi$ with $\xi\sim\mathcal N(0,I)$,

$$
\log\frac{Q^*_k(y\mid x)}{F_\theta(y\mid x)}=\tfrac12\log\det(I+\sigma^2\Delta t\,\Lambda_k)-\tfrac12\sigma^2\Delta t\,\xi^\top\Lambda_k\xi;
$$

(iii) over the path, to leading order and with the helper of Lemma 4.3,

$$
\operatorname{Var}\delta\approx\tfrac12\sigma^4\Delta t\int_0^T\mathbb E\lVert\Lambda\rVert_F^2\,\mathrm dt,\qquad\mathrm{KL}(F_\theta\,\|\,Q^*_{\rm EM})\approx\tfrac14\sigma^4\Delta t\int_0^T\mathbb E\lVert\Lambda\rVert_F^2\,\mathrm dt. \tag{4.3}
$$

There are two gaps: the Gaussian form (4.2) is assumed, and the expansion needs $\sigma^2\Delta t\lVert\Lambda\rVert\ll1$.

*Proof.* (i) The Gaussian KL is $\tfrac12[\operatorname{tr}M-d-\log\det M]$ plus a non-negative mean term, where $M=(S^*_k)^{-1}\sigma^2\Delta t=I+\sigma^2\Delta t\,\Lambda_k$. (ii) Substitute $y$ into both log-densities. (iii) $\xi_k$ is independent of $x_k$ and of earlier noise. So the centred terms $-\tfrac12\sigma^2\Delta t(\xi_k^\top\Lambda_k\xi_k-\operatorname{tr}\Lambda_k)$ are uncorrelated, each with variance $\tfrac12\sum_i\alpha_{k,i}^2$. The path dependence of $\Lambda_k$ enters only at $O(\Delta t^2)$. The per-step KL is $\tfrac14\sum_i\alpha_{k,i}^2+O(\alpha^3)$. ∎

Both terms are $O(\Delta t)$: a floor only at fixed $\Delta t$. This is the design note's kernel-mismatch law (Table 2, `neural_sde_enhanced_sampling.md:290`), which fails when $\sigma^2\Delta t$ is not small against the target width (11 nats² predicted, 251 measured, at $\Delta t/\text{width}^2=11$ on an OU check whose terminal weight is a Gaussian soft constraint of that width, not the fixture of §8.2). The terms add only over directions in which $h$ varies. A learned step covariance (4.2) would remove the floor; untested (design note `:641-643`).

**Table 4.1 [MEASURED].** Residual variance at the exact drift. OU (curvature 1, $\beta=5$, $A=2$, $T=0.5$): $\operatorname{Var}\log(Q^*_{\rm EM}/F_\theta)$, 40,000 paths (`SCRATCH/nsde_design_dec04/theory.md` Table B, local scratch). R, H: Stage 0 exact control, $\operatorname{Var}\delta$ with the grid reversal as helper at the exact chain width (Proposition 4.8); $10^5$ paths, except $5\times10^4$ (H, 2.5e-3) and 4,000 (R, 1e-3) (`docs/results/nsde-stage0-exact-2d-2026-12-05.md` Table 2, line 107). Compare across $\Delta t$ within a toy; (4.3) predicts proportionality.

| toy | step $\Delta t$ | residual variance, measured (nats²) | law (4.3) (nats²) |
|---|---|---|---|
| OU | 0.02 | 3.93e-3 | 3.95e-3 |
| OU | 0.01 | 2.08e-3 | 2.06e-3 |
| OU | 0.005 | 1.03e-3 | 1.05e-3 |
| ring R | 2e-3 / 1e-3 | 0.038 / 0.018 | not computed |
| three-hole H | 5e-3 / 2.5e-3 | 0.184 / 0.089 | not computed |

### 4.4 The helper's step variance

The helper's target is the chain's physical backward kernel, $P(x_k\mid x_{k+1},A)\propto P(x_{k+1}\mid x_k)\,p^{\rm EM}_k(x_k\mid A)$. Near the pin $p^{\rm EM}_k(\cdot\mid A)$ has log-curvature about $1/(\sigma^2t_k)$. Completing the square as in Proposition 4.2 shrinks the step variance by $1/(1+\Delta t/t_k)=k/(k+1)$. That factor is $O(1)$ at the first steps for every $\Delta t$.

**Proposition 4.5 [PROVED] (Brownian-bridge pin).** For $b\equiv0$ the chain's backward kernel is exactly

$$
P(x_k\mid x_{k+1},A)=\mathcal N\Big(x_k;\;x_{k+1}-\frac{x_{k+1}-A}{t_{k+1}}\Delta t,\;\frac{k}{k+1}\sigma^2\Delta t\,I\Big),
$$

which is (2.5) with the Brownian-bridge pin and $s_k^2=\tfrac{k}{k+1}\sigma^2\Delta t$.

*Proof.* $x_k-A\sim\mathcal N(0,k\sigma^2\Delta t\,I)$ and $x_{k+1}=x_k+\sigma\sqrt{\Delta t}\,\xi$. Gaussian conditioning gives mean $A+\tfrac{k}{k+1}(x_{k+1}-A)$ and variance $k\sigma^2\Delta t-k^2\sigma^2\Delta t/(k+1)$. ∎

**Proposition 4.6 [PROVED] (a fixed width leaves a Δt-independent floor).** For $b\equiv0$, a helper with the exact mean and $s_k^2=\sigma^2\Delta t$ has

$$
\mathbb E\,\mathrm{KL}\big(P(\cdot\mid x_N,A)\,\|\,\overleftarrow{P}_\eta(\cdot\mid x_N)\big)=\frac d2\sum_{k=1}^{N-1}\Big[\log\Big(1+\frac1k\Big)-\frac1{k+1}\Big]\to\frac d2(1-\gamma_E)\approx0.2114\,d\ \text{nats}\quad(N\to\infty),
$$

in the direction that a maximum-likelihood refit minimises (§5).

*Proof.* Per step and direction, the KL between Gaussians with equal means and variances in the ratio $k/(k+1)$ (first to second) is $\tfrac12[\tfrac{k}{k+1}-1-\log\tfrac{k}{k+1}]=\tfrac12[\log(1+\tfrac1k)-\tfrac1{k+1}]$, whatever $x_{k+1}$ is. The steps add by the chain rule. $\sum_{k=1}^{N-1}\log(1+1/k)=\log N$, $\sum_{k=1}^{N-1}1/(k+1)=\sum_{j=1}^N1/j-1$, and $\sum_{j=1}^N1/j-\log N\to\gamma_E$. ∎

Design note Table 5c (`neural_sde_enhanced_sampling.md:874`) gives this constant. On OU chains it reports that the joint optimum with such a helper misses $\rho_a$ with physical bridges by 0.28–0.32 nats at $c=10$ (`SCRATCH/nsde_design_nov24/helper_check/refuter/check_fixedvar_where.py`, local scratch).

**Proposition 4.7 [PROVED] (OU pin).** Let $A$ be a minimum with $H_A\succ0$, and take $U$ quadratic at $A$, so $b(x)=-H_A(x-A)$. Then $p_t(\cdot\mid A)=\mathcal N(A,V_t)$ with $V_t=\sigma^2(2H_A)^{-1}(I-e^{-2tH_A})$, and the continuous-time reversal drift is

$$
-b(x)+\sigma^2\nabla\log p_t(x\mid A)=b(x)-2H_A\big(e^{2tH_A}-I\big)^{-1}(x-A). \tag{4.4}
$$

*Proof.* $\sigma^2V_t^{-1}=2H_A(I-e^{-2tH_A})^{-1}=2H_A+2H_A(e^{2tH_A}-I)^{-1}$, and all matrices commute. Substitute into $-b-\sigma^2V_t^{-1}(x-A)$. ∎

The **OU pin** is the right side of (4.4) with the true force $b(x)$. As $t\to0$ it is $-(x-A)/t+O(\lvert x-A\rvert)$, the Brownian-bridge pin; well past the harmonic relaxation time it tends to $b(x)$, the reversal of equilibrium Langevin ($\sigma^2\nabla\log\pi=2b$). `half_bridge_1d.py --pin ou` (docstring lines 15–27; `pin`, lines 289–304) uses $\lvert U''(A)\rvert$ floored at 1e-9; with the signed curvature the bare pin's error is 37–106 nats at $A=-0.3$, 0, 0.3 (docstring, `pin_check.py`). `--pin oulin` keeps $b(A)\neq0$. Heng et al. 2025 (§2.2) use the same pin-plus-learned-residual form for an amortised score.

**Proposition 4.8 [PROVED] (exact harmonic-chain width).** Along an eigendirection of $H_A$ with curvature $\kappa$, the chain $x_{k+1}-A=(1-\kappa\Delta t)(x_k-A)+\sigma\sqrt{\Delta t}\,\xi_k$ from $x_0=A$ has

$$
x_k\mid x_{k+1}\sim\mathcal N\Big(A+(1-\kappa\Delta t)\frac{v_k}{v_{k+1}}(x_{k+1}-A),\;\sigma^2\Delta t\,\frac{v_k}{v_{k+1}}\Big),\qquad v_k:=\sum_{j<k}(1-\kappa\Delta t)^{2j}.
$$

At $\kappa=0$, $v_k=k$, which recovers Proposition 4.5.

*Proof.* Let $V_k:=\operatorname{Var}(x_k-A)=\sigma^2\Delta t\,v_k$, so that $V_{k+1}=(1-\kappa\Delta t)^2V_k+\sigma^2\Delta t$. Conditioning gives variance $V_k-(1-\kappa\Delta t)^2V_k^2/V_{k+1}=V_k\sigma^2\Delta t/V_{k+1}$. ∎

Code: `half_bridge_nd.py --helper_var ou` (`hfac`, lines 314–323); `stage0.py` (`log_PB`, width `'ou'`, lines 131–141).

**Proposition 4.9 [DERIVED] (the "0.70 κΔt" term).** Let $s^2_{k,\kappa}:=\sigma^2\Delta t\,v_k/v_{k+1}$ and $s^2_{k,\rm bb}:=\tfrac{k}{k+1}\sigma^2\Delta t$. Consider paths whose backward increments in one harmonic direction follow Proposition 4.8. Using $s^2_{k,\rm bb}$ in place of $s^2_{k,\kappa}$ at the same mean adds to $\operatorname{Var}\delta$

$$
\mathcal E_\kappa:=\frac12\sum_{k=1}^{N-1}\Big(\frac{s^2_{k,\kappa}}{s^2_{k,\rm bb}}-1\Big)^2\approx\kappa\Delta t\int_0^{2\kappa T}\Upsilon(\tau)^2\,\mathrm d\tau,\qquad\Upsilon(\tau):=\frac1\tau-\frac1{e^\tau-1}. \tag{4.5}
$$

The sum is the exact variance of the width term on such paths. Two gaps: "adds" assumes the width term is uncorrelated with the rest of $\delta$ (the record's slope, 0.00562 against the sum's 0.00561, is consistent with it; Table 4.2), and the integral is leading order in $\kappa\Delta t$.

*Proof.* Per step the log-density difference is $\tfrac12\bar\xi_k^2(1-s^2_{k,\kappa}/s^2_{k,\rm bb})$ plus a constant, with $\bar\xi_k$ the standardised backward innovation. These are iid $\mathcal N(0,1)$ for a Gaussian Markov chain, and $\operatorname{Var}\bar\xi_k^2=2$. With $\tilde\kappa:=-2\log(1-\kappa\Delta t)\approx2\kappa\Delta t$ and $\tau=\tilde\kappa k$, the ratio minus one is $\tilde\kappa\,\Upsilon(\tau)+O(\tilde\kappa^2)$, and $\sum_k\to\tilde\kappa^{-1}\int\mathrm d\tau$. ∎

**Where "0.70 κΔt" comes from.** The battery record's 2026-12-04 addendum (`docs/results/nsde-half-bridge-toys-2026-12-03.md:425`) evaluates $\mathcal E_\kappa$ at $\kappa=4$, $\Delta t=$ 2e-3, $T=2$: 0.00561 nats² $=0.7008\,\kappa\Delta t$ (`analysis/nsde_toys/var_floor_check.py`, `width_term`, lines 50–55). It is an addition to $\operatorname{Var}\delta$ (nats², not a KL), $O(\Delta t)$ in each harmonic direction and additive over directions, so it grows with $d$. The coefficient is not universal: $\int_0^\infty\Upsilon^2=0.7607$, the integral in (4.5) is about $0.7607-1/(2\kappa T)$ for large $\kappa T$, and the exact sum gives 0.78 at $\kappa=41.5$, $\Delta t=$ 2e-3, $T=2$ (both computed for this note from `width_term`'s formula: `SCRATCH/nsde_grounding_dec14/checks/discrete_losses/sec4_checks.py`, local scratch).

**Table 4.2 [MEASURED].** $\operatorname{Var}\delta$ with the exact drift and the exact helper mean, at two helper widths. System: the separable well plus $d-1$ harmonic directions ($\kappa=4$, $\beta=5$, $T=2$, $\Delta t=$ 2e-3), $2\times10^4$ paths per $d$ (`docs/results/nsde-half-bridge-toys-2026-12-03.md:415-425`; `var_floor_check.py`). Compare the width columns. The slope in $d$ is 0.00562 nats² per direction at the bridge width (closed form 0.00561) and 0.00001 at the exact width.

| dimension $d$ | Var δ, bridge width (nats²) | Var δ, exact chain width (nats²) | ESS fraction, bridge / exact width |
|---|---|---|---|
| 2 | 0.0197 | 0.0053 | 0.981 / 0.995 |
| 8 | 0.0536 | 0.0052 | 0.948 / 0.995 |
| 32 | 0.1905 | 0.0054 | 0.826 / 0.995 |
| 128 | 0.7287 | 0.0065 | 0.490 / 0.993 |

**Observation 4.10 [MEASURED].** (a) Stage 0: the bridge width added 0.068 nats² on R ($\Delta t=$ 2e-3) and 0.058 on H ($\Delta t=$ 5e-3) (`nsde-stage0-exact-2d-2026-12-05.md` Table 2), against the record's $0.70\times$(sum of $A$'s curvatures)$\times\Delta t$ = 0.064 and 0.077 (line 206) and the sum (4.5) over $A$'s curvatures, 0.071 and 0.085 (computed here, `sec4_checks.py` above; R: curvatures 4.5 and 41.5, $T=2$; H: 8.5 and 13.6, $T=5$). H's paths ($T=5$) leave $A$'s harmonic region. (b) Wave 11 (§9.1; $d=32$, trained): the exact width lowered $\operatorname{Var}\delta$ by 0.21–0.22 nats² with the exact helper, whose reverse KL fell from 0.019–0.021 to 0.005–0.006 nats; with the learned helper $\operatorname{Var}\delta$ fell by 0.20 and KL changed by 0.003–0.011 (record lines 430–445).

So the bridge width $\tfrac{k}{k+1}\sigma^2\Delta t$ removes the $\Delta t$-independent floor of Proposition 4.6, and the exact chain width removes the remaining $O(\kappa\Delta t)$ term in each harmonic direction.
