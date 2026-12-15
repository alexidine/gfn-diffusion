## 5. Training losses

The trainer (`analysis/nsde_toys/half_bridge_1d.py`, docstring lines 34–45; loss at lines 826–842) works in rounds. With the helper frozen, the forward minimises the batch variance of $\delta_a$ (2.7) plus the route penalty $\lambda\,\mathbb E[(\log w-g_\psi(x_N))^2]$, over batches of 64 on-policy and 64 data paths. Between rounds the helper is refit by maximum likelihood on fresh forward paths. This section gives each term's zero set and the reason for this division of labour.

Conventions. All statements are on the EM chain at finite $\Delta t$, with $Q^*_{\rm EM}$, $\varphi^{\rm EM}$, $p^{\rm EM}_N$ from §4. $\mu_{\rm beh}$ is the batch's path law (a behaviour law, §2). *Full support* means a density positive on $(\mathbb R^d)^N$, as any mixture containing a Gaussian-kernel chain has. Helpers are normalised over $x_{1:N-1}$ given $x_N$, with $x_0=A$. $p^F_N(\cdot\mid A)$ and $F_\theta(\cdot\mid x_N,A)$ are the forward's endpoint law and bridge; $P(\cdot\mid x_N,A)$ is the chain's physical bridge.

### 5.1 Log-variance with a fixed helper

**Proposition 5.1 [PROVED].** Fix a helper, and let $\mu_{\rm beh}$ have full support. Then $\operatorname{Var}_{\mu_{\rm beh}}[\delta]=0$ iff

$$
F_\theta(x_{1:N}\mid A)=\pi(x_N)\,\overleftarrow{P}_\eta(x_{1:N-1}\mid x_N),
$$

and then $\delta\equiv-\log Z_U$. Such a forward has endpoint law $\pi$ and the helper's bridges. It equals $Q^*_{\rm EM}$ iff the helper is the physical bridge $P(\cdot\mid x_N,A)$ for $\pi$-almost every $x_N$.

*Proof.* Zero variance means $\delta=C$, $\mu_{\rm beh}$-a.e. for some constant $C$, hence Lebesgue-a.e. So $F_\theta=e^{C}\tilde\pi\,\overleftarrow{P}_\eta$, and integrating both normalised sides over $x_{1:N}$ gives $e^{C}Z_U=1$. Integrating over $x_{1:N-1}$ gives the endpoint law $\pi$; dividing by it gives the bridges. $Q^*_{\rm EM}=\pi\otimes P(\cdot\mid x_N,A)$ by Proposition 4.1. ∎

Precedents: Lahlou et al. 2023 (§3.5, Thm 2, parts 2 and 4) for zero TB loss under a full-support training law in continuous state spaces; Nüsken & Richter 2021 (Def 3.4, eq. (44)) and Richter & Berner 2024 (Def 2.4) for the log-variance loss under any behaviour law. Berner et al. 2025 (Prop 3.3) show that TB and VarGrad are consistent for any constant, under assumptions (bounded positive start and target densities, Lipschitz drifts; their App B.1) that exclude a point start.

So the helper decides which transport from the point $A$ to $\pi$ is learned. With the Brownian bridge as a fixed helper (the PIS and GFN-diffusion choice), the target on OU (curvature 1, $\beta=5$, $A=2$, $T=2$, $\Delta t=0.02$) costs $\mathrm{KL}(\pi\otimes\text{BB}\,\|\,P)=0.907$ nats, against the minimum 0.1773 (design note Table 5a, `docs/design/neural_sde_enhanced_sampling.md:700-709`, closed form).

### 5.2 The combined loss and its endpoint law

**Proposition 5.2 [PROVED].** For $a\in[0,1]$, any forward and any helper,

$$
\mathbb E_{F_\theta}[\delta_a]=a\,\mathrm{KL}(F_\theta\,\|\,\pi\otimes\overleftarrow{P}_\eta)+(1-a)\,\mathrm{KL}(F_\theta\,\|\,P)-a\log Z_U=\mathrm{KL}(F_\theta\,\|\,M_a)-\log\bar n_a, \tag{5.1}
$$

$$
M_a:=\frac{(\tilde\pi\,\overleftarrow{P}_\eta)^a\,P^{1-a}}{\bar n_a},\qquad\bar n_a:=\int(\tilde\pi\,\overleftarrow{P}_\eta)^aP^{1-a}\,\mathrm dx_{1:N}.
$$

Times $1+c$, with $a=c/(1+c)$, the middle expression is the design note's $c\,\mathrm{KL}(F\,\|\,\pi P_B)+\mathrm{KL}(F\,\|\,P)$ up to the constant $c\log Z_U$ (design note §3.19 item 9). Minimised jointly over forwards and helpers, (5.1) attains its minimum $-\log n_a-a\log Z_U$ at

$$
F^*=\rho_a\otimes P(\cdot\mid x_N,A),\qquad\overleftarrow{P}{}^*_\eta=P(\cdot\mid x_N,A),\qquad\rho_a:=\frac{\pi^a\,(p^{\rm EM}_N)^{1-a}}{n_a},\quad n_a:=\int\pi^a(p^{\rm EM}_N)^{1-a}. \tag{5.2}
$$

For $a\in(0,1)$ this minimiser is unique. $F^*$ is the Doob transform of $P$ with terminal weight $(\varphi^{\rm EM})^a/n_a$. Moreover $(1+c)(-\log n_a)=\mathrm D_a(\pi\,\|\,p^{\rm EM}_N)$, where $\mathrm D_a(\mu\,\|\,\nu):=(a-1)^{-1}\log\int\mu^a\nu^{1-a}$ is the Rényi divergence of order $a$ (unrelated to the code's `D_theta`). It tends to the chain's exact cost $\mathrm{KL}(\pi\,\|\,p^{\rm EM}_N)$ as $a\to1$.

*Proof.* Write $\delta_a=a[\log F_\theta-\log(\tilde\pi\overleftarrow{P}_\eta)]+(1-a)[\log F_\theta-\log P]$, take $\mathbb E_{F_\theta}$, and use $\tilde\pi=Z_U\pi$. For the second form, note $\log F_\theta-\log M_a=\delta_a+\log\bar n_a$. For the joint minimum, split both KLs by the chain rule into an endpoint part and a bridge part:

$$
\underbrace{a\,\mathrm{KL}(p^F_N\,\|\,\pi)+(1-a)\,\mathrm{KL}(p^F_N\,\|\,p^{\rm EM}_N)}_{=\ \mathrm{KL}(p^F_N\|\rho_a)-\log n_a}+\mathbb E_{p^F_N}\Big[a\,\mathrm{KL}\big(F_\theta(\cdot\mid x_N)\,\|\,\overleftarrow{P}_\eta\big)+(1-a)\,\mathrm{KL}\big(F_\theta(\cdot\mid x_N)\,\|\,P(\cdot\mid x_N,A)\big)\Big].
$$

For $a\in(0,1)$ the bracket is non-negative and vanishes iff the forward's bridges, the helper and the physical bridge all coincide. The endpoint part is minimised at $p^F_N=\rho_a$. Since $\rho_a/p^{\rm EM}_N=(\varphi^{\rm EM})^a/n_a$, $F^*$ is that Doob transform. Finally, $-\log n_a=(1-a)\,\mathrm D_a$ and $(1+c)(1-a)=1$. The Rényi divergence tends to KL as $a\to1$: differentiate $\log\int\mu^a\nu^{1-a}$ at $a=1$. ∎

At $a=1$ the bridge term's physical part has weight zero, so the joint minimum is degenerate (Corollary 5.7).

**Remark 5.3 [MEASURED].** On OU, $-(1+c)\log n_a$ = 0.0883, 0.1610, 0.1755 and 0.17723 nats at $c=1$, 10, 100 and 1e4, against $\mathrm{KL}=0.17725$ (design note §3.19 item 9, `:747-754`; `SCRATCH/nsde_design_nov24/check_owner_idea/ou_checks.py`, local scratch). On the 1D double-well toy at $c=1$, $\rho_a$ puts 1.4% of its mass in $B$, against $\pi(B)=8.5\%$ (`SCRATCH/nsde_toys/doc/half_bridge_report.html:238`).

**Corollary 5.4 [PROVED] (on-policy gradient; centring).** (i) If the batch is drawn from $F_\theta$ and held fixed, then $\nabla_\theta\operatorname{Var}[\delta_a]=2\nabla_\theta\mathrm{KL}(F_\theta\,\|\,M_a)$. (ii) At the joint minimum, $\delta_a\equiv-\log n_a(A)-a\log Z_U$. This depends on the start for $a\in(0,1)$; at $a=1$ it is $-\log Z_U$ for every start ($a=0$, plain physics, gives 0). So a batch pooling starts may be centred once only at $a=1$.

*Proof.* (i) Only $\log F_\theta$ in $\delta_a$ depends on $\theta$, so $\nabla_\theta\operatorname{Var}=2\mathbb E[(\delta_a-\mathbb E\delta_a)\nabla_\theta\log F_\theta]$. Also $\nabla_\theta\mathbb E_{F_\theta}\delta_a=\mathbb E[\delta_a\nabla_\theta\log F_\theta]+\mathbb E[\nabla_\theta\log F_\theta]$, and the score has mean zero. Apply (5.1). (ii) Substitute (5.2) in (2.7). ∎

(i) is the on-policy equivalence of Nüsken & Richter 2021 (Prop 4.3) and Malkin et al. 2023 (§2.3, Prop 1, eqs. (7)–(8)), which holds on-policy only. (ii) is the trainer's `--center` rule (docstring lines 55–59).

### 5.3 Helper identifiability

**Proposition 5.5 [PROVED] (the squared residual does not pin the helper).** For every helper, the pair $(M_a(\overleftarrow{P}_\eta),\overleftarrow{P}_\eta)$ has $\delta_a\equiv-\log\bar n_a$ on every path, so $\operatorname{Var}\delta_a=0$. At $a=1$ this pair is $(\pi\otimes\overleftarrow{P}_\eta,\overleftarrow{P}_\eta)$. On this whole family the helper gradient of the variance loss, $-2a\operatorname{Cov}(\delta_a,\nabla_\eta\log\overleftarrow{P}_\eta)$, is zero. The gradient of the expected residual, $\nabla_\eta\mathbb E_{F_\theta}[\delta_a]=-a\,\mathbb E_{F_\theta}[\nabla_\eta\log\overleftarrow{P}_\eta]$, is not, for $a<1$ and a non-physical helper. At $a=1$ it vanishes too, since the forward's bridge is then the helper itself (Corollary 5.7).

*Proof.* Substitute $\log M_a=a\log(\tilde\pi\overleftarrow{P}_\eta)+(1-a)\log P-\log\bar n_a$ into (2.7). ∎

So $\operatorname{Var}\delta_a$ minimised over $(\theta,\eta)$ together has exact zeros indexed by the helper. Richter & Berner 2024 (§3, first paragraph, eq. (9)) state this non-uniqueness for learned forward–backward pairs, and note that fixing the backward or adding the Schrödinger-bridge regularisation restores uniqueness. On OU: $\operatorname{Var}\delta\le$ 2.3e-23 at $M_a$ of the Brownian bridge, the bridge of an OU chain with half the true curvature, and the physical bridge, for $c=1$ and 10. Their combined KLs at $c=1$ are 0.429, 0.257 and 0.088 nats (design note `:755-758`; `ou_checks.py`, local scratch).

**Proposition 5.6 [PROVED] (maximum-likelihood refit).** For a fixed forward, the helper that maximises $\mathbb E_{F_\theta}[\log\overleftarrow{P}_\eta(x_{1:N-1}\mid x_N)]$ over all helpers is the forward's own bridge $F_\theta(\cdot\mid x_N,A)$, unique on the forward's support. Exact alternation then behaves as follows. Write the round-$r$ bridge log-ratio as $L_r:=\log[F_r(\cdot\mid x_N,A)/P(\cdot\mid x_N,A)]$. Set the helper to $F_r$'s bridge and the forward to $M_a$ of that helper. Then

$$
L_{r+1}=a\,L_r-\log\omega_r(x_N),\qquad\omega_r(x_N):=\int\overleftarrow{P}_\eta^{\,a}\,P(\cdot\mid x_N,A)^{1-a}\,\mathrm dx_{1:N-1}\le1. \tag{5.3}
$$

For $a<1$ the bridges contract to the physical ones and the endpoint law tends to $\rho_a$. At $a=1$ every helper is a fixed point.

*Proof.* $\mathbb E_{F_\theta}\log\overleftarrow{P}_\eta=-\mathbb E_{p^F_N}\mathrm{KL}\big(F_\theta(\cdot\mid x_N)\,\|\,\overleftarrow{P}_\eta\big)+\text{const}(\theta)$. Next, $M_a\propto[\tilde\pi^a(p^{\rm EM}_N)^{1-a}](x_N)\cdot\overleftarrow{P}_\eta^{\,a}P(\cdot\mid x_N,A)^{1-a}$; normalising the second factor over $x_{1:N-1}$ gives (5.3). $\omega_r\le1$ follows from Hölder, with equality iff the helper is physical. Iterating, $L_r=a^rL_0+f_r(x_N)$, and the bridge's normalisation gives $f_r(x_N)=-\log\mathbb E_{P(\cdot\mid x_N,A)}\big[e^{a^rL_0}\big]$. All kernels are Gaussian with full support, so $L_0$ is finite everywhere and, for $a<1$, $a^rL_0\to0$ pointwise; since $e^{a^rL_0}\le1+e^{L_0}$ and $\mathbb E_{P(\cdot\mid x_N,A)}[e^{L_0}]=1$, dominated convergence gives $f_r\to0$ and $\omega_r\to1$. ∎

The refit follows the expected-residual gradient of Proposition 5.5, not the variance gradient. Published forms: ASBS corrector matching, a backward half bridge for a general base drift (Liu et al. 2025, §4, Thm 4.2); mean matching (De Bortoli et al. 2021, Prop 3); Vargas et al. 2021 (§3.1, Thm 1). Sanokowski et al. 2025 (abstract) state that log-variance equals reverse KL only while the noising process, our helper, is not learned. `fit_helper` (`half_bridge_1d.py:425-457`) regresses $(x_k-x_{k+1})/\Delta t-b^{\rm pin}$ on $b^{\rm res}_\eta$ with weights $(k+1)/k$: the Gaussian log-likelihood of steps of variance $\tfrac{k}{k+1}\sigma^2\Delta t$, maximised over the mean on forward paths. On OU the per-round contraction ratios were 0.2000, 0.5000, 0.8000 and 0.9500 at $a$ = 0.2, 0.5, 0.8 and 0.95 (design note Table 5c, H3, `:866`; `helper_check/refuter/check_alternation.py`, local scratch). Since $M_a$'s endpoint law is $\propto\tilde\pi^a(p^{\rm EM}_N)^{1-a}\omega_r$, the forward avoids endpoints where the helper is wrong (Table 5c's "leaks hide themselves").

**Corollary 5.7 [PROVED].** At $a=1$ (code $c=\infty$) the variance loss plus maximum-likelihood refits has every $(\pi\otimes\overleftarrow{P}_\eta,\overleftarrow{P}_\eta)$ as a fixed point. Selecting physical bridges then needs another term. The trained recipe uses the route penalty for this and keeps $a=1$ in every round (§9).

*Proof.* Proposition 5.5 at $a=1$ and Proposition 5.6: the refit of $\pi\otimes\overleftarrow{P}_\eta$ returns $\overleftarrow{P}_\eta$. ∎

### 5.4 The route penalty

**Proposition 5.8 [PROVED].** Let $F_\theta$ have full support. Then $\log w$ (2.6) is $F_\theta$-a.e. a function of $x_N$ alone iff $F_\theta(\cdot\mid x_N,A)=P(\cdot\mid x_N,A)$ for $p^F_N$-a.e. $x_N$. In that case

$$
\log w=\log p^{\rm EM}_N(x_N\mid A)-\log p^F_N(x_N\mid A),\qquad\text{equal to }-\log\varphi^{\rm EM}(x_N)\text{ when }p^F_N=\pi.
$$

*Proof.* Disintegrate both laws: $\log w=\log(p^{\rm EM}_N/p^F_N)(x_N)+\log[P(\cdot\mid x_N,A)/F_\theta(\cdot\mid x_N,A)]$. If $\log w=f(x_N)$, the bridge ratio is a function $C(x_N)$ alone. Integrating it over $x_{1:N-1}$ against the forward's bridge gives $C\equiv1$, since both bridges are normalised. The converse is immediate. ∎

For a fixed forward, the penalty $\lambda\,\mathbb E_{\mu_{\rm beh}}[(\log w-g_\psi(x_N))^2]$ is minimised over $g_\psi$ at $\mathbb E_{\mu_{\rm beh}}[\log w\mid x_N]$. There it equals $\lambda\,\mathbb E\operatorname{Var}_{\mu_{\rm beh}}(\log w\mid x_N)$, which is zero iff the bridges are physical on the behaviour's support. At the half-bridge $g_\psi=-\log\varphi^{\rm EM}$ and $\pi e^{g_\psi}=p^{\rm EM}_N$, so $g_\psi$ reads out where physics goes (§7). The continuous-time root is the reciprocal-class statement of Léonard, Rœlly & Zambrini 2014 (Thm 2.13 with Prop 2.5): $\mathrm dQ/\mathrm dR=h(X_0,X_T)$ with $X_0=A$ fixed. As a loss it is Nüsken & Richter's log-variance loss (eq. (44)) with a learned terminal function; no paper found uses it to certify physical bridges. Limits: plain physics ($\log w\equiv0$) and every $\rho_a\otimes P(\cdot\mid x_N,A)$ are exact zeros, so the endpoint must come from $\delta$. The fixed-variance forward reaches physical discrete bridges only to the floor of §4. The trainer also applies the penalty to data paths (`half_bridge_1d.py:838-842`); Remark 5.14 argues they are same-noise behaviour to leading order in $\Delta t$.

**Corollary 5.9 [PROVED] (joint zero set at $a=1$).** Let $\mu_{\rm beh}$ have full support. If $\operatorname{Var}_{\mu_{\rm beh}}[\delta]=0$ and the route penalty is zero, then $F_\theta=Q^*_{\rm EM}$, and the refit of Proposition 5.6 returns $P(\cdot\mid x_N,A)$.

*Proof.* Proposition 5.1 gives $F_\theta=\pi\otimes\overleftarrow{P}_\eta$, and Proposition 5.8 makes these bridges physical; then apply Proposition 4.1. ∎

Full support is where this fails in practice: a channel that no path enters is invisible to both terms (the collapsed fixed point, §6). On OU, the residual variance of $\log w$ after an exact quadratic regression on $x_N$ was 8.5e-28 at $\pi\otimes$physical bridges and 8.4e-28 at $\rho_a\otimes$physical ($c=10$). It was 1.95 nats² at $\pi\otimes$BB and 1.49 at $M_a$(BB) ($c=10$), with 40,000 paths each (design note `:770-777`, `ou_checks.py`). Trained evidence that the term is load-bearing is in §9.

### 5.5 Off-policy validity

**Proposition 5.10 [PROVED].** With the helper fixed, the forwards with $\operatorname{Var}_{\mu_{\rm beh}}[\delta_a]=0$ are $M_a(\overleftarrow{P}_\eta)$ (when it lies in the forward's class), for every behaviour law $\mu_{\rm beh}$ with full support. The zero set of the route penalty likewise does not depend on $\mu_{\rm beh}$.

*Proof.* Proposition 5.1's argument with $\tilde\pi\overleftarrow{P}_\eta$ replaced by $(\tilde\pi\overleftarrow{P}_\eta)^aP^{1-a}$. Proposition 5.8 uses only full support. ∎

So the data paths, and endpoint reweighting such as `--data_B_share` (docstring lines 30–32), change where the residual is sampled and its gradient, not its zero. Caveats: off-policy the gradient is no longer $2\nabla\mathrm{KL}$ (Malkin et al. 2023, §2.3); when the zero is unreachable, as on the chain with fixed-variance kernels wherever $\Lambda_k\neq0$ (§4), the least-squares point depends on $\mu_{\rm beh}$ (§5.7); and the refit's target, the forward's bridge, needs forward paths, or other paths reweighted by $\mathrm dF_\theta/\mathrm d\mu_{\rm beh}$.

### 5.6 The same-noise rule

Every term above is built from kernels of variance $\sigma^2\Delta t$ (for $P$ and $F_\theta$) or $s_k^2$ (for the helper).

**Proposition 5.11 [PROVED] (laws at different noise separate).** Let $\mu_{\rm beh}$ be an EM chain with any drift and noise $\sigma_{\rm beh}$. Then

$$
\mathrm{KL}(\mu_{\rm beh}\,\|\,P)\ge N\,\frac d2\left(\frac{\sigma^2_{\rm beh}}{\sigma^2}-1-\log\frac{\sigma^2_{\rm beh}}{\sigma^2}\right),
$$

which grows like $N=T/\Delta t$ when $\sigma_{\rm beh}\neq\sigma$.

*Proof.* Per step, the KL between Gaussians with covariances $\sigma^2_{\rm beh}\Delta t\,I$ and $\sigma^2\Delta t\,I$ is the summand above plus a non-negative mean term. Sum by the chain rule. ∎

In continuous time the laws are mutually singular: the quadratic variation $\sum_k\lvert x_{k+1}-x_k\rvert^2$ converges to $\sigma^2_{\rm beh}dT$ along refining grids [Liptser & Shiryaev, *Statistics of Random Processes I*, Ch. 7; pointer unchecked]. Särkkä & Solin 2019 (Thm 7.4) assume a common diffusion matrix. So no usable importance weight turns hot paths into $\sigma$-paths. A residual mixing kernels of different noise, such as a helper or reference at $\sigma'\neq\sigma$ against a $\sigma$ forward, contains $\sum_k\tfrac12\lvert x_{k+1}-x_k\rvert^2[(\sigma'^2\Delta t)^{-1}-(\sigma^2\Delta t)^{-1}]$, whose variance grows like $N$ (design note Lemma C(c), `:206`).

**Proposition 5.12 [DERIVED] (what a σ-residual measures on σ_beh paths).** Take the exact optimum $u_\theta=u^*=\sigma^2\nabla G$ with $G=\log h$. Let $X$ be any continuous semimartingale from $A$ with quadratic variation $\sigma^2_{\rm beh}t\,I$ and any drift. Read $\log w$ as the path functional $-\sigma^{-2}\int u\cdot(\mathrm dX-b\,\mathrm dt)+(2\sigma^2)^{-1}\int\lvert u\rvert^2\mathrm dt$. Then

$$
\log w+\log\varphi(X_T)=\tfrac12(\sigma^2_{\rm beh}-\sigma^2)\int_0^T\operatorname{tr}\nabla^2G(X_t,t)\,\mathrm dt. \tag{5.4}
$$

At $\sigma_{\rm beh}=\sigma$ the right side is zero on paths of every drift: any drift at the model's noise is valid behaviour. At $\sigma_{\rm beh}\neq\sigma$ the exact optimum leaves a path-dependent residual, so the loss's zero moves. Gaps: $G$ is assumed $C^{2,1}$ with the stochastic integrals defined under the behaviour law, and the chain version below holds to first order in $\Delta t$.

*Proof.* Itô under quadratic variation $\sigma^2_{\rm beh}$ gives $G(X_T,T)-G(A,0)=\int(\partial_tG+\tfrac12\sigma^2_{\rm beh}\operatorname{tr}\nabla^2G)\,\mathrm dt+\int\nabla G\cdot\mathrm dX$. Substitute $\int\nabla G\cdot\mathrm dX$ into $\log w=-\int\nabla G\cdot\mathrm dX+\int\nabla G\cdot b\,\mathrm dt+\tfrac12\sigma^2\int\lvert\nabla G\rvert^2\mathrm dt$. Then use the backward equation $\partial_tG+b\cdot\nabla G+\tfrac12\sigma^2(\operatorname{tr}\nabla^2G+\lvert\nabla G\rvert^2)=0$, with $G(A,0)=0$ and $G(\cdot,T)=\log\varphi$. ∎

On the chain, take the forward's mean equal to $Q^*_k$'s. By Proposition 4.1(ii) and (4.2), the per-step $\log w$ is $-[\log h_{k+1}(y)-\log h_k(x)]+\tfrac12\log\det(I+\sigma^2\Delta t\Lambda_k)-\tfrac12(y-\text{mean})^\top\Lambda_k(y-\text{mean})$. On an increment of noise $\sigma_{\rm beh}$, the last two terms have mean $\tfrac12\Delta t(\sigma^2_{\rm beh}-\sigma^2)\operatorname{tr}\nabla^2G+O(\Delta t^2)$, the per-step form of (5.4). The total is $O(T)$: a moved zero, not a divergence. The rule belongs to the fixed-variance class; the exact kernel $Q^*_k$ has zero residual on any pair of states (Proposition 4.1(ii)), so a learned covariance (4.2) would lift it, exactly on OU where $Q^*_k$ is that Gaussian and to the order of (4.2) elsewhere (untested; `docs/design/nsde_segment_losses.md:69`).

**Corollary 5.13 [PROVED] (force-scaled hot paths).** Run a hot chain with the true force, noise $\sigma^2_{\rm hot}=2/\beta_{\rm hot}$ and step $\Delta t_{\rm hot}=\Delta t\,\beta_{\rm hot}/\beta$. Its increments are $x'=x+(\beta_{\rm hot}/\beta)\,b(x)\Delta t+\sigma\sqrt{\Delta t}\,\xi$: those of the drift $(\beta_{\rm hot}/\beta)b$ at the model's $\sigma$ and step $\Delta t$. Such paths are valid behaviour. The same hot run at step $\Delta t$ is not.

*Proof.* $\sigma^2_{\rm hot}\Delta t_{\rm hot}=\sigma^2\Delta t$ and $b\,\Delta t_{\rm hot}=(\beta_{\rm hot}/\beta)\,b\,\Delta t$. ∎

This is the memo's re-timed hot run (`nsde_segment_losses.md:82`). `SCRATCH/nsde_design_dec04/critic.md:108` states the force factor inverted; $\beta_{\rm hot}/\beta<1$ is correct.

**Remark 5.14 [DERIVED] (data paths are same-noise behaviour).** The helper's $\tfrac{k}{k+1}\sigma^2\Delta t$ is the variance of $x_k$ given $x_{k+1}$; the per-step form of (5.4) uses the law of $x_{k+1}$ given $x_k$. If the helper is the exact reversal of a chain with noise $\sigma$ (Propositions 4.5, 4.8), data paths are $\pi\otimes$ that chain's bridges, a Doob transform of the chain, whose forward kernels have covariance $\sigma^2\Delta t(I+O(\Delta t))$ by (4.2): same-noise behaviour with another drift. In a 1D Gaussian check ($x_N\sim\mathcal N(0,0.2)$, $A=2$, $T=1$, $\sigma^2=0.4$, $\Delta t=0.02$) the forward conditional variance stayed within 2% of $\sigma^2\Delta t$ at every step, $k=0$ included; with a linear residual drift in the helper, within 10%, falling to 2% at $\Delta t=0.0025$ (`SCRATCH/nsde_grounding_dec14/checks/discrete_losses/data_path_increments.py`, local scratch). Gap: for a learned helper this rests on that check. The memo (`:71`) and `theory.md` D6 read $\tfrac{k}{k+1}$ as a forward-time noise deficit (an $O(\Delta t\log N)$ shift); their conclusion, a bias vanishing as $\Delta t\to0$, stands, their mechanism does not.

**Table 5.1 [MEASURED].** Mean residual at the fixed-variance tied optimum ($u=\sigma^2\nabla\log h$, step variance $\sigma^2\Delta t$) by source of increments; three independent checks, 1e4–4e4 paths each (memo Table 1, `nsde_segment_losses.md:73-78`; `SCRATCH/nsde_design_dec04/` `theorist/segment_checks.py`, `coverage/dw_checks.py`, `critic/hot_source_check.py`, local scratch). Compare same-noise and other-drift columns with zero, and noise-heated values with the (5.4) prediction in brackets.

| check (unit of the residual) | same-noise source | noise-heated, $\sigma^2_{\rm beh}/\sigma^2$ (prediction) | another drift at $\sigma$ |
|---|---|---|---|
| OU, $T=0.5$, $\Delta t=0.0025$ (nats per unit time) | +0.001 to −0.039 (shrinks ∝ $\Delta t$) | +0.550, 2.25 (+0.570) | −0.012 (constant push) |
| 1D double well, 200-step segments from the barrier top (nats per segment) | 0.0048 ± 0.0005 | −0.227 ± 0.003, 2.25 (−0.236) | 0.0025 ± 0.0005 (drift $-0.44U'$) |
| 6.3 kT ladder, full paths (nats per path) | −0.002 | +0.616, 2 (+0.617) | +0.001 (force-scaled, Corollary 5.13) |

### 5.7 The finite-Δt off-policy shift

**Proposition 5.15 [DERIVED] (design note Lemma D).** Consider one step from $x$. Let $Q^*_k$ have the Gaussian form (4.2) with mean $x+[b+u_Q]\Delta t$; let the forward have mean $x+[b+u]\Delta t$ and variance $\sigma^2\Delta t$; and let behaviour increments $y$ have mean $x+[b+u_{\rm beh}]\Delta t$ and any symmetric noise. Write $m_Q$, $m_F$ and $y_{\rm beh}$ for these three means. Fit $\log F_\theta(y\mid x)-\log Q^*_k(y\mid x)$ by least squares over $m_F$, up to a free constant for each $x$. The minimum is at

$$
u-u_Q=\sigma^2\Delta t\,\Lambda_k\,(u_Q-u_{\rm beh}). \tag{5.5}
$$

On-policy ($u_{\rm beh}=u$) the fit is exact, $u=u_Q$. The shift depends on the behaviour's mean, not its noise. Its cost is $\tfrac{\sigma^2\Delta t^2}{2}\,\mathbb E\lvert\Lambda_k(u_Q-u_{\rm beh})\rvert^2$ nats per unit time, i.e. $O(\Delta t^2)$. The gaps are two. The fit is per step with a constant per state, whereas a path loss has one constant per path, which is how the noise level re-enters through (5.4). And $\Lambda_k$ is taken as locally constant, which is exact in the OU affine class.

*Proof.* $\log F_\theta-\log Q^*_k=y^\top[m_F/(\sigma^2\Delta t)-(S^*_k)^{-1}m_Q]+\tfrac12y^\top\Lambda_ky+\text{const}$, using $(S^*_k)^{-1}=(\sigma^2\Delta t)^{-1}I+\Lambda_k$. Put $y=y_{\rm beh}+z$ with $z$ centred and symmetric. The parts linear and quadratic in $z$ are uncorrelated, so the variance is smallest when the linear coefficient $m_F/(\sigma^2\Delta t)-(S^*_k)^{-1}m_Q+\Lambda_ky_{\rm beh}$ vanishes. That gives $m_F=m_Q+\sigma^2\Delta t\,\Lambda_k(m_Q-y_{\rm beh})$; insert the means. ∎

On an OU check at $\Delta t=0.02$ whose terminal weight is a Gaussian soft constraint of width 0.3 ($\Delta t/\text{width}^2=0.22$; not the fixture of §8.2), the learned drift's relative L2 error was 14.2% with the behaviour drift at half the optimum, 0.6% on-policy, and 1.0% with the correct mean and noise ×1.5 (design note `:236-241`; `SCRATCH/nsde_design_nov24/verify_simple/`, local scratch). On the 1D barrier ladder with physics as behaviour, (5.5) costs at most 1.97e-5 nats at 6.3 kT and 3.04e-4 at 20 kT (`SCRATCH/nsde_design_dec10/theory/anneal_1d.py` → `anneal_1d.json`; labelled DERIVED there, local scratch). This shift is distinct from the EM time-reversal defect $C_{dt}$, which appears only with an EM backward kernel (design note `:210-216`).
