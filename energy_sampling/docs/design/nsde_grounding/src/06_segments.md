## 6. Mid-trajectory (segment) residuals

This section treats the segment residual $r_{j:k}$ of (2.8). Nothing in it has been trained: the trainer `analysis/nsde_toys/half_bridge_1d.py` has no $G_\vartheta$, and its route penalty is the single segment $[0,T]$ (§6.2). Added notation: $\mathcal F_t$ is the path filtration; $\mathcal L$ is the generator of physics (§3); $\Lambda_\vartheta:=-\nabla^2G_\vartheta$; a window has $\ell$ steps and length $\tau_w:=\ell\,\Delta t$.

### 6.1 The zero at the optimum

**Proposition 6.1 [PROVED].** Assume $h>0$. Then $\left.\frac{\mathrm dQ^*}{\mathrm dP}\right|_{\mathcal F_t}=h(X_t,t)$, so the conditional density of $Q^*$ against $P$ on $X_{[s,t]}$ given $\mathcal F_s$ is $h(X_t,t)/h(X_s,s)$. With $\log w_{s:t}$ the log-density of $P$ against $F_\theta$ on that segment and $r_{s:t}:=\log w_{s:t}+G_\vartheta(X_t,t)-G_\vartheta(X_s,s)$, at $G_\vartheta=G$

$$ r_{s:t}=\log\frac{\mathrm dQ^*}{\mathrm dF_\theta}\left(X_{[s,t]}\mid\mathcal F_s\right). \tag{6.1}$$

So $r_{s:t}\equiv0$ on every segment iff $F_\theta=Q^*$, and on forward paths $\mathbb E[r_{s:t}\mid\mathcal F_s]$ is minus the KL between the conditional segment laws.

*Proof.* $\mathrm dQ^*/\mathrm dP=\varphi(X_T)$. For bounded $\mathcal F_t$-measurable $\Phi$, $\mathbb E_{Q^*}\Phi=\mathbb E_P[\Phi\,\mathbb E_P(\varphi(X_T)\mid\mathcal F_t)]=\mathbb E_P[\Phi\,h(X_t,t)]$ by the Markov property. Bayes' rule for $\mathcal F_s\subset\mathcal F_t$ gives the ratio; add $\log w_{s:t}$. ∎

**Proposition 6.2 [PROVED] (EM chain).** Let $h_k$ and $Q^*_k$ be the discrete Doob function and twisted kernel of §4.1. With $G_\vartheta(\cdot,t_k)=\log h_k$, on **any** sequence of states from any source,

$$ r_{j:k}=\sum_{i=j}^{k-1}\log\frac{Q^*_i(x_{i+1}\mid x_i)}{F_\theta(x_{i+1}\mid x_i)}. \tag{6.2}$$

*Proof.* Sum Proposition 4.1(ii) over $i=j,\dots,k-1$; its right sides telescope to $\log h_k(x_k)-\log h_j(x_j)$. No anchor is used; at $j=0$, $\log h_0(A)=0$ (§4.1) agrees with the anchor $G_\vartheta(A,0)=0$ of Proposition 6.5. ∎

The numerical check of Proposition 4.1(ii) covers (6.2). The fixed-variance forward cannot equal $Q^*_k$ (§4), so (6.2) stays near zero only on same-noise increments (§5).

### 6.2 Itô form, tie, anchor

**Proposition 6.3 [PROVED].** On paths of a behaviour $\mathrm dX=[b+u_{\rm beh}]\mathrm dt+\sigma\,\mathrm dW^{\rm beh}$ (the forward's $\sigma$), with $G_\vartheta\in C^{2,1}$, $v:=u_\theta-\sigma^2\nabla G_\vartheta$, $\bar u:=\frac12(u_\theta+\sigma^2\nabla G_\vartheta)$ and $\mathcal R_\vartheta:=e^{-G_\vartheta}(\partial_t+\mathcal L)e^{G_\vartheta}=\partial_tG_\vartheta+b\cdot\nabla G_\vartheta+\frac{\sigma^2}{2}(\operatorname{tr}\nabla^2G_\vartheta+|\nabla G_\vartheta|^2)$,

$$ r_{s:t}=\int_s^t\left[\mathcal R_\vartheta+\frac{v\cdot(\bar u-u_{\rm beh})}{\sigma^2}\right]\mathrm dt'-\frac1\sigma\int_s^tv\cdot\mathrm dW^{\rm beh}_{t'}. \tag{6.3}$$

*Proof.* Girsanov: $\log w_{s:t}=-\sigma^{-2}\int u_\theta\cdot(\mathrm dX-b\,\mathrm dt')+(2\sigma^2)^{-1}\int|u_\theta|^2\mathrm dt'$, with $\mathrm dX-b\,\mathrm dt'=u_{\rm beh}\mathrm dt'+\sigma\mathrm dW^{\rm beh}$. Add Itô's formula for $G_\vartheta$. The noise terms give $-\sigma^{-1}v\cdot\mathrm dW^{\rm beh}$; the drift terms give $\mathcal R_\vartheta-u_{\rm beh}\cdot v/\sigma^2+|u_\theta|^2/(2\sigma^2)-\frac{\sigma^2}{2}|\nabla G_\vartheta|^2$, and the last two sum to $v\cdot\bar u/\sigma^2$. ∎

**Corollary 6.4 [PROVED].** (a) If the behaviour has full support on a region $C$, $r_{s:t}=0$ a.s. on all segments in $C$ iff $v=0$ and $\mathcal R_\vartheta=0$ there (the martingale part must vanish first). (b) **Tied**, $u_\theta=\sigma^2\nabla G_\vartheta$: $r_{s:t}=\int_s^t\mathcal R_\vartheta\,\mathrm dt'$ on every same-noise behaviour, a backward-Kolmogorov residual whose Laplacian the Itô increments supply; its zero set does not depend on $u_{\rm beh}$. (c) For positive $f$, $h_f(x,t):=\mathbb E_P[f(X_T)\mid X_t=x]$ gives a zero $(\sigma^2\nabla\log h_f,\log h_f)$; $f\equiv1$ is plain physics. Segments alone fix the route form, never the endpoint law. ∎

**Proposition 6.5 [PROVED] (anchor, telescoping).** Set $G_\vartheta(A,0):=0$ and $G_\vartheta(\cdot,T):=-g_\psi$. For any partition $0=k_0<\dots<k_m=N$, $\sum_ir_{k_{i-1}:k_i}=\log w-g_\psi(x_N)$, the route-penalty residual (§2.4); at the truth it is $\log w+\log\varphi(x_N)$, zero on half-bridge paths. *Proof.* The interior values of $G_\vartheta$ cancel. ∎

The anchor fixes the per-start gauge of $G_\vartheta$ and hands its terminal values to the existing head $g_\psi$; the route penalty is the one-segment case.

### 6.3 The Itô curvature bias of discrete residuals

**Proposition 6.6 [PROVED] (one tied EM step).** Let $u_\theta=\sigma^2\nabla G_\vartheta$, $G_\vartheta$ with bounded derivatives (four in $x$, two in $t$), and $x_{k+1}=x_k+[b+u_{\rm beh}]\Delta t+\sigma\sqrt{\Delta t}\,\xi$, $\xi\sim\mathcal N(0,I)$. Then

$$ r_{k:k+1}=\Delta t\,\mathcal R_\vartheta(x_k,t_k)-\frac{\sigma^2\Delta t}{2}\left(\xi^\top\Lambda_\vartheta\xi-\operatorname{tr}\Lambda_\vartheta\right)+O(\Delta t^{3/2}), \tag{6.4}$$

the remainder having conditional mean $O(\Delta t^2)$; $u_{\rm beh}$ enters only the remainder. The middle term has mean 0 and variance $\frac{\sigma^4\Delta t^2}{2}\|\Lambda_\vartheta\|_F^2$.

*Proof.* (2.4) gives exactly $\log P(y\mid x)-\log F_\theta(y\mid x)=-\nabla G_\vartheta\cdot e+\frac{\sigma^2\Delta t}{2}|\nabla G_\vartheta|^2$, $e:=y-x-b\Delta t$. Taylor: $G_\vartheta(y,t_{k+1})-G_\vartheta(x,t_k)=\Delta t\,\partial_tG_\vartheta+\nabla G_\vartheta\cdot(b\Delta t+e)+\frac12e^\top\nabla^2G_\vartheta e+O(\Delta t^{3/2})$. The $\nabla G_\vartheta\cdot e$ terms cancel; $e=u_{\rm beh}\Delta t+\sigma\sqrt{\Delta t}\,\xi$ gives $\frac12e^\top\nabla^2G_\vartheta e=-\frac{\sigma^2\Delta t}{2}\xi^\top\Lambda_\vartheta\xi+O(\Delta t^{3/2})$; add and subtract $\frac{\sigma^2\Delta t}{2}\operatorname{tr}\Lambda_\vartheta$. The $\Delta t^{3/2}$ terms are odd in $\xi$; $\operatorname{Var}(\xi^\top M\xi)=2\|M\|_F^2$ for symmetric $M$. ∎

The constant $\frac{\sigma^2\Delta t}{2}\operatorname{tr}\Lambda_\vartheta$ is the Itô correction: the step's mean is $\Delta t\,\mathcal R_\vartheta$, Laplacian included. Behaviour noise $\sigma_{\rm beh}$ shifts that mean by $-\frac{\Delta t}{2}(\sigma_{\rm beh}^2-\sigma^2)\operatorname{tr}\Lambda_\vartheta$ (same-noise rule, §5). At $G_\vartheta=G$ the fluctuation is the per-step floor of §4.

**Proposition 6.7 [DERIVED] (windowed squared loss).** Over $\ell$ steps the fluctuations of (6.4) are martingale increments, so

$$ \mathbb E\left[r_{j:j+\ell}^2\right]\approx\tau_w^2\,\mathbb E\left[\bar{\mathcal R}_\vartheta^2\right]+\frac{\sigma^4\Delta t\,\tau_w}{2}\,\mathbb E\|\Lambda_\vartheta\|_F^2, \tag{6.5}$$

$\bar{\mathcal R}_\vartheta$ the window average. Per $\tau_w^2$: the squared PDE residual plus a curvature penalty of relative weight $\sigma^4/(2\ell)$, $\Delta t$-independent for single steps, falling as $1/\ell$, down to the $O(\Delta t)$ floor for whole paths. A squared segment loss therefore flattens $G_\vartheta$. **Gap:** leading order in $\Delta t$; correlation of later $\mathcal R_\vartheta$ with earlier noise dropped (zero where $\mathcal R_\vartheta=0$); short windows.

**Corollary 6.8 [DERIVED] (sharpness family).** For $G_\mu:=(1+\mu)G$ on exact-process paths, $\mathcal R[G]=0$ gives $\mathcal R[G_\mu]=\mu(1+\mu)|u^*|^2/(2\sigma^2)$, and (6.5)$/\tau_w^2=(1+\mu)^2(K_1\mu^2+K_2/\ell)$ with $K_1:=\mathbb E|u^*|^4/(4\sigma^4)$, $K_2:=\sigma^4\mathbb E\|\Lambda\|_F^2/2$. With $K_2/K_1=2\sigma^8\mathbb E\|\Lambda\|_F^2/\mathbb E|u^*|^4$ the stationary points are $\mu=-1$ (physics, loss exactly 0), a local maximum $\mu_-:=\frac{-1-\sqrt{1-8K_2/(K_1\ell)}}{4}\in(-\tfrac12,-\tfrac14]$, and the local minimum

$$ \mu^*=\frac{-1+\sqrt{1-8K_2/(K_1\ell)}}{4}\approx-\frac{K_2}{K_1\ell},\qquad\text{real iff }\ell\ge8K_2/K_1. \tag{6.6}$$

For $\ell<8K_2/K_1$ the loss falls monotonically from the truth to physics; for every $\ell$ physics is the global minimum of the unanchored loss. Same gap as Proposition 6.7.

**Observation 6.9 [MEASURED].** On the 1D ladder ($T=2$, $\Delta t=$ 2e-3, 1e4 exact paths; `SCRATCH/nsde_design_dec04/critic.md` Table 1, `critic/seg_bias_check.py`, local scratch) $K_2/K_1$ = 1.24, 0.33, 0.14, 0.086 at 6.31, 10, 15, 20 kT. (6.6) predicts no stationary point at $\ell=1$ on the first three rungs and at $\ell=5$ on the first, exactly the cells where the Monte Carlo found none; its root gives $-0.056$, $-0.078$, $-0.110$ at (6.31 kT, $\ell=25$), (10, 5), (20, 1) against measured $-0.057$, $-0.073$, $-0.10$ (computed here, `SCRATCH/nsde_grounding_dec14/checks/segments_readouts/numeric_checks.py`, local scratch). At $\ell\ge25$ the drift-KL cost of the measured $\mu^*$ is at most 8e-4 nats on every rung. In the one-parameter family $G+\mu\,(G-G(A,t))\sin(\pi t/T)$ on exact paths (6.3 kT; `SCRATCH/nsde_design_dec04/partition.md` Table 2, `partition/window_bias.py`, local scratch) a per-step loss is minimised at $\mu=-0.40$ to $-0.41$, shrinking the mid-horizon profile of $G$ by 40–41% at every $\Delta t$ from 1e-3 to 8e-3 (0.027 nats, 11% of the bias cost).

Remedies: windows with $\ell\gg8K_2/K_1$; the Itô control variate, subtracting $\frac12(e_\theta^\top\nabla^2G_\vartheta e_\theta-\sigma^2\Delta t\operatorname{tr}\nabla^2G_\vartheta)$, $e_\theta:=x_{k+1}-x_k-(b+u_\theta)\Delta t$, which cut the 41% to 0.3–2.2% [MEASURED, same table] but needs Hessians; or two successors per state and the product of their residuals. This is a candidate explanation of design note Lemma F's per-step bias (`docs/design/neural_sde_enhanced_sampling.md`:254-264).

### 6.4 Detailed balance, SubTB, value matching

**Proposition 6.10 [PROVED].** With the physics reversal from $A$, $\overleftarrow{P}^{\rm phys}_k(x\mid y):=P(y\mid x)p^{\rm EM}_k(x\mid A)/p^{\rm EM}_{k+1}(y\mid A)$, as backward kernel and $\log p^{\rm EM}_k(\cdot\mid A)+G_\vartheta(\cdot,t_k)$ as log-flow, the GFlowNet sub-trajectory-balance residual from step $j$ to $k$ is $-r_{j:k}$; $k=j+1$ is detailed balance. At the truth ($G_\vartheta(\cdot,t_k)=\log h_k$) the flow is the marginal $p^{\rm EM}_kh_k$ of $Q^*_{\rm EM}$ (§4), terminal flow $\pi$. *Proof.* The $p^{\rm EM}$ factors cancel between flows and kernels; the reversal of $Q^*_{\rm EM}$ is $\overleftarrow{P}^{\rm phys}$ because the $h_k$ factors cancel. ∎

So $G_\vartheta$ is SubTB's log-flow without its intractable, start-singular part $\log p^{\rm EM}_k(\cdot\mid A)$. Neighbours: zero detailed-balance or TB loss a.s. under a full-support training law gives the correct terminal law, with no such theorem for SubTB [CITED: Lahlou et al. 2023, §3.3 Thm 1, §3.4 Prop 1, §3.5 Thm 2 parts 2 and 4]; SubTB as nested variational inference [CITED: Malkin et al. 2023, App C]; detailed balance tends to Nelson's identity [CITED: Berner et al. 2025, Prop 3.4]; REACT's off-policy value matching of a tied log committor, whose finite-horizon chain version is the nearest published analogue of (2.8) [CITED: Du et al. 2026 (REACT v4), §4.2 Def 4 eq (52), App G.4]. SubTB itself is Madan et al. 2023 (arXiv:2209.12782) [pointer unchecked]. The anchoring, unanchored blindness and coverage analysis have no published counterpart found.

### 6.5 Degenerate zero sets

**Proposition 6.11 [DERIVED] (exit bound).** Tied, with $\mathcal R_\vartheta=0$ on a space-time region $C$ and $e^{G_\vartheta}=\varphi$ on $C$ at $t=T$: $|e^{G_\vartheta(x,t)}-h(x,t)|\le P(\tau_C<T\mid X_t=x)\sup_{\partial_{\rm lat}C}|e^{G_\vartheta}-h|$, $\tau_C$ physics' exit time from $C$. *Argument:* both solve $(\partial_t+\mathcal L)f=0$ in $C$; stop at $\min(\tau_C,T)$. **Gap:** boundedness and boundary regularity assumed. A downward error (a killing wall) that no path visits therefore persists.

Zero sets that survive the anchor [DERIVED; `SCRATCH/nsde_design_dec04/theory.md` §3]: **D1**, no forward path, data path or segment enters a channel: the killed object of §6.6 zeroes every term. **D2**, a gap between $A$'s covered core and the pass segments keeps a killing wall. **D3**, an additive constant on segments touching no anchor (harmless). **D4**, at $a=1$ every helper is a fixed point of the TB/refit alternation (§5); segments pin the forward on $C$ but the helper only on the forward's support, and learning both directions from residuals alone has infinitely many solutions [CITED: Richter & Berner 2024, §3 first paragraph]. **D5**, near-zeros within the §4 floor. **D6**, increments at $\sigma_{\rm beh}\ne\sigma$ zero another PDE; hot, deterministic or saddle tools may supply seeds, never increments. Unanchored segments are blind to the endpoint law: on OU, 10-step segments before $T/2$ score RMS 7e-4 nats with the true $G$ and 6e-4 with a wrong terminal target, whole anchored paths 0.17 and 1.38 [MEASURED, `SCRATCH/nsde_design_dec04/critic.md` §1.2, `critic/seg_bias_check.py` Part C, local scratch].

### 6.6 The collapsed-channel fixed point

Let $\mathrm{ch1}$ be the event that a path from $A$ never crosses a cut $S_2$ across channel 2, $m(y):=P(\mathrm{ch1}\mid X_T=y)>0$ on the support of $\pi$, and $\mathrm dF^{\rm col}/\mathrm dP:=\mathbf 1_{\rm ch1}\varphi(X_T)/m(X_T)$.

**Proposition 6.12 [PROVED].** (a) On $\mathrm{ch1}$, $\log w=\log p_T(x_N\mid A)+\log m(x_N)-\log\pi(x_N)$ depends on $x_N$ only: the route penalty is zero. (b) With the channel-1 physical bridge as helper, $\delta=-\log Z_U$ on every forward and data path. (c) The maximum-likelihood refit returns that helper; data paths stay in channel 1. (d) $F^{\rm col}$ is physics killed on $S_2$ and h-transformed, so segments avoiding $S_2$ have zero residual under its log Doob function. (e) $\mathrm{KL}(F^{\rm col}\,\|\,P)=\mathrm{KL}(\pi\,\|\,p_T(\cdot\mid A))+\mathbb E_\pi[-\log m]$.

*Proof.* (a), (e): logs and expectations of the density. (b) $F^{\rm col}(x_{1:N})=P(x_{1:N-1}\mid A,x_N)\mathbf 1_{\rm ch1}\pi(x_N)/m(x_N)$ is the helper times $\pi(x_N)$; use (2.7) at $a=1$ ($p_T\to p^{\rm EM}_N$ in discrete time). (c) Gibbs' inequality, the helper family assumed to contain it. (d) $\mathbb E_P[\mathbf 1_{\rm ch1}\varphi/m\mid\mathcal F_t]$ is a survival indicator times a function of $(X_t,t)$; argue as in Proposition 6.1. ∎

The whole loop thus has an exact fixed point that walls off channel 2, with zero residual on every path it generates, data paths included: coverage cannot come from these residuals.

**Proposition 6.13 [PROVED] (signal of a channel-2 path).** If $\log w=g_\psi(x_N)$ on channel-1 paths and $\epsilon_2(y)$ is the forward's channel-2 odds at endpoint $y$ over physics', then over physical channel-2 bridges $\mathbb E[\log w-g_\psi(y)\mid A,X_T=y,\mathrm{ch2}]\ge\log(1/\epsilon_2(y))$. *Proof.* $F_\theta=P\,e^{-\log w}$ gives $\epsilon_2(y)=\mathbb E[e^{-(\log w-g_\psi(y))}\mid A,y,\mathrm{ch2}]$; Jensen. ∎

By Proposition 6.5 this deficit is shared among the path's segments; unsampled paths give nothing. In an exact 16-state ring whose forward is killed by $e^{-1}$, $e^{-4}$, $e^{-16}$ per step in the channel-2 pass, the on-policy gradient per path is 0.100, 3.7e-3, 8.7e-8, against 10, 40, 160 per 30-step physical shot through the pass [MEASURED, exact dynamic programming; `SCRATCH/nsde_design_dec04/coverage.md` Table 2, `coverage/ring_collapse.py`, local scratch]. The excess (e) is 0.0510 nats on ring R (33% of its exact cost 0.1567) and 0.1524 on three-hole H at $T=5$ (8% of 1.9077) [MEASURED, `docs/results/nsde-stage0-exact-2d-2026-12-05.md` Table 1].

### 6.7 What Stage 0 measured

**Observation 6.14 [MEASURED].** Stage 0's part 0c (no training; §2.6) scored the exact state and the collapsed state (upper channel walled by an absorbing grid column) on samples from several sources (Table 6.1). The collapsed state's own paths touched the wall in at most 0.12% of paths, with losses within 0.06 of the exact state's. A composite is a whole path built around a seed drawn in a disc of radius 0.15 at a pass: a physics run backward from the seed until it enters $A$'s core (the points of $A$'s basin within 2 kT of $A$), a pinned bridge from $A$ to that point, and a physics run forward from the seed to $T$. 53% (R) and 66% (H) of composites never reached the core and were dropped; counting their calls, the composite cost is at most 2.9e4 and 6.7e4. Stages 1–2, which train, have not run (§10).

*Table 6.1. Force calls for the mean per-sample loss gap $\Delta L$ (collapsed minus exact) to reach three standard errors, $9\,n_{\rm call}\operatorname{Var}(\Delta L)/(\mathbb E\,\Delta L)^2$ with $n_{\rm call}$ calls per sample; 2e4 samples per cell; ring R ($\beta=3$, $T=2$, $\Delta t=$ 2e-3), three-hole H ($\beta=3$, $T=5$, $\Delta t=$ 5e-3); pieces of $\ell$ = 25 to 500 steps, range over $\ell$. Source: `docs/results/nsde-stage0-exact-2d-2026-12-05.md` Tables 4–5; `analysis/nsde_toys/stage0.py 0c`. Compare the first two rows with the rest.*

| source (consumer) | share touching the wall, R; H | force calls, R | force calls, H |
|---|---|---|---|
| collapsed forward from $A$ (route penalty; $\operatorname{Var}\delta$) | 0; 0.0011 | 2.6e7; 1.6e10 | 5.1e6; 3.4e7 |
| its data paths (route penalty; $\operatorname{Var}\delta$) | 1e-4; 0.0012 | 1.3e7; 7.6e7 | 1.1e7; 8.3e6 |
| force-scaled hot physics from $A$ (route penalty) | 0.029; 0.069 | 1.1e6 | 5.5e5 |
| composites from pass discs (route penalty) | 0.94; 0.54 | 1.8e4 | 3.5e4 |
| physics pieces seeded on the wall (tied segment) | 0.64–0.80; 0.78–0.97 | 595–2.1e4 | 420–5.1e3 |
| physics pieces seeded about 0.6 from it (tied segment) | 0.001–0.054; 0.031–0.44 | 9.9e4–5.9e5 | 8.3e3–1.8e4 |
| collapsed-forward pieces, same discs (tied segment) | 0–0.11; 0.001–0.11 | 4.5e3–1.4e10 | 2.4e3–5.8e5 |

### 6.8 Tied theory and the untied trainer

Corollary 6.4(b), Propositions 6.6–6.7 and Corollary 6.8 assume the tie. The trained recipe (§9) is untied, a free $u_\theta(x,t)$ plus an endpoint head $g_\psi$ and no $G_\vartheta$ inside $(0,T)$; Stage 0 used exact $\log h$, tied by construction. Untied, (6.3) keeps its martingale term, and on forward paths ($\bar u-u_\theta=-v/2$) (6.3) becomes $r=\int[\mathcal R_\vartheta-|v|^2/(2\sigma^2)]\mathrm dt'-\sigma^{-1}\int v\cdot\mathrm dW$, and a short window gives $\mathbb E[r_{j:j+\ell}^2]\approx\tau_w\mathbb E|v|^2/\sigma^2+\tau_w^2\mathbb E[\bar D^2]$, with $\bar D$ the window average of $\mathcal R_\vartheta-|v|^2/(2\sigma^2)$ [DERIVED, gap as Proposition 6.7]: the tie is enforced at weight $\tau_w$, the PDE only at $\tau_w^2$, so short untied windows teach $\sigma^2\nabla G_\vartheta\approx u_\theta$ and little else. Untied, the finite-$\Delta t$ zero set also depends on the behaviour (design note Lemma D; §5). The tie costs one extra backward pass per step and no force calls; it has not been built.
