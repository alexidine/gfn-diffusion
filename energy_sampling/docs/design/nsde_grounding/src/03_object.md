## 3. The object

This section states the problem the sampler solves, proves its solution, derives the consequences later sections use, and places the object among published ones. Time is continuous here; §4 gives the discrete version, in which $p^{\rm EM}_N$ replaces $p_T$.

Notation added in this section. $\mathcal L f := b\cdot\nabla f + \frac{\sigma^2}{2}\operatorname{tr}\nabla^2 f$ is the generator of physics and $\mathcal L^\dagger f := -\nabla\cdot(bf) + \frac{\sigma^2}{2}\operatorname{tr}\nabla^2 f$ its Fokker–Planck adjoint; the Laplacian is always written $\operatorname{tr}\nabla^2$. $\mathbb E_x$ is expectation under physics started at $x$. $P^y := P(\cdot\mid X_T = y)$ is the physical bridge from $A$ to $y$. For a path law $F$ from $A$ ($F_\theta$ is one), $\mu_F$ is the law of $X_T$ under $F$, $F^y := F(\cdot\mid X_T=y)$, and $F_{[0,t]}$ is $F$ restricted to paths on $[0,t]$.

### 3.1 The problem

**Definition 3.1 (half-bridge problem).** Given $U$, $\beta$, a start point $A$ and a horizon $T$, find

$$ Q^* = \operatorname{argmin}\left\{\mathrm{KL}(F\,\|\,P)\;:\; F \text{ a path law on } [0,T],\; F(X_0 = A) = 1,\; \mu_F = \pi\right\}. \tag{3.1}$$

- For a law $F_\theta$ of (2.2), $\mathrm{KL}(F_\theta\,\|\,P) = \frac{1}{2\sigma^2}\mathbb E_F\int_0^T|u_\theta|^2\,\mathrm dt$ (§2.4). So (3.1) asks for the bias of least mean square (in units of $1/(2\sigma^2) = \beta/4$) that makes physics from $A$ end Boltzmann at $T$. The minimiser over all path laws is a law of (2.2) with a Markov bias (Theorem 3.2), so restricting to (2.2) loses nothing.
- (3.1) is a Schrödinger half-bridge: only the time-$T$ marginal is constrained. The time-0 marginal is $\delta_A$ by construction. The full bridge constrains both (§3.5).
- Start amortisation poses one problem (3.1) per $A$; the problems do not interact at the optimum. Where the start matters we write $h(x,t;A)$ and $u^*(x,t;A)$.

Standing assumptions (S). (S1) $U\in C^2$ is confining, (2.1) has a unique non-explosive strong solution, physics is ergodic with invariant density $\pi$, and $p_t(\cdot\mid A)$ is positive and smooth for $t>0$. (S2) $\mathrm{KL}(\pi\,\|\,p_T(\cdot\mid A))<\infty$. (S3) $h$ is finite, positive and $C^{2,1}$ on $\mathbb R^d\times[0,T]$.

The cited theorems assume more. Tzen & Raginsky (2019) take $b$ bounded and Lipschitz; Raginsky (2024) assumption (R2) takes $b$ globally Lipschitz with linear growth. Neither holds for the quartic wells of §8. The proof below uses only (S), plus, for (3.2)–(3.4), a control with $\mathbb E_F\int_0^T|u_\theta-u^*|^2\,\mathrm dt<\infty$ for which Girsanov's formula holds.

### 3.2 The theorem

**Theorem 3.2 [CITED: Tzen & Raginsky 2019, Thm 2.1 and eqs (2.8)–(2.10); Raginsky 2024, §5.2 eqs (26)–(28); Vargas et al. 2021, eq (8) with App. D Thm 3; Léonard 2014, Prop 2.3 with App. A eq (A.8)].** Under (S):

1. (3.1) has the unique minimiser $Q^*$ with $\mathrm dQ^*/\mathrm dP = \varphi(X_T)$. The minimum, the exact cost, is $\mathrm{KL}(Q^*\,\|\,P) = \mathrm{KL}(\pi\,\|\,p_T(\cdot\mid A))$.
2. $Q^*$ is Markov: it is the Doob h-transform of $P$ by $h$ of (2.3), and $\mathrm dQ^*_{[0,t]}/\mathrm dP_{[0,t]} = h(X_t,t)$.
3. $Q^*$ is the law of (2.2) with $u_\theta = u^* := \sigma^2\nabla\log h = \sigma^2\nabla G$.
4. For a law $F_\theta$ of (2.2) with the same $\sigma$ and the integrability stated in §3.1,

$$ \log\frac{\mathrm dF_\theta}{\mathrm dQ^*} = \frac{1}{\sigma}\int_0^T (u_\theta - u^*)\cdot\mathrm dW^F_t + \frac{1}{2\sigma^2}\int_0^T|u_\theta - u^*|^2\,\mathrm dt, \tag{3.2}$$

$$ \mathrm{KL}(F_\theta\,\|\,Q^*) = \frac{1}{2\sigma^2}\mathbb E_F\int_0^T|u_\theta-u^*|^2\,\mathrm dt, \qquad \mathrm{KL}(Q^*\,\|\,F_\theta) = \frac{1}{2\sigma^2}\mathbb E_{Q^*}\int_0^T|u_\theta-u^*|^2\,\mathrm dt, \tag{3.3}$$

$$ \mathrm{KL}(F_\theta\,\|\,P) = \mathrm{KL}(F_\theta\,\|\,Q^*) + \mathbb E_F\left[\log\varphi(X_T)\right]. \tag{3.4}$$

Pointer map. Item 1 is Vargas et al. eq (8), the closed-form half-bridge for an arbitrary reference (their App. D Thm 3 proves the time-0 version; time $T$ follows by symmetry), and Léonard Prop 2.3 with the additivity (A.8). Items 2–3 are Tzen & Raginsky Thm 2.1 (unit noise, horizon 1, a terminal weight that we take to be $\varphi$) and Raginsky §5.2 (nonrandom start $z$; the optimal density is the terminal weight at $X_T$ over its conditional mean at $(z,0)$, here $\varphi(X_T)/h(A,0) = \varphi(X_T)$). Chen, Georgiou & Pavon 2021 §4.6, eqs (4.26)–(4.32), give the same control form for a general prior drift. Item 4 is Girsanov (Särkkä & Solin 2019, Thm 7.4) and the cost decomposition of Hartmann et al. 2017, eq (51). The two sides of (3.3) are the records' "KL to exact drift" and "forward KL" (§2.6).

*Proof.* **Step 1 (disintegration).** Write $F = \int F^y\,\mu_F(\mathrm dy)$ and $P = \int P^y\,p_T(y\mid A)\,\mathrm dy$. The chain rule for relative entropy (Léonard (A.8)) gives

$$ \mathrm{KL}(F\,\|\,P) = \mathrm{KL}(\mu_F\,\|\,p_T(\cdot\mid A)) + \int \mathrm{KL}(F^y\,\|\,P^y)\,\mu_F(\mathrm dy). \tag{3.5}$$

With $\mu_F = \pi$ the first term is $\mathrm{KL}(\pi\,\|\,p_T(\cdot\mid A))$. The second is $\ge 0$, with equality iff $F^y = P^y$ for $\pi$-a.e. $y$. So the unique minimiser is $Q^* = \int P^y\,\pi(\mathrm dy)$. For a bounded path functional $\Psi$, $\mathbb E_P[\Psi\,\varphi(X_T)] = \int \mathbb E_{P^y}[\Psi]\,\varphi(y)\,p_T(y\mid A)\,\mathrm dy = \int\mathbb E_{P^y}[\Psi]\,\pi(y)\,\mathrm dy = \mathbb E_{Q^*}[\Psi]$, so $\mathrm dQ^*/\mathrm dP = \varphi(X_T)$.

**Step 2 (Markov).** By the Markov property of $P$, $\mathbb E_P[\varphi(X_T)\mid X_{[0,t]}] = h(X_t,t)$. This is a positive $P$-martingale with value $h(A,0) = \int p_T\varphi = 1$ at $t=0$ and $\varphi(X_T)$ at $t=T$, so $\mathrm dQ^*_{[0,t]}/\mathrm dP_{[0,t]} = h(X_t,t)$. Given $X_{[0,s]}$, the $Q^*$-law of the future is the $P$-law from $X_s$ reweighted by $\varphi(X_T)/h(X_s,s)$, which depends on $X_s$ only.

**Step 3 (drift).** Since $h(X_t,t)$ is a $P$-martingale and $h\in C^{2,1}$, $\partial_t h + \mathcal L h = 0$. Itô under $P$, with $\operatorname{tr}\nabla^2\log h = \operatorname{tr}\nabla^2 h/h - |\nabla\log h|^2$, gives

$$ \mathrm d\log h(X_t,t) = \left[\frac{\partial_t h + \mathcal Lh}{h} - \frac{\sigma^2}{2}|\nabla\log h|^2\right]\mathrm dt + \sigma\nabla\log h\cdot\mathrm dW_t = -\frac{|u^*|^2}{2\sigma^2}\,\mathrm dt + \frac{1}{\sigma}u^*\cdot\mathrm dW_t .$$

With $\log h(A,0) = 0$, the density process $h(X_t,t)$ is the Girsanov exponential of the drift $u^*$, and Step 2 shows it is a true martingale, so no Novikov condition is needed. By Girsanov's theorem, $W_t - \sigma^{-1}\int_0^t u^*(X_s,s)\,\mathrm ds$ is a $Q^*$-Brownian motion $W^{Q^*}$: under $Q^*$, $\mathrm dX_t = [b+u^*]\,\mathrm dt + \sigma\,\mathrm dW^{Q^*}_t$.

**Step 4 (cost).** Under $F_\theta$, $\mathrm dX = (b+u_\theta)\,\mathrm dt + \sigma\,\mathrm dW^F$ and $\log(\mathrm dF_\theta/\mathrm dP) = -\log w = \sigma^{-1}\int u_\theta\cdot\mathrm dW^F + (2\sigma^2)^{-1}\int|u_\theta|^2\,\mathrm dt$ (§2.4). Itô for $\log h$ under $F_\theta$ adds $u_\theta\cdot\nabla\log h\,\mathrm dt$ to Step 3:

$$ \log\varphi(X_T) = \int_0^T\left[\frac{u_\theta\cdot u^*}{\sigma^2} - \frac{|u^*|^2}{2\sigma^2}\right]\mathrm dt + \frac{1}{\sigma}\int_0^T u^*\cdot\mathrm dW^F_t .$$

Subtracting this from $\log(\mathrm dF_\theta/\mathrm dP)$ and completing the square gives (3.2). The stochastic integral has mean zero under $F_\theta$, which gives the first identity in (3.3). Under $Q^*$, $\mathrm dW^F = \mathrm dW^{Q^*} + \sigma^{-1}(u^*-u_\theta)\,\mathrm dt$. Substituting into (3.2) gives $\log(\mathrm dF_\theta/\mathrm dQ^*) = \sigma^{-1}\int(u_\theta-u^*)\cdot\mathrm dW^{Q^*} - (2\sigma^2)^{-1}\int|u_\theta-u^*|^2\,\mathrm dt$, and taking $-\mathbb E_{Q^*}$ gives the second identity. Finally, take $\mathbb E_F$ of $\log(\mathrm dF_\theta/\mathrm dP) = \log(\mathrm dF_\theta/\mathrm dQ^*) + \log\varphi(X_T)$ to get (3.4). ∎

- (3.4) is the stochastic-control form: $J(u_\theta) := \mathbb E_F\left[\frac{1}{2\sigma^2}\int_0^T|u_\theta|^2\,\mathrm dt + \log p_T(X_T\mid A) - \log\pi(X_T)\right] = \mathrm{KL}(F_\theta\,\|\,Q^*) \ge 0$. The terminal cost $-\log\varphi$ contains $\log p_T(\cdot\mid A)$, which no simulation evaluates (Corollary 3.7). Since $\mathbb E_F\log\varphi(X_T) = \mathrm{KL}(\mu_F\,\|\,p_T(\cdot\mid A)) - \mathrm{KL}(\mu_F\,\|\,\pi)$, a forward with a Boltzmann endpoint pays exactly the exact cost plus $\mathrm{KL}(F_\theta\,\|\,Q^*)$.
- (3.3) identifies $u^*$ only $\mathrm dt\otimes F_\theta$-almost everywhere. Where the forward's paths do not go, the loss says nothing about its drift (coverage, §6).

### 3.3 Corollaries

**Corollary 3.3 (physical bridges; endpoint-only log-weight) [PROVED].** (a) $Q^*(\cdot\mid X_T = y) = P^y$ for $\pi$-a.e. $y$: conditioned on its endpoint, a half-bridge path is a physical path. (b) Under $Q^*$, $\log w = -\log\varphi(X_T) = \log p_T(X_T\mid A) - \log\pi(X_T)$, a function of the endpoint alone. (c) Conversely, if a path law $F$ from $A$ has $\log(\mathrm dP/\mathrm dF) = f(X_T)$ for some function $f$, and $\mu_F = \pi$, then $F = Q^*$.

*Proof.* (a) is Step 1. (b) $\log w = \log(\mathrm dP/\mathrm dQ^*) = -\log\varphi(X_T)$. (c) $\mathrm dF/\mathrm dP = e^{-f(X_T)}$ depends on the endpoint only, so $F^y = P^y$; with $\mu_F = \pi$, (3.5) gives $F = Q^*$. ∎

(a) is the point-start case of Léonard, Rœlly & Zambrini 2014, Thm 2.13 (a law whose density with respect to $P$ is a function of $(X_0,X_T)$ shares $P$'s bridges). (b)–(c) underlie the route penalty (§5): $g_\psi$ regressed on $\log w$ targets $-\log\varphi$. (c) needs both hypotheses: the law $\int P^y\rho_a(\mathrm dy)$ also has an endpoint-only $\log w$.

**Corollary 3.4 (the B-landing sub-ensemble) [PROVED].** Let $\pi(B)>0$ and $Q^*_B := Q^*(\cdot\mid X_T\in B)$.

- (a) $Q^*(X_T\in B) = \pi(B)$, against $p_T(B\mid A)$ under physics.
- (b) $\mathrm dQ^*_B/\mathrm dP = \mathbf 1_B(X_T)\,\varphi(X_T)/\pi(B)$: physical bridges, and endpoint law $\pi$ restricted to $B$ and normalised.
- (c) $Q^*_B$ is the law of $\mathrm dX = [b + u^*_B]\,\mathrm dt + \sigma\,\mathrm dW$ with

$$ u^*_B = \sigma^2\nabla\log h_B = u^* + \sigma^2\nabla\log q^*_B, \qquad h_B(x,t) := \mathbb E_P\left[\mathbf 1_B(X_T)\varphi(X_T)\mid X_t = x\right], \qquad q^*_B(x,t) := Q^*(X_T\in B\mid X_t = x) = \frac{h_B(x,t)}{h(x,t)}. \tag{3.6}$$

- (d) $Q^*_B = P(\cdot\mid X_T\in B)$ iff $\varphi$ is constant $\pi$-a.e. on $B$, i.e. iff $p_T(\cdot\mid A)\propto\pi$ on $B$. Then $u^*_B = \sigma^2\nabla\log q_B$.

*Proof.* (a) $\mu_{Q^*} = \pi$. (b) Bayes' rule applied to Theorem 3.2(1). (c) Steps 2–3 with the terminal weight $\mathbf 1_B\varphi/\pi(B)$, whose $P$-mean is 1 (assuming (S3) for $h_B$ on $[0,T)$); its h-function is $h_B/\pi(B)$, and the constant drops out of $\nabla\log$. By Step 2 the $Q^*$-law of the future after $t$ has density $\varphi(X_T)/h(X_t,t)$ with respect to $P$, so $q^*_B = h_B/h$. (d) Both laws have physical bridges (by (b), and by Step 1 applied to $P$), so they are equal iff their endpoint laws are equal: $\pi\mathbf 1_B/\pi(B) = p_T(\cdot\mid A)\mathbf 1_B/p_T(B\mid A)$, i.e. $\varphi = \pi(B)/p_T(B\mid A)$ on $B$. Then $h_B = \frac{\pi(B)}{p_T(B\mid A)}\,q_B$. ∎

The same algebra with $F_\theta$ as reference and terminal weight $\mathbf 1_B$ shows the following. A trained Markov forward's B-landing paths have drift $b + u_\theta + \sigma^2\nabla\log q^\theta_B$, with $q^\theta_B(x,t) := F_\theta(X_T\in B\mid X_t = x)$, and $F_\theta$'s own bridges. So A→B paths read from a trained forward are physical only to the extent that Corollary 3.3(b) holds on them.

**Proposition 3.5 (soft-committor form of $u^*$) [DERIVED].** Suppose $\mathbb R^d = B\cup B^{\rm c}$ and $\varphi$ takes the constant values $\varphi_B$ on $B$ and $\varphi_{B^{\rm c}}$ on $B^{\rm c}$, with $\varphi_B > \varphi_{B^{\rm c}}$. Then

$$ h(x,t) = \varphi_{B^{\rm c}} + (\varphi_B - \varphi_{B^{\rm c}})\,q_B(x,t), \qquad u^* = \sigma^2\frac{\nabla q_B}{\epsilon + q_B}, \qquad \epsilon := \frac{\varphi_{B^{\rm c}}}{\varphi_B - \varphi_{B^{\rm c}}}, \tag{3.7}$$

so $u^*\approx\sigma^2\nabla\log q_B$ wherever $q_B\gg\epsilon$.

*Argument.* $h = \mathbb E_P[\varphi(X_T)\mid X_t = x] = \varphi_B\,q_B + \varphi_{B^{\rm c}}(1-q_B)$; take $\sigma^2\nabla\log$. *Gap:* $\varphi$ is never exactly piecewise constant. The approximation needs each basin to be locally equilibrated by $T$ (Corollary 3.4(d)); the within-basin term of (3.8) measures the error in cost. On the base 1D toy (§8.3), the basin averages $\varphi_B\approx 0.0852/0.00242 = 35.2$ and $\varphi_{B^{\rm c}}\approx 0.9148/0.99758 = 0.917$ give $\epsilon\approx 0.027$. These are computed here from `docs/results/nsde-half-bridge-toys-2026-12-03.md` line 11.

**Observation 3.6 [MEASURED].** On the B-landing paths of exact-control runs ($u^*$ run through the trainer's EM simulator, §8.1) on the ring R and the three-hole H (§8), in the transition region ($0.1<q_{\rm st}<0.9$, with $q_{\rm st}$ the stationary committor from $\mathcal A$ to $B$), the exact $u^*$ is parallel to $\nabla q_B(\cdot,t)$ (median cosine 0.99996 and 0.99997), and $|u^*|/(\sigma^2|\nabla\log q_B|)$ has median 1.03 and 1.02 (`docs/results/nsde-stage0-exact-2d-2026-12-05.md` Table 3, from `analysis/nsde_toys/stage0.py`; conditions and percentiles in Table 7.2, §7). (3.7) makes this ratio $q_B/(\epsilon+q_B)<1$; the excess above 1 is within-basin variation of $\varphi$, which (3.7) drops. Corollary 3.4(d) fails measurably on H at $T=5$: $Q^*$'s B-landing paths take the upper channel with share 0.2164, physics' with 0.2255 (Stage 0 record, Table 1). None of this has been measured on a trained forward.

**Corollary 3.7 (only $\log p_T$ is intractable) [PROVED].** (a) $\mathrm dQ^*/\mathrm dP = \tilde\pi(X_T)/(Z_U\,p_T(X_T\mid A))$. Physics' path density and $\tilde\pi$ are computable, and $Z_U$ is one constant, removed by batch-centring (§2.4). $\log p_T(X_T\mid A)$ is a function of the endpoint and is not computable. (b) Dropping it, i.e. taking $\mathrm dF/\mathrm dP\propto\tilde\pi(X_T)$, gives the endpoint law $\propto\pi\,p_T(\cdot\mid A)$. Its mass in $B$ is $\pi(B)$ times the $\pi$-mean of $p_T(\cdot\mid A)$ on $B$ divided by its $\pi$-mean overall, so a basin physics seldom reaches stays rare. (c) Detailed balance, $\pi(A)\,p_T(y\mid A) = \pi(y)\,p_T(A\mid y)$, gives $\varphi(y) = \pi(A)/p_T(A\mid y)$: reversing paths moves the unknown to the other end and does not remove it. (d) A free learned function $f(X_T)$ put in place of $\log p_T(X_T\mid A)$ inside a trajectory-balance residual is not identified. For every $f$, the law $\propto\tilde\pi(X_T)e^{-f(X_T)}\cdot P$ has zero residual, with endpoint law $\propto\tilde\pi\,p_T(\cdot\mid A)\,e^{-f}$.

*Proof.* (a) is (2.3). For (b) and (d), integrate the path density over the interior as in Step 1: the endpoint density is $p_T(y\mid A)$ times the terminal factor. (c) is the reversibility of (2.1) with respect to $\pi$. ∎

The project uses two devices that avoid (d). In discrete time the physical bridge's path density is $P(x_{1:N}\mid A)/p^{\rm EM}_N(x_N\mid A)$, so a helper that learns it carries $\log p^{\rm EM}_N$ implicitly (§4, §5). The route penalty's $g_\psi$ is identified because it is regressed on the computable $\log w$ (Corollary 3.3(b)) rather than placed inside the residual.

**Corollary 3.8 (no time-independent optimum) [PROVED].** Assume (S) and $\mathbb E_\pi[\varphi] = \int\pi^2/p_T(\cdot\mid A) < \infty$. If $u^*(x,t)$ does not depend on $t$ on some interval $[t_1,T)$, then $p_T(\cdot\mid A) = \pi$ and $u^*\equiv 0$. Without the integrability hypothesis the statement is false (example below).

*Proof.* Time-independence gives $\log h(x,t) = \log\varphi(x) + \alpha(t)$ with $\alpha(T) = 0$ (continuity of $h$ at $T$, (S3)), and the backward equation gives $\alpha'(t)\varphi + \mathcal L\varphi = 0$. Since $\mathcal L\varphi/\varphi$ depends on $x$ only and $\alpha'$ on $t$ only, $\mathcal L\varphi = -\omega\varphi$ for a constant $\omega$, $\alpha(t) = \omega(t-T)$, and $\mathbb E_x[\varphi(X_\tau)] = h(x,T-\tau) = e^{-\omega\tau}\varphi(x)$ for $\tau\in[0,T-t_1]$.
*$\omega=0$:* integrate over $x\sim\pi$. Physics leaves $\pi$ invariant, so (Tonelli, $\varphi>0$) $\mathbb E_\pi[\varphi] = \int\pi(x)\,\mathbb E_x[\varphi(X_\tau)]\,\mathrm dx = e^{-\omega\tau}\,\mathbb E_\pi[\varphi]$. With $0<\mathbb E_\pi[\varphi]<\infty$ and $\tau>0$, $\omega = 0$.
*Fisher identity:* the chain rule turns $\mathcal L\varphi = -\omega\varphi$ into $\mathcal L(1/\varphi) = \omega/\varphi + \sigma^2|\nabla\varphi|^2/\varphi^3$. Physics is $\pi$-reversible and $\pi/\varphi = p_T(\cdot\mid A)$, so $\pi\,\mathcal L(1/\varphi) = \mathcal L^\dagger p_T(\cdot\mid A) = \partial_T p_T(\cdot\mid A)$, whose integral is $\frac{\mathrm d}{\mathrm dT}\int p_T = 0$ (exchanging $\partial_T$ and the integral, i.e. no probability flux at infinity: standard for confining $U$, but not literally part of (S)). Integrating, $0 = \omega + \sigma^2\,\mathbb E_{p_T(\cdot\mid A)}|\nabla\log\varphi|^2$, so $\omega = -\sigma^2\,\mathbb E_{p_T(\cdot\mid A)}|\nabla\log(p_T(\cdot\mid A)/\pi)|^2$.
With $\omega=0$ this Fisher information vanishes, so $p_T(\cdot\mid A) = \pi$, $\varphi\equiv1$ and $u^*\equiv0$. ∎

*Example (the hypothesis is needed).* OU (Proposition 3.11) with $A = 0$ and $\zeta = 1/2$, i.e. $T = \ln 2/(2\kappa)$: $p_T(\cdot\mid A) = \mathcal N(0, 1/(2\beta\kappa))$, $\varphi\propto e^{\beta\kappa x^2/2}$, $\mathcal L\varphi = \kappa\varphi$ ($\omega=-\kappa$, as the Fisher identity gives). So $h\propto e^{\kappa(T-t)}e^{\beta\kappa x^2/2}$ and $u^* = 2\kappa x$ on all of $[0,T]$, while the exact cost is $(1-\ln 2)/2 = 0.153$ nats; $\mathbb E_\pi[\varphi] = \infty$. For OU, $\mathbb E_\pi[\varphi]<\infty$ iff $\zeta<1/2$. Check: `SCRATCH/nsde_grounding_dec14/checks/object/check_03.py` (local scratch, not in the repository).

The design note's argument (`docs/design/neural_sde_enhanced_sampling.md` §3.2, lines 336–357) assumes a bounded terminal weight, but $\varphi$ is unbounded already for OU ($\log\varphi\approx\frac{\beta\kappa\zeta}{2(1-\zeta)}x^2$). The proof above needs only $\mathbb E_\pi[\varphi]<\infty$, i.e. a finite chi-squared divergence of $\pi$ from $p_T(\cdot\mid A)$; this is unchecked on the quartic toys of §8.

*Size of the time dependence [MEASURED].* On the 1D barrier ladder (§8.4; $T=2$, $\Delta t = 2\times10^{-3}$, start at the deep minimum), the best time-free drift loses 0.020, 0.046, 0.065 and 0.078 nats of KL at 6.3, 10, 15 and 20 kT. That is 6–8% of the exact cost. Sources: segment memo `docs/design/nsde_segment_losses.md` Table 3 (lines 151–158), from `SCRATCH/nsde_design_dec04/partition/g_anatomy.py` (local scratch, not in the repository). Against the KL pass marks of §7, the loss exceeds a 0.01-nat mark on every rung, and a 0.05-nat mark at 15 and 20 kT.

**Corollary 3.9 (the factor-of-two trap) [PROVED].** (a) $u^* = -\nabla V$ with $V(x,t) := -\sigma^2\log h = -\frac{2}{\beta}G$, a time-dependent bias potential; in kT, $\beta V = -2G$. (b) A time-independent bias $-\nabla V_{\rm s}$ added to $b$ leaves $\pi_1\propto\pi\,e^{-\beta V_{\rm s}}$ invariant. So the stationary bias that makes a density $\pi_1$ invariant is $\frac{\sigma^2}{2}\nabla\log(\pi_1/\pi)$. (c) Hence a drift of h-transform form $\sigma^2\nabla\log f$, applied as a stationary bias, leaves $\pi f^2$ invariant, not $\pi f$: reading $V$ as an umbrella potential doubles the intended tilt. For the committor $q_B$, the Doob drift $\sigma^2\nabla\log q_B$ is the bias potential $-\frac2\beta\log q_B$.

*Proof.* (b) $b - \nabla V_{\rm s} = -\nabla(U + V_{\rm s})$ is the Langevin drift of the potential $U+V_{\rm s}$ at the same $\sigma$, whose invariant density is $\propto e^{-\beta(U+V_{\rm s})}$. Writing $\pi_1 = \pi e^{-\beta V_{\rm s}}$ gives $-\nabla V_{\rm s} = \frac1\beta\nabla\log(\pi_1/\pi) = \frac{\sigma^2}{2}\nabla\log(\pi_1/\pi)$. (c) $\sigma^2\nabla\log f = \frac{\sigma^2}{2}\nabla\log f^2$; apply (b) with $\pi_1 = \pi f^2$, assumed normalisable. ∎

Example: on the base 1D toy, $G$ at $t = T/2$ is 3.96 nats higher at B's minimum than at A's (segment memo Table 3). So $V$ there is 7.92 kT lower at B's minimum, more than the 6.31 kT barrier.

### 3.4 What the exact cost means, and how big it is

**Proposition 3.10 (readings of the exact cost) [PROVED].**

- (a) $\mathrm{KL}(\pi\,\|\,p_T(\cdot\mid A)) = \frac{1}{2\sigma^2}\mathbb E_{Q^*}\int_0^T|u^*|^2\,\mathrm dt = -\mathbb E_{Q^*}[\log w] = \mathbb E_\pi[\log\varphi]$: the least mean-square bias, in nats, that makes physics from $A$ end Boltzmann at $T$.
- (b) **Accrual.** $\mathrm{KL}(Q^*_{[0,t]}\,\|\,P_{[0,t]}) = \mathbb E_{Q^*}[G(X_t,t)] = \frac{1}{2\sigma^2}\mathbb E_{Q^*}\int_0^t|u^*|^2\,\mathrm ds$. This is nondecreasing in $t$, from 0 at $t=0$ to the exact cost at $T$.
- (c) **Reverse direction.** $\mathrm{KL}(P\,\|\,Q^*) = \mathrm{KL}(p_T(\cdot\mid A)\,\|\,\pi)$. This is the reverse KL to the exact drift of untrained physics, (3.3) with $u_\theta = 0$.
- (d) **Basin decomposition.** For any partition $\{B_j\}$ of $\mathbb R^d$,

$$ \mathrm{KL}(\pi\,\|\,p_T(\cdot\mid A)) = \sum_j \pi(B_j)\log\frac{\pi(B_j)}{p_T(B_j\mid A)} + \sum_j\pi(B_j)\,\mathrm{KL}\left(\pi(\cdot\mid B_j)\,\|\,p_T(\cdot\mid A, B_j)\right), \tag{3.8}$$

  where $\pi(\cdot\mid B_j)$ and $p_T(\cdot\mid A,B_j)$ are the two laws conditioned on $B_j$. The first sum is the cost of the law $\sum_j\mathbf 1_{B_j}(X_T)\frac{\pi(B_j)}{p_T(B_j\mid A)}\cdot P$: physical bridges, exact basin masses, and within-basin endpoints left to physics. The second sum vanishes iff $\varphi$ is constant on every $B_j$.

*Proof.* (a) Theorem 3.2(1) with $\mathbb E_{Q^*}\log\varphi(X_T) = \mathbb E_\pi\log\varphi$, Girsanov for $F = Q^*$ (§2.4), and (2.6). (b) $\mathbb E_{Q^*}$ of the log-density $G(X_t,t)$ of Step 2; Step 3 on $[0,t]$ for the integral; and KL of restrictions to growing windows is nondecreasing. (c) $\mathrm dP/\mathrm dQ^* = 1/\varphi(X_T)$. (d) The chain rule for KL over the map $y\mapsto j$ with $y\in B_j$; the law named has endpoint-only density, so its cost is its endpoint KL by (3.5). ∎

**Remark [CITED: Chatterjee & Diaconis 2018, Ann. Appl. Probab. 28(2):1099–1135, arXiv:1511.01437, main theorem, abstract-level check].** When the log density ratio concentrates, importance sampling needs, and suffices with, about $\exp(\mathrm{KL}(\text{target}\,\|\,\text{proposal}))$ samples. So, when $\log\varphi$ concentrates under $\pi$, about $\exp$ of the exact cost plain physics runs from $A$ are needed to reweight to $\pi$ at $T$. A rarely reached basin with $\pi$-mass breaks the concentration, so on the toys this is only a scale.

**Proposition 3.11 (OU closed form) [PROVED].** For $d=1$ and $U = \kappa x^2/2$, put $\zeta := e^{-2\kappa T}$. Then $\pi = \mathcal N(0, 1/(\beta\kappa))$, $p_T(\cdot\mid A) = \mathcal N(Ae^{-\kappa T}, (1-\zeta)/(\beta\kappa))$, and

$$ \mathrm{KL}(\pi\,\|\,p_T(\cdot\mid A)) = \frac12\left[\frac{\zeta\,(1+\beta\kappa A^2)}{1-\zeta} + \log(1-\zeta)\right] \sim \begin{cases} \frac{\beta\kappa A^2}{2}\,e^{-2\kappa T}, & T\to\infty,\ A\neq0,\\ \frac{\beta}{4T}\left(A^2 + \frac{1}{\beta\kappa}\right) = \frac{\beta}{4T}\,\mathbb E_\pi|X-A|^2, & T\to0. \end{cases} \tag{3.9}$$

For $U = \frac12 x^{\top}Kx$, the cost is the sum of (3.9) over the eigendirections of $K$, with curvatures $\kappa_i$ and the components of $A$.

*Proof.* Use the Gaussian formula $\mathrm{KL}(\mathcal N(m_1,v_1)\,\|\,\mathcal N(m_2,v_2)) = \frac12[v_1/v_2 - 1 - \log(v_1/v_2) + (m_1-m_2)^2/v_2]$ with $v_1/v_2 = 1/(1-\zeta)$. The limits follow by expanding in $\zeta$ and in $1-\zeta\approx2\kappa T$. $\pi$ and $p_T$ factorise in $K$'s eigenbasis. ∎

Values of (3.9) at $\kappa=1$, $\beta=5$, $A=2$, and of its EM-chain counterpart (design note §3.19 Table 5a), are tabulated in §8.2 (Proposition 8.4). At $T=10$ the chain's value is its stationary-variance mismatch, not $p_T$.

**Proposition 3.12 (long-horizon rate) [DERIVED].** If $-\mathcal L\chi_k = \nu_k\chi_k$ with eigenfunctions $\chi_k$ orthonormal in $L^2(\pi)$, $\chi_0 = 1$, then $p_T(y\mid A)/\pi(y) = 1 + \sum_{k\ge1}e^{-\nu_kT}\chi_k(A)\chi_k(y)$ and $\mathrm{KL}(\pi\,\|\,p_T(\cdot\mid A)) = \frac12\sum_{k\ge1}e^{-2\nu_kT}\chi_k(A)^2\,(1+o(1))$ as $T\to\infty$. *Argument:* expand $\mathrm{KL}(\pi\,\|\,p_T(\cdot\mid A)) = -\mathbb E_\pi\log(1/\varphi)$ to second order in $1/\varphi-1 = p_T(\cdot\mid A)/\pi-1$, using $\mathbb E_\pi(1/\varphi-1) = 0$. *Gap:* a discrete spectrum and dominated convergence for the expansion; not checked. OU ($\nu_1 = \kappa$, $\chi_1 = \sqrt{\beta\kappa}\,x$) recovers the $T\to\infty$ limit of (3.9). On the base 1D toy $\nu_1 = 0.0186$ (`SCRATCH/nsde_toys/out/ladder/gt_base.json`, local scratch), so $T = 2\ll 1/\nu_1\approx 54$: far from this asymptote, where (3.8) is the useful reading.

**Table 3.1.** Exact cost and its basin-level part, the first sum of (3.8) for the partition $\{B, B^{\rm c}\}$, on the toys of §8. Exact costs and masses are grid values from the named sources; the basin-level part is computed here from the listed $\pi(B)$ and $p_T(B\mid A)$; the ladder rows use the unrounded masses in `SCRATCH/nsde_toys/out/ladder/gt_*.json` (local scratch). Compare the last two numeric columns. The basin-level part is 79–99% of the exact cost. Down the ladder both grow about linearly in $\log(1/p_T(B\mid A))$ at slope about $\pi(B)$; that log tracks the barrier (6.02, 9.77, 14.82, 19.87 nats at 6.31, 10, 15, 20 kT; computed here from the ladder grids).

| system, start, horizon | $\pi(B)$ | $p_T(B\mid A)$ | exact cost (nats) | basin-level part (nats) | source |
|---|---|---|---|---|---|
| 1D well, 6.31 kT, deep min., $T=1$ | 0.0852 | 0.00087 | 0.394 | 0.310 | battery record line 11 |
| same, $T=2$ | 0.0852 | 0.00242 | 0.2455 | 0.224 | battery record line 11 |
| same, $T=5$ | 0.0852 | 0.00691 | 0.143 | 0.139 | battery record line 11 |
| same, shallow-min. start, $T=2$ | 0.0852 | 0.973 | 3.332 | 3.015 | battery record line 377 |
| ladder 10 kT, deep min., $T=2$ | 0.0804 | $5.73\times10^{-5}$ | 0.547 | 0.505 | battery record, wave 14 (§9.1); grids |
| ladder 15 kT | 0.0785 | $3.65\times10^{-7}$ | 0.948 | 0.889 | same |
| ladder 20 kT | 0.0777 | $2.36\times10^{-9}$ | 1.344 | 1.271 | same |
| ring R, $\beta=3$, $T=2$ | 0.0578 | $1.93\times10^{-3}$ | 0.1567 | 0.142 | Stage 0 Table 1; `tests.md` Table 1 |
| three-hole H, $\beta=3$, $T=5$ | 0.4979 | $5.69\times10^{-3}$ † | 1.9077 | 1.883 | Stage 0 Tables 1–2; `tests.md` Table 1 |

"Battery record" is `docs/results/nsde-half-bridge-toys-2026-12-03.md`; "Stage 0" is `docs/results/nsde-stage0-exact-2d-2026-12-05.md`; `tests.md` is `SCRATCH/nsde_design_dec04/tests.md` (local scratch). The shallow-start row has B as the start's own basin; its cost is dominated by the under-filled complement. † H's $p_T(B\mid A)$ comes from `tests.md`'s smaller box $[-2,2]\times[-1.5,2.5]$ (there $\pi(B)=0.498$); its other cells from the Stage 0 box. The basin-level part is unaffected at the precision shown. The untrained forward's reverse KL, Proposition 3.10(c), is in Table 7.3 (§7).

### 3.5 Neighbouring objects

**Full Schrödinger bridge [CITED: Léonard 2014, §2 Prop 2.3 and Thm 2.12; Chen, Georgiou & Pavon 2021, §4.4–4.6 and §9.1 Thm 9.3; De Bortoli et al. 2021, eq (11) and Prop 2; Bernton et al. 2019, §2.2 eqs (26)–(31) and §2.4.2 eqs (46)–(49)].**

- **The problem.** Minimise $\mathrm{KL}(F\,\|\,R)$ over path laws with both marginals prescribed, for a reference law $R$. The solution is $f_0(X_0)\,f_T(X_T)\cdot R$ (Léonard Thm 2.12, which needs the initial law to have finite relative entropy). $f_0$ and $f_T$ are coupled by the Schrödinger system and are found by iterative proportional fitting, which alternates half-bridges (De Bortoli et al. eq (11)).
- **What differs here.** The initial law is $\delta_A$, so $f_0$ is constant, the system collapses to $f_T = \varphi$, and one half-step (De Bortoli et al. Prop 2 with data law $\delta_A$) is the whole solution. The price is needing $p_T(\cdot\mid A)$.
- **Discrete time.** Chen–Georgiou–Pavon's twisted kernel on a graph (Thm 9.3, eq (9.7)) and Bernton et al.'s Euler–Maruyama Langevin bridges, with initial law $\delta_A$ and target $\pi$, are the discrete-time object (§4).
- **Nearest published problem statement.** Chen, Georgiou & Pavon, "Fast cooling", J. Math. Phys. 56:113302 (2015), abstract-level check: a Langevin reference driven to a colder Boltzmann law in finite time. It differs in being underdamped, in starting from a law, and in being explicit only for quadratic potentials.

**Transition path sampling and B-targeted path samplers [CITED: Dellago et al. 1998, fixed-length path ensemble (section not checked); Du et al. 2024, §2.2 Prop 1 eqs (6)–(7) and §3.1 Thm 1 eq (9); Seong et al. 2025 and Holdijk et al. 2023 (search-level check); Lu & Nolen 2015, eqs (1.4)–(1.10)].**

- **Their target.** Fixed-length TPS samples physics from $\mathcal A$ (or from $A$) conditioned on $X_T\in B$. From $A$ this is the law $P(\cdot\mid X_T\in B)$, whose drift is $b + \sigma^2\nabla\log q_B$ (Doob's Lagrangian, Prop 1). TPS-DPS (Seong et al., ICLR 2025, arXiv:2405.19961), PIPS (Holdijk et al., NeurIPS 2023, arXiv:2207.02149) and Doob's Lagrangian train a bias on physical Langevin from $A$ at fixed $T$.
- **Shared with ours.** The reference, the point start and the fixed horizon.
- **What differs.** They target one set $B$, with endpoint law $p_T(\cdot\mid A)$ restricted to $B$; we target $\pi$ over all basins. By Corollary 3.4(d), their ensemble is our B-landing sub-ensemble only when $\varphi$ is constant on $B$; on H the two differ in channel share (Observation 3.6).
- **Stationary reactive trajectories.** Lu & Nolen's drift is $b + \sigma^2\nabla\log q_{\rm st}$, with $q_{\rm st}$ the stationary committor from $\mathcal A$ to $B$. It conditions on first hitting in the stationary ensemble, not on the position at $T$ (§7).

**ASBS and Adjoint Sampling [CITED: Liu et al. 2025, §2 eqs (4)–(7), §3.1 Thm 3.1 eq (8), §3.2 eq (13), §4 Thms 4.1–4.2; Havens et al. 2025, §2.1 eqs (3)–(4) and App. B.1].**

- **ASBS.** It writes the Schrödinger bridge to $\pi$ as stochastic control whose terminal cost contains the backward Schrödinger potential at time 1 (Thm 3.1, eq (8)). It learns the gradient of that potential, the corrector, by corrector matching (eq 13), alternating with adjoint matching. Its §4 covers a general base drift: adjoint matching solves a forward half-bridge (Thm 4.1), corrector matching a backward one with time-1 marginal $\pi$ (Thm 4.2).
- **The Dirac-source case is ours.** With a Dirac source, the initial-value-function tilt of their §2 (eqs (4)–(7)) vanishes, so the memoryless condition (eq 6) holds trivially. The corrector is then $\nabla\log p^{\rm base}_1$, here $\nabla\log p_T(\cdot\mid A)$. With base drift $b$, this is exactly (3.1).
- **What differs.** ASBS's experiments use a driftless base ($f_t = 0$) with Gaussian or harmonic sources. Adjoint Sampling is the Dirac-start, driftless case (target $p^{\rm base}(X\mid X_1)\,\mu(X_1)$, closed-form Brownian bridges). With physics as base, neither $p_T(\cdot\mid A)$, its score, nor the physical bridges has a closed form, so the corrector-matching regression target cannot be formed. The project instead refits a helper by maximum likelihood on forward paths, which plays the role of Thm 4.2's backward half-bridge; Proposition 5.6 states what that refit converges to.

**Heng et al. 2025 [CITED: Heng, De Bortoli, Doucet & Thornton 2025, eq (1), §2.1 eq (4), §2.2 Prop 2 eq (8), §2.3 eqs (9)–(10)].**

- **The method.** Bridges of a general-drift diffusion between two points. It learns the score $\nabla\log p_t(\cdot\mid x_0)$ from forward paths by local Euler–Maruyama score matching (eq 8), amortised over the start $x_0$ as a network input. It then simulates the backward bridge (eq 4) or the forward h-transform (eqs 9–10).
- **Shared with ours.** A drift reference, start amortisation, and the physical bridge as the learned object. Its amortised score is parametrised as the Gaussian score of the transition from $x_0$ over time $t$ plus a learned residual $v(t,x_t,x_0)$ (end of their §2.2): a pin plus a learned residual, the form of the helper (2.5).
- **What differs.** The endpoint is a point, not $\pi$. It does not solve (3.1), but its time-reversal step learns the physical-bridge helper.

**PIS, the Föllmer drift and DDS [CITED: Zhang & Chen 2022, §3.2 Thm 1 eq (9); Tzen & Raginsky 2019, §2.2; Lehec 2013, Thm 2; Vargas, Grathwohl & Doucet 2023, arXiv:2302.13834 (abstract-level check)].**

- **PIS.** It takes a point start and a Brownian reference ($b = 0$). Its terminal cost, the log ratio of the reference's time-$T$ law $\mathcal N(A,\sigma^2T\,I)$ to $\pi$, gives the target $\int(\text{Brownian bridge to } y)\,\pi(\mathrm dy)$ (Thm 1). This is the Föllmer drift, whose least energy is $\mathrm{KL}(\pi\,\|\,\mathcal N(A,\sigma^2T\,I))$ (Tzen & Raginsky §2.2; Lehec Thm 2).
- **What differs.** PIS is (3.1) with $b = 0$: the terminal cost is tractable, but the bias must also cancel the physical force, and B-landing paths are Brownian bridges. On OU ($\kappa=1$, $\beta=5$, $A=2$, EM $\Delta t = 0.02$; design note §3.19 Table 5a), $\pi$ with Brownian bridges costs 0.907 nats against physics at $T=2$ (minimum 0.1773) and 17.65 nats at $T=10$ (minimum $2.52\times10^{-5}$). The repository's crystal GFlowNet sampler uses a backward of this type, a Brownian bridge pinned at its start with a learned bounded correction (design note §3.19 item 7).
- **DDS.** It learns the reversal of a noising of $\pi$ towards a Gaussian; its reference is not the physics of $U$ and its start is a law, not a point.
