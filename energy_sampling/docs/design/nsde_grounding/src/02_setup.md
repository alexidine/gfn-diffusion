## 2. Setup and notation

This section fixes one notation for the whole note. Every later section uses it without change. Older documents and the code use several clashing conventions; §2.6 translates them.

### 2.1 The physical system

- State $x \in \mathbb{R}^d$. Potential energy $U(x)$. Inverse temperature $\beta$. Noise scale $\sigma$ with $\sigma^2 = 2/\beta$.
- Boltzmann density $\pi(x) = \tilde\pi(x)/Z_U$, with unnormalised density $\tilde\pi(x) = e^{-\beta U(x)}$ and partition function $Z_U = \int \tilde\pi(x)\,\mathrm dx$.
- Physical drift $b(x) := -\nabla U(x)$.
- Physics (the reference process): overdamped Langevin dynamics started at a fixed point $A$,

$$ \mathrm dX_t = b(X_t)\,\mathrm dt + \sigma\,\mathrm dW_t, \qquad X_0 = A, \qquad t\in[0,T]. \tag{2.1}$$

  Its path law is $P$; its transition density is $p_t(x\mid A)$. Physics leaves $\pi$ invariant, but at a finite horizon $T$ the endpoint law $p_T(\cdot\mid A)$ is not $\pi$.

- $A$ is always a single start **point**. $B$ is a **set**, usually the basin of the product state, so $p_T(B\mid A) = \int_B p_T(x\mid A)\,\mathrm dx$ and $\pi(B) = \int_B \pi$. Where a set around the start is needed (committors, transition path theory), it is written $\mathcal{A}\ni A$.
- $T$ is always the horizon, never a temperature. Temperatures are written through $\beta$; a hotter reference has $\beta_{\rm hot} < \beta$ and $\sigma_{\rm hot}^2 = 2/\beta_{\rm hot}$.

### 2.2 The controlled process and the target

- The forward (learned) process adds a bias $u_\theta(x,t)$, also called the control, to the physical drift:

$$ \mathrm dX_t = \left[b(X_t) + u_\theta(X_t,t)\right]\mathrm dt + \sigma\,\mathrm dW_t, \qquad X_0 = A. \tag{2.2}$$

  Its path law is $F_\theta$. The noise $\sigma$ is the same as the physics'. In the start-amortised version the bias also takes the start as input, $u_\theta(x,t;A)$.

- Goal: $X_T \sim \pi$, with the forward path law as close to physics as possible.
- Terminal weight (a ratio) and Doob function:

$$ \varphi(x) := \frac{\pi(x)}{p_T(x\mid A)}, \qquad h(x,t) := \mathbb{E}_P\left[\varphi(X_T)\mid X_t = x\right], \qquad G(x,t) := \log h(x,t). \tag{2.3}$$

  So $h(\cdot,T) = \varphi$ and $h(A,0) = 1$, hence $G(A,0) = 0$ and $G(\cdot,T) = \log\varphi$.

- The **half-bridge** $Q^*$ is the path law with $\mathrm dQ^*/\mathrm dP = \varphi(X_T)$. Its drift is $b + u^*$ with $u^* = \sigma^2\nabla\log h$ (§3).
- The minimum bias cost is $\mathrm{KL}(Q^*\,\|\,P) = \mathrm{KL}(\pi\,\|\,p_T(\cdot\mid A))$, called the **exact cost** (§3).
- $\Lambda(x,t) := -\nabla^2 \log h(x,t)$, the curvature matrix of $-G$.
- Finite-horizon committor: $q_B(x,t) := P(X_T\in B\mid X_t = x)$ under physics.

### 2.3 Discrete time

- Time grid $t_k = k\,\Delta t$, $k = 0,\dots,N$, $T = N\Delta t$. A path is $x_{0:N}$ with $x_0 = A$. Continuous-time formulas write $\mathrm dt$; discrete ones write $\Delta t$.
- Euler–Maruyama (EM) kernels, with $\mathcal{N}(y;m,S)$ the Gaussian density:

$$ P(x_{k+1}\mid x_k) = \mathcal{N}\left(x_{k+1};\,x_k + b(x_k)\Delta t,\,\sigma^2\Delta t\,I\right), \qquad F_\theta(x_{k+1}\mid x_k) = \mathcal{N}\left(x_{k+1};\,x_k + [b(x_k)+u_\theta(x_k,t_k)]\Delta t,\,\sigma^2\Delta t\,I\right). \tag{2.4}$$

  Path densities are products: $P(x_{1:N}\mid A) = \prod_{k=0}^{N-1} P(x_{k+1}\mid x_k)$, and likewise $F_\theta(x_{1:N}\mid A)$.

- The EM chain's own $N$-step transition density is $p^{\rm EM}_N(x\mid A)$. It differs from $p_T(x\mid A)$ at order $\Delta t$. Grid tables (§8) approximate $p_T$.
- §2.2 and §2.4 state the exact objects ($\varphi$, $h$, $Q^*$, the exact cost, $\rho_a$, $\log w$ at the half-bridge) in continuous time. On the chain the same statements hold with $p^{\rm EM}_N$ in place of $p_T$ (§4, §5).
- **Helper** (the learned backward kernel) $\overleftarrow{P}_\eta$, run from an endpoint back to $A$:

$$ \overleftarrow{P}_\eta(x_k\mid x_{k+1}) = \mathcal{N}\left(x_k;\,x_{k+1} + \left[b^{\rm pin}(x_{k+1},t_{k+1}) + b^{\rm res}_\eta(x_{k+1},t_{k+1})\right]\Delta t,\; s_k^2\, I\right), \qquad k = N-1,\dots,1, \tag{2.5}$$

  with $x_0 = A$ fixed. The path density is $\overleftarrow{P}_\eta(x_{1:N-1}\mid x_N) = \prod_{k=1}^{N-1}\overleftarrow{P}_\eta(x_k\mid x_{k+1})$.

  - The **pin** $b^{\rm pin}$ is the helper's default drift. The Brownian-bridge pin is $b^{\rm pin}(x,t) = -(x-A)/t$. The step variance $s_k^2 = \tfrac{k}{k+1}\sigma^2\Delta t$ is the Brownian bridge's and is used with every pin unless stated (§4).
  - The OU pin is the exact time reversal of the harmonic well at $A$, built from the Hessian $H_A := \nabla^2 U(A)$, with the true force $b$ put back in place of the harmonic one (§4).
  - $b^{\rm res}_\eta$ is a learned residual. Its parameters $\eta$ are refit by maximum likelihood on forward paths, never by the training residual (§5).
- **Data paths**: endpoints $x_N\sim\pi$ carried back to $A$ by the helper. They are off-policy samples used in the loss.

### 2.4 Weights and residuals

- **Log-weight** of a path, physics against forward, with no reward and no helper:

$$ \log w(x_{0:N}) := \log P(x_{1:N}\mid A) - \log F_\theta(x_{1:N}\mid A) \quad\left(= \log\frac{\mathrm dP}{\mathrm dF_\theta}\right). \tag{2.6}$$

  In continuous time, by Girsanov, $\log w = -\frac{1}{\sigma}\int_0^T u_\theta\cdot\mathrm dW^F_t - \frac{1}{2\sigma^2}\int_0^T |u_\theta|^2\,\mathrm dt$, with $W^F$ the forward's own Brownian motion.

- **Bias cost**: $\mathrm{KL}(F_\theta\,\|\,P) = -\mathbb{E}_{F}[\log w] = \frac{1}{2\sigma^2}\mathbb{E}_F\int_0^T|u_\theta|^2\,\mathrm dt$.
- **Combined residual** with weight $a\in[0,1]$, where $a = c/(1+c)$, the code's $c\in[0,\infty]$, and $a=1$ is $c=\infty$:

$$ \delta_a(x_{0:N}) := \log F_\theta(x_{1:N}\mid A) - a\left[\log\tilde\pi(x_N) + \log\overleftarrow{P}_\eta(x_{1:N-1}\mid x_N)\right] - (1-a)\log P(x_{1:N}\mid A). \tag{2.7}$$

  - $\delta := \delta_1$ is the trajectory-balance (TB) residual.
  - The training loss is the batch variance $\operatorname{Var}[\delta_a]$, the log-variance loss. Batch-centring removes the constant, so no learned $\log Z$ is needed.
  - With a physical helper, $\delta_a$ targets the endpoint law $\rho_a \propto \pi^{a}\,p_T(\cdot\mid A)^{1-a}$. With any other frozen helper only $a=1$ keeps the endpoint at $\pi = \rho_1$ (§5).
- **Route penalty**: $\lambda\,\mathbb{E}\left[(\log w - g_\psi(x_N))^2\right]$, with $g_\psi$ a small learned function of the endpoint and $\lambda\ge 0$ its weight.
    - At the half-bridge, $\log w = \log p_T(x_N\mid A) - \log\pi(x_N) = -\log\varphi(x_N)$, a function of the endpoint alone.
    - So $g_\psi$ is a **log**, and its target is $-\log\varphi$ itself: the penalty is not centred, so there is no free constant. Throughout, $\varphi$ denotes the ratio and $g_\psi$ a log.
- **Segment residual** over steps $j<k$, given a learned estimate $G_\vartheta$ of $G$:

$$ r_{j:k} := \log w_{j:k} + G_\vartheta(x_k,t_k) - G_\vartheta(x_j,t_j), \qquad \log w_{j:k} := \sum_{i=j}^{k-1}\left[\log P(x_{i+1}\mid x_i) - \log F_\theta(x_{i+1}\mid x_i)\right]. \tag{2.8}$$

  In continuous time $r_{j:k}\equiv 0$ on every segment at $F_\theta = Q^*$, $G_\vartheta = G$ (§6).

- **Behaviour process**: any process used only to generate training paths (data paths, hotter paths, pushed paths). Its drift is $b + u_{\rm beh}$ and its noise is $\sigma_{\rm beh}$. The **same-noise rule** (§5) concerns $\sigma_{\rm beh}$ versus $\sigma$.

### 2.5 Reserved symbols

Each symbol below has one meaning in this note. Any other symbol is defined where it is used and must not reuse one of these.

| symbol | meaning |
|---|---|
| $A$; $B$; $\mathcal{A}$ | start point; target set (basin); a set around $A$ |
| $U, b, \beta, \sigma$ | potential; $b=-\nabla U$; inverse temperature; $\sigma^2 = 2/\beta$ |
| $\pi, \tilde\pi, Z_U$ | Boltzmann density, its unnormalised form $e^{-\beta U}$, normaliser |
| $T, N, \Delta t, t_k$ | horizon, number of steps, step, grid times |
| $P, F_\theta, \overleftarrow{P}_\eta, Q^*$ | physics, forward, helper (backward), half-bridge path laws or densities |
| $p_t(\cdot\mid A)$; $p^{\rm EM}_N$ | physics transition density; the EM chain's $N$-step density |
| $u_\theta, u^*$; $\theta,\eta,\psi,\vartheta$ | learned bias, optimal bias; parameters of forward, helper, endpoint head, segment potential |
| $\varphi, h, G, \Lambda$ | terminal ratio $\pi/p_T$; Doob function; $\log h$; $-\nabla^2\log h$ |
| $q_B$ | finite-horizon committor to $B$ |
| $\log w$; $\delta_a$, $\delta$; $r_{j:k}$ | physics/forward log-weight; combined and TB residual; segment residual |
| $a, c$ | combined-loss weight, $a = c/(1+c)$ |
| $\rho_a$ | endpoint law targeted by $\delta_a$ |
| $g_\psi$; $\lambda$ | endpoint head of the route penalty (a log); its weight |
| $b^{\rm pin}, b^{\rm res}_\eta, s_k^2$ | helper default drift, learned residual drift, helper step variance |
| $H_A$; $\kappa$ | Hessian $\nabla^2U(A)$; curvature of a harmonic (OU) direction |
| $\nu_k$ | relaxation rates of physics, $0=\nu_0<\nu_1\le\nu_2\le\dots$ ($\nu_1$ the slowest) |
| $s(x)$ | a collective variable (CV) |
| $\Delta x$ | grid spacing of a reference table |
| $\gamma$; $\gamma_E$ | rate of an exponential random horizon; Euler's constant |

KL divergences are always written with both arguments, $\mathrm{KL}(\mu\,\|\,\nu) = \mathbb{E}_\mu\log(\mathrm d\mu/\mathrm d\nu)$. All logs are natural, so weights and costs are in nats.

### 2.6 Translation to the code and older documents

The code is `analysis/nsde_toys/` (trainer `half_bridge_1d.py`; its docstring, lines 1–68, defines every process and loss). The older documents are the design note `docs/design/neural_sde_enhanced_sampling.md`, the segment memo `docs/design/nsde_segment_losses.md`, the battery record `docs/results/nsde-half-bridge-toys-2026-12-03.md` and the Stage 0 record `docs/results/nsde-stage0-exact-2d-2026-12-05.md` (Stage 0: measurements of exact references and the exact control with no training, mainly on the 2D toys of §8, in parts 0a–0d; `stage0.py 0b` and `stage0.py 0c` run two of them). Training runs were launched in numbered batches called waves (§9.1). "Report" is the technical report of waves 1–9, `SCRATCH/nsde_toys/doc/half_bridge_report.html`; "theory notes" are `SCRATCH/nsde_design_dec04/theory.md` and its companions.

| where | their symbol | this note |
|---|---|---|
| code, segment memo, records | `log w` (Girsanov physics vs forward) | $\log w$ (same) |
| design note §2, Lemma E | $w = \log R + \log P_B - \log\mu_0 - \log P_F$ (a log, includes reward and backward; $\mu_0$ the point start) | $-\delta$ (at $R=\tilde\pi$, up to the point-start constant) |
| technical report §2.4 | reweighting $w\propto e^{-\delta}$ | the self-normalised weight $e^{-\delta}$ (§7) |
| code | `D_theta` $= \log P_F - \log P_{\rm phys}$; Stage 0 `D_d` | $-\log w$ |
| code, report, records | `delta` $= D_\theta + aK$ (uncentred; the loss centres it); Stage 0 `delta_d` ($a=1$) | $\delta_a$ |
| design note §2 | $\delta = \log Z - w$ ($\log Z$ learned) | $\delta + \log Z$ ($a=1$); its optimum is $\log Z = \log Z_U$ |
| design note §3.19 item 9 | $\delta$ with $-\log Z$, scaled by $1+c$ | $(1+c)\,\delta_a$ up to a constant |
| code | `K` $= \log P_{\rm phys} - \log\tilde\pi - \log P_B$ (no gradient) | written out in full |
| code | `P_B`, helper, `r_phi` | $\overleftarrow{P}_\eta$; $b^{\rm res}_\eta$ |
| design note §2, Lemma C | $g = R/\tilde\pi$ (a general terminal weight) | not $\varphi$: Lemma C with $R=\tilde\pi$ gives $g=1$ (§3.19 item 1) |
| design note §3.19 item 3; `ground_truth.py` `g`, `g_a` | $g = \pi/p_T$, $g_a = (\pi/p_T)^a$ (ratios) | $\varphi$, $\varphi^a$ |
| code, report, memo | $g_\psi \approx \log(p_T/\pi)$ (a log) | $g_\psi$ (same) |
| segment memo | $G\approx\log h$, $G(\cdot,T) = -g_\psi$ | $G$, $G_\vartheta$ (same) |
| design note §3.6 | $G(s)$, $g(s)$ (CV profiles) | not used; defined locally if needed |
| segment memo | $r = \log w_{\rm seg} + G(\text{end}) - G(\text{start})$ | $r_{j:k}$ (same) |
| `stage0.py` | `r_d` $= -(\log w + \Delta\log h)$ | $-r_{j:k}$ |
| design note, code | $\rho_c$ ($\pi^{c/(1+c)}p_T^{1/(1+c)}$); `rho_a` | $\rho_a$ |
| design note Lemma D, theory notes | $H = -\nabla^2\log h$; memo $\Lambda_k$ | $\Lambda$ |
| code, report | $H = U''(A)$ (OU pin curvature; the 1D code uses $\lvert U''(A)\rvert$ floored at $10^{-9}$, the 2D and $d$-dim codes $U_1''(s_A)$ along $e$ and $\kappa$ across) | $H_A$ (equal at a minimum) |
| code | `--cert` $\lambda$, "certificate" | route-penalty weight $\lambda$ |
| code | `--pin bb|ou|oulin` | $b^{\rm pin}$ variants (§4) |
| code | `--helper_var bb|ou` (`half_bridge_nd.py`) | $s_k^2$: Brownian-bridge (default) or the harmonic EM chain's exact step variance |
| code | "noising", `--noise helper` (`--noise bb`, the 1D default, uses the bare Brownian bridge) | data paths |
| report, `ground_truth.py` | generator eigenvalues $\lambda_1=0>\lambda_2>\lambda_3$ (`lambda_2`, `lambda_3` are negative; slowest time $1/\lvert\lambda_2\rvert$) | $\nu_0=0$, $\nu_1=-\lambda_2$ slowest |
| design note | eigenvalues $\lambda_0=0$, $\lambda_1$ slowest | $\nu_0$, $\nu_1$ |
| committor sections, Table 7 | $A$, $B$ as sets | $\mathcal{A}$, $B$ |
| theory notes | $p_N$ (EM chain target) | $p^{\rm EM}_N$ |
| grids, `stage0.py` | `h` (grid spacing) | $\Delta x$ |
| `ground_truth.py` | well height `h`, width `a`, tilt `eps` | named in full where used (§8) |
| `stage0.py` | force scale `s` $=\beta_{\rm hot}/\beta$ | $\beta_{\rm hot}/\beta$ |
| records | "KL to exact drift" | $\mathrm{KL}(F_\theta\,\|\,Q^*)$ on forward paths |
| records | "forward KL" | $\mathrm{KL}(Q^*\,\|\,F_\theta)$ on exact paths |
| records | "bias cost"; "exact cost" | $\mathrm{KL}(F_\theta\,\|\,P)$; $\mathrm{KL}(\pi\,\|\,p_T(\cdot\mid A))$ |
| design note §3.19, below Table 5c | $(1-\gamma)/2$ | $(1-\gamma_E)/2$ |
