## 8. Toy fixtures

Each fixture has exact reference numbers, computed without sampling on a grid or in closed form; §8.8 collects the main ones. Grids and run outputs live in the git-ignored `SCRATCH/`, so each subsection names the command that regenerates them. Commands run from `energy_sampling/` on CPU in seconds to minutes; scripts are in `analysis/nsde_toys/` and hard-code output paths under the owner's checkout.

![Potentials in kT above the start A. Left: the 1D double well at the four barrier-ladder rungs (§8.4), with B shaded from the base rung's barrier top. Centre: ring R. Right: three-hole H (s: upper saddles, m: intermediate minimum, p: direct pass). Dashed lines: the cuts for the channel split. Script: `docs/design/nsde_grounding/fig/make_fixtures_fig.py`, which imports the potentials from the code.](../fig/fixtures.png)

### 8.1 Reference method

**Definition 8.1 (SqRA grid chain).** Nodes $x_i$ lie on a regular grid of spacing $\Delta x$ with $A$ as a node, and the box has reflecting walls. Neighbours $i\sim j$ jump at rate

$$ L_{ij} = (\beta\Delta x^2)^{-1}\exp\left(-\tfrac{\beta}{2}[U(x_j)-U(x_i)]\right), $$

and $L_{ii} = -\sum_{j\sim i}L_{ij}$. This is the square-root approximation of the generator of (2.1), whose diffusion constant is $1/\beta$ (Lie, Fackeldey and Weber 2013, SIAM J. Matrix Anal. Appl. 34(2), the SqRA construction [pointer unchecked]).

**Proposition 8.2 [PROVED].** $L$ is in detailed balance with the node masses $\pi_i\propto e^{-\beta U(x_i)}$. Hence the grid's $\pi$ is exactly stationary, and $\Pi^{1/2}L\,\Pi^{-1/2}$ with $\Pi = \operatorname{diag}(\pi_i)$ is symmetric.

*Proof.* $\pi_iL_{ij}\propto e^{-\beta U(x_i)}e^{-\beta[U(x_j)-U(x_i)]/2} = e^{-\beta[U(x_i)+U(x_j)]/2}$, which is symmetric in $i,j$. ∎

**How the tables are computed.** In 1D the symmetrised matrix is tridiagonal, so one eigendecomposition gives $p_t(x_j\mid A)/\pi_j = \sum_n\chi_n(A)\chi_n(x_j)e^{-\nu_nt}$, with $\chi_n$ the $\pi$-orthonormal eigenvectors, the grid form of the $\chi_k$ of Proposition 3.12 (`ground_truth.py:156-173`). In 2D, time is stepped by Crank–Nicolson at step $\Delta t$, with a Rannacher start: two implicit-Euler half steps for each of the first two steps (`ground_truth_2d.py:150-172`).

**What is stored.** On the trainer's grid $t_k$ the code stores $p_t(\cdot\mid A)$, $h$ (backward equation, terminal value $\varphi$), $u^* = \sigma^2\nabla\log h$ (central differences), $q_B$, $\rho_a$ and the physical reversal $\mathrm{rev}^* = b+\sigma^2\nabla\log(p_t/\pi)$, masked where $p_t/\pi\le10^{-8}$. The grids approximate $p_T$, not $p^{\rm EM}_N$ (§4). The Euler–Maruyama chain enters only when $u^*$ is run through the trainer's simulator, which is called the **exact control**.

**Proposition 8.3 [PROVED] (channel split).** For the grid chain, let $\mathcal C$ be a set of directed cut edges $i\to j$ that separates $A$ from $B$ (the grid form of a cut part in Definition 7.6), and let $h_B$ be as in (3.6). Then the expected net number of crossings of $\mathcal C$ under $Q^*$ conditioned on $X_T\in B$ is

$$ \Pi_{\mathcal C}(Q^*) = \frac{1}{\pi(B)}\int_0^T\sum_{(i\to j)\in\mathcal C}\left[p_t(x_i\mid A)L_{ij}h_B(x_j,t) - p_t(x_j\mid A)L_{ji}h_B(x_i,t)\right]\mathrm dt. $$

*Proof.* Under $P$, the expected number of $i\to j$ jumps in $[t,t+\mathrm dt]$ is $p_t(x_i\mid A)L_{ij}\,\mathrm dt$. The conditioned law weights a path by $\varphi(X_T)\mathbf 1_B(X_T)/h_B(A,0)$. By the Markov property, the conditional mean of this weight after a jump into $x_j$ at $t$ is $h_B(x_j,t)/h_B(A,0)$. Subtract the reverse jumps. Finally, $h_B(A,0) = \int_Bp_T\varphi = \pi(B)$. ∎

A path from $A$ to $B$ crosses a separating cut a net $+1$ times, so the $\Pi_{\mathcal C^{(m)}}(Q^*)$ of a cut's parts $\mathcal C^{(m)}$ (one per channel) sum to 1: the **channel split** of Definition 7.6. With $\mathbf 1_B$ in place of $\varphi\mathbf 1_B$, and normaliser $p_T(B\mid A)$, it is physics' split. The code integrates by the trapezoid rule (`ground_truth_2d.py:367-383`).

### 8.2 Ornstein–Uhlenbeck closed form

The OU fixture has $U = \kappa x^2/2$ with $\kappa = 1$, $\beta = 5$, $A = 2$ and $\Delta t = 0.02$. Every path law is Gaussian.

**Proposition 8.4 [PROVED].** Let $a_{\rm OU} := 1-\kappa\Delta t$. Then $p^{\rm EM}_N(\cdot\mid A) = \mathcal N(a_{\rm OU}^NA,\,v_N)$ with $v_N = \sigma^2\Delta t(1-a_{\rm OU}^{2N})/(1-a_{\rm OU}^2)$, and $\pi = \mathcal N(0,v_\pi)$ with $v_\pi = 1/(\beta\kappa)$. So

$$ \mathrm{KL}(\pi\,\|\,p^{\rm EM}_N) = \tfrac12\left[v_\pi/v_N - 1 - \ln(v_\pi/v_N) + a_{\rm OU}^{2N}A^2/v_N\right]. $$

As $N\to\infty$ this tends to $\tfrac12[r_{\rm OU}-1-\ln r_{\rm OU}]$ with $r_{\rm OU} := 1-\kappa\Delta t/2$, that is, to $(\kappa\Delta t)^2/16+O((\kappa\Delta t)^3)$.

*Proof.* Unrolling gives $x_N = a_{\rm OU}^NA+\sigma\sqrt{\Delta t}\sum_{j<N}a_{\rm OU}^j\xi_{N-1-j}$, with iid standard normal $\xi$. The display is then the Gaussian KL. The chain's stationary variance is $\sigma^2\Delta t/(1-a_{\rm OU}^2) = v_\pi/r_{\rm OU}$. ∎

| horizon $T$ | 0.5 | 1 | 2 | 5 | 10 |
|---|---|---|---|---|---|
| $\mathrm{KL}(\pi\,\|\,p^{\rm EM}_N)$ (nats) | 5.7273 | 1.5182 | 0.17725 | 4.311e-4 | 2.518e-5 |
| $\mathrm{KL}(\pi\,\|\,p_T)$, continuous time (nats) | 5.8814 | 1.5707 | 0.18666 | 4.540e-4 | 2.06e-8 |
| path KL to $P$ of $\pi$ on Brownian-bridge routes (nats) | 5.744 | 1.633 | 0.907 | 5.32 | 17.65 |

*OU exact cost on the EM chain and in continuous time, against a $\pi$ endpoint on Brownian bridges pinned at $A$ (the PIS-type choice). Rows 1 and 3: `ou_checks.json` item 3; rows 1–2 re-evaluated here from the closed forms. The costs differ at order $\Delta t$; at $T = 10$ row 1 is the chain's stationary mismatch $(\kappa\Delta t)^2/16$. The discrete half-bridge's path KL equals row 1 to within $1.6\times10^{-12}$ at every $T$ (§4; `ou_checks.json` item 3).*

Script: `SCRATCH/nsde_design_nov24/check_owner_idea/ou_checks.py` (local scratch, not in the repository); edit its dead output path `OUT` (line 11) first.

### 8.3 The 1D tilted double well (the system of training stage O1, §9.1)

**Definition 8.5.** $U(x) = E_0((x/\ell_{\rm w})^2-1)^2+\epsilon_{\rm w} x$, with well height $E_0$, half-width $\ell_{\rm w}$ and tilt $\epsilon_{\rm w}$ (code: `well_h`, `well_a`, `tilt`). The base is $(\beta,E_0,\ell_{\rm w},\epsilon_{\rm w}) = (5,1,1,0.25)$. $A$ is the deep minimum and $B = \{x>x^\ddagger\}$, with $x^\ddagger$ the barrier top. $T = 2$ (also 1 and 5) and $\Delta t = 2\times10^{-3}$, so $N = 1{,}000$ (also $10^{-3}$). The grid has $\Delta x = 2.5\times10^{-3}$, walls at $-1.9$ and $1.8$, and 1,480 nodes.

**Reference values 8.6 [MEASURED].** These add to §8.8. Sources: `SCRATCH/nsde_toys/out/ladder/gt_base.json` and `gt_adw_b5_T{1,2,5}.json`; the record `docs/results/nsde-half-bridge-toys-2026-12-03.md`; the first-passage time from the report `SCRATCH/nsde_toys/doc/half_bridge_report.html` §1.

- **Base system.**
    - Minima and barrier: $A = -1.0299$; $x^\ddagger = 0.0627$, 6.31 kT above $A$; the shallow minimum $+0.9671$, 2.50 kT above $A$.
    - Curvatures: $H_A = 8.73$; $U''(x^\ddagger) = -3.95$.
    - Time scales: $1/\nu_1 = 53.8$. Physics' mean first-passage time from $A$ to $x^\ddagger$ is 313.
- **Blended target.** At $c = 1$ and $T = 2$, $\rho_{1/2}(B) = 0.0137$.
- **Exact control,** at $T = 2$ and $\Delta t = 2\times10^{-3}$ (record :308, :396, :285):
    - $B$ fraction $0.08518\pm0.00024$;
    - share of $B$-landing paths already past $x^\ddagger$ at $t = 0.5$: $0.069\pm0.003$;
    - $\log w$ spread (as defined in §9, criterion 3): 0.165–0.253 nats over the exact-control evaluations of the 1D base runs.
- **Checks.** $h(A,0) = 1$ to $3\times10^{-15}$. The 2D grid of §8.5 reproduces the exact cost, $p_T(B\mid A)$ and $\pi(B)$ to relative errors of $4\times10^{-5}$, 0.7% and $1.3\times10^{-4}$.

**Command.** `python analysis/nsde_toys/ground_truth.py`, with variants `--T 1`, `--T 5`, `--dt 1e-3` and `--start shallow`, each with its own `--out`. The per-start grids of §9 come from `--starts -0.8,-0.6,-0.3,0,0.3,0.6,0.8 --a_list 1.0 --lean 1`.

### 8.4 The barrier ladder

The ladder has four rungs, barriers of 6.31 (the base system), 10, 15 and 20 kT above $A$, reached by raising $\beta$ with $E_0 = \ell_{\rm w} = 1$ and $\epsilon_{\rm w} = 1.25/\beta$, so $\pi(B)$ stays near 0.08. Fixed across rungs: $T = 2$, $\Delta t = 2\times10^{-3}$, $\Delta x = 2.5\times10^{-3}$, walls at 30 kT (base: $-1.9$, $1.8$), and the $\mathrm{rev}^*$ mask at $10^{-12}$. The usual mask, $10^{-8}$, would hide 13% of exact $B$-path points at 20 kT.

**Reference values 8.7 [MEASURED].** The rungs, from grid eigenvalues (`SCRATCH/nsde_toys/out/ladder/rung_table.json`, local scratch, whose `lambda1`, `lambda2` are our $\nu_1$, $\nu_2$), and their accuracy checks.

| barrier above $A$ (kT) | $\beta$ | $A$ | $x^\ddagger$ | $1/\nu_1$ (time units) | $T/\tau_{\rm TP}$ |
|---|---|---|---|---|---|
| 6.31 | 5 | −1.0299 | 0.0627 | 53.8 | 2.54 |
| 10 | 8.717 | −1.0175 | 0.0359 | 2.01e3 | 2.23 |
| 15 | 13.73 | −1.0112 | 0.0228 | 2.89e5 | 2.01 |
| 20 | 18.73 | −1.0082 | 0.0167 | 4.23e7 | 1.87 |

*Ladder rungs. With $\Delta U := U(x^\ddagger)-U(A)$, $\tau_{\rm TP} := \ln(2e^{\gamma_E}\beta\Delta U)/|U''(x^\ddagger)|$ is the transition-path-time estimate in `barrier_ladder.py:125`. Compare the last two columns: the slowest relaxation time grows by six orders of magnitude while $T$ stays near two transition-path times.*

Checks (`ladder/accuracy_beta10_beta15_beta20.json`): halving $\Delta x$ moves $p_T(B\mid A)$ by at most $1.4\times10^{-3}$ and the cost by at most $1.7\times10^{-5}$, both relative; the exact control's $B$ fraction lies within 0.74 SE of $\pi(B)$ on the three upper rungs.

A "climb" axis, a higher barrier at fixed curvature, is the same SDE under $y = x/\ell_{\rm w}$ (`barrier_ladder.py` docstring); it was not trained.

**Command.** `python analysis/nsde_toys/barrier_ladder.py grids --rungs base,beta10,beta15,beta20`, then `table` and `accuracy`.

### 8.5 The rotated separable well and its $d$-dimensional extension

$U(x) = U_1(e\cdot x)+\tfrac{\kappa}{2}(f\cdot x)^2$, with $U_1$ the base well of §8.3, $e = (\cos30^\circ,\sin30^\circ)$, $f = (-\sin30^\circ,\cos30^\circ)$ and $\kappa = 4$. $A = -1.0299\,e$, $B = \{e\cdot x>x^\ddagger\}$, and $\beta$, $T$, $\Delta t$ are as in §8.3. At dimension $d$, $d-1$ harmonic directions of curvature $\kappa$ lie across $e$ (`half_bridge_nd.py`).

**Proposition 8.8 [PROVED] (factorisation).** Write $s = e\cdot x$ (the reaction coordinate, a CV in the sense of §2.5) and $y = f\cdot x$. Then $u^* = u^*_1(s,t)\,e+u^*_y(y,t)\,f$, where $u^*_1$ is the 1D table and

$$ u^*_y = \frac{\sigma^2\alpha m_t^2\,y}{1-\alpha v_\infty(1-m_t^2)},\qquad m_t = e^{-\kappa(T-t)},\quad v_\infty = \frac{\sigma^2}{2\kappa},\quad \alpha = \frac{1}{v_\infty(1-e^{-2\kappa T})}-\frac{1}{v_\infty}. $$

*Proof.* The noise is isotropic and $U$ separates in $(s,y)$. So (2.1) splits into the 1D process and an OU process in $y$ started at 0, and $\varphi$ and $h$ factorise. In $y$, $\varphi_y\propto e^{\alpha y^2/2}$, and given $Y_t = y$, $Y_T\sim\mathcal N(m_ty,\,v_\infty(1-m_t^2))$. The Gaussian expectation gives $\log h_y = \alpha m_t^2y^2/[2(1-\alpha v_\infty(1-m_t^2))]+\text{const}$. ∎

Here $\alpha v_\infty\approx1.1\times10^{-7}$, so $|u^*_y|\le9\times10^{-7}|y|$: the exact bias points along $e$.

**Reference values 8.9 [MEASURED].**

- **2D grid against the 1D table** (Stage 0 record `docs/results/nsde-stage0-exact-2d-2026-12-05.md`, Table 1; $\Delta x = 0.02$). The RMS error of $u^*$ along $e$ is 0.08–0.19% of the RMS $u^*$.
- **Helper-width floors** of the exact drift with the exact helper, at $d$ up to 128: §4 (record :417-422).

**Command.** `python analysis/nsde_toys/ground_truth_2d.py sep`, and `CUDA_VISIBLE_DEVICES=-1 python analysis/nsde_toys/var_floor_check.py`.

### 8.6 The ring R and the tilted ring Rc

**R** (Stage 0 record :23; `tests.md` §1.1). $U = 5(r^2-1)^2+2y^2+0.5x$ with $r^2 = x^2+y^2$.

- **Parameters.** $\beta = 3$, $T = 2$, $\Delta t = 2\times10^{-3}$; box $[-1.6,1.6]^2$, $\Delta x = 0.02$.
- **Start and target.** $A = (-1.012,0)$. $B$ is the basin of $(0.987,0)$ under steepest descent on the grid.
- **Passes.** Two passes at $(0.125,\pm0.886)$, 7.0 kT above $A$. The straight line from $A$ to $B$ crosses the central maximum, 16.5 kT above $A$.
- **Curvatures at $A$.** 4.5 and 41.5.
- **Cut.** $x = 0.118$, with the channels split at $y = 0$.

**Rc** is R plus $0.3y$, with $A = (-1.010,-0.067)$. Its passes are 6.2 kT (lower) and 7.8 kT (upper) above $A$.

**Reference values 8.10 [MEASURED].** Sources: Stage 0 record Tables 1–2; `SCRATCH/nsde_design_dec04/tests.md` Table 1 (local scratch).

- **R, grid.** The $Q^*$ upper share is 0.499995 (0.5 by symmetry). The collapse excess is 0.0510 nats per channel. This excess is the extra cost when one channel's cut column absorbs (§6).
- **R, exact control** ($10^5$ paths): upper share $0.507\pm0.007$, $B$ fraction $0.0570\pm0.0007$, bias cost $0.158\pm0.002$ nats.
- **Rc** (`tests.md` only): upper share 0.223 for $Q^*$, against 0.189 for physics' $B$-landing paths and 0.187 stationary. Collapse excess 0.019 nats (upper blocked), 0.112 (lower).

**Command.** `python analysis/nsde_toys/ground_truth_2d.py split --toy R --kill upper` (likewise `--toy Rc`), then `python analysis/nsde_toys/stage0.py 0b --toy R`.

### 8.7 The three-hole potential H

$$ U = 3e^{-x^2-(y-1/3)^2}-3e^{-x^2-(y-5/3)^2}-5e^{-(x-1)^2-y^2}-5e^{-(x+1)^2-y^2}+0.2x^4+0.2(y-1/3)^4 $$

(Metzner, Schütte and Vanden-Eijnden 2006 [pointer unchecked]; parameters from Stage 0 record :24-26 and `tests.md` §1.1).

- **Parameters.** $\beta = 3$, $T = 5$, $\Delta t = 5\times10^{-3}$. Box $[-2.6,2.6]\times[-2.2,3.0]$, whose edge lies at least 35.9 kT above the minimum; $\Delta x = 0.02$.
- **Start and target.** $A = (-1.048,-0.042)$. $B$ is the basin of $(1.048,-0.042)$.
- **Channels.**
    - The direct pass at $(0,-0.316)$ lies 7.8 kT above $A$.
    - The upper channel crosses saddles at $(\pm0.617,1.103)$, 7.0 kT above $A$, via an intermediate minimum at $(0,1.537)$, 5.46 kT above $A$.
    - The cut is at $x = 0.002$; the upper channel is $y>0.519$ there.
- **Curvatures at $A$.** 8.5 and 13.6.

**Reference values 8.11 [MEASURED].** Sources: Stage 0 record Tables 1–2; `tests.md` Table 1.

- **Upper share.** Physics' $B$-landing paths: 0.2255. $Q^*$: 0.2164. Stationary transition path theory: 0.401.
- **Collapse excess.** 0.1524 nats with the upper channel blocked, 0.8075 with the lower.
- **Grid checks.** Halving the Crank–Nicolson step changes nothing to 4 digits. On `tests.md`'s smaller box, halving $\Delta x$ to 0.01 moves the upper share from 0.2164 to 0.2171.
- **Exact control** ($10^5$ paths): upper share $0.2188\pm0.0019$, $B$ fraction $0.4956\pm0.0016$. Its bias cost, $1.950\pm0.006$ nats, is 2.2% above the grid value 1.908; at $\Delta t = 2.5\times10^{-3}$ it is $1.942\pm0.008$, still 1.8% above (Stage 0 record :208). The excess is untraced.
- **Other horizons and $\beta$:** Table 7.1 (on `tests.md`'s smaller box $[-2,2]\times[-1.5,2.5]$).

**Command.** `python analysis/nsde_toys/ground_truth_2d.py split --toy H --kill upper,lower`, then `python analysis/nsde_toys/stage0.py 0b --toy H`.

### 8.8 Summary

**Reference values 8.12 [MEASURED].** Every fixture's exact references, from grid solves or the OU closed form (sources in §8.2–§8.7).

| fixture | $\beta$ | $T$ | $\Delta t$ | barrier above $A$ (kT) | $\pi(B)$ | $p_T(B\mid A)$ | exact cost (nats) | $Q^*$ upper share |
|---|---|---|---|---|---|---|---|---|
| OU (§8.2) | 5 | 2 | 0.02 | none | – | – | 0.17725 (EM) | – |
| 1D base | 5 | 1 / 2 / 5 | 2e-3 | 6.31 | 0.0852 | 8.73e-4 / 2.42e-3 / 6.91e-3 | 0.394 / 0.2455 / 0.143 | – |
| 1D, start at the shallow minimum $+0.967$ | 5 | 2 | 2e-3 | – | 0.0852 | 0.973 | 3.332 | – |
| ladder 10 / 15 / 20 kT | 8.717 / 13.73 / 18.73 | 2 | 2e-3 | 10 / 15 / 20 | 0.0804 / 0.0785 / 0.0777 | 5.73e-5 / 3.65e-7 / 2.36e-9 | 0.547 / 0.948 / 1.344 | – |
| ring R | 3 | 2 | 2e-3 | 7.0 (both passes) | 0.0578 | 1.93e-3 | 0.157 | 0.500 |
| tilted ring Rc | 3 | 2 | 2e-3 | 6.2 / 7.8 | 0.0585 | 2.40e-3 | 0.148 | 0.223 |
| three-hole H | 3 | 5 | 5e-3 | 7.8 direct / 7.0 upper | 0.498 | 5.69e-3 † | 1.908 | 0.216 |

*Exact references, no sampling. The exact cost is the bias cost a trained forward should reach; the $Q^*$ share is the fraction of the half-bridge's $B$-landing paths using the upper channel. † On `tests.md`'s smaller box.*
