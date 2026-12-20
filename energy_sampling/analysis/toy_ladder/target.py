"""The toy ladder's target: a per-condition mixture of Gaussians on [-1, 1]^N with an exact log Z(c).

    log R(x | c) = b(c) + log sum_m w_m(c) prod_d n_d(x_d; mu_md(c), sigma)

n_d is the normal density restricted to [-1, 1] on a bounded row ('b') and the wrapped normal of period 2 on a
circular row ('c'); the flow's rows live on the same chart (models/spline_flow.py: bounded rows on the closed [-1, 1],
wrapped rows folded onto [-1, 1) with period 2). So

    log Z(c) = b(c) + log sum_m w_m(c) prod_{d bounded} [Phi((1 - mu_md)/sigma) - Phi((-1 - mu_md)/sigma)]

exactly (a wrapped normal integrates to 1 over a period), each mode's mass under p is its term's share, and exact
samples come from picking a mode and then a truncated (inverse-CDF) or wrapped normal per row.

mu_md(c), log w_m(c) and the level b(c) are smooth random functions of c in R^{d_c}: random Fourier features
phi(c) = sqrt(2/K) cos(c W + u), W ~ N(0, smooth^2), times fixed Gaussian weights. `smooth` is the condition-smoothness
dial (the features' frequency), `mode_amp` how far a mode centre moves over the condition range, `weight_spread` how
unequal the mode weights are, `level_amp` the spread of log Z(c) across conditions (nats). Conditions are drawn
uniform on [-1, 1]^{d_c}. All arithmetic is float64.

rot (all rows circular): each basin's axes are turned by its own random rotation R_m, so a stretched basin (aniso) lies
at an angle to the chart's rows: n_m(x) = N(R_m^T wrap(x - mu_m); 0, diag(sig_m^2)), nearest periodic image only
(exact to far below float64 resolution while the widest basin width is << the period 2). An autoregressive flow then
has to shift each conditional with the earlier rows. log Z is unchanged (every basin integrates to 1 on the torus).
offsets() and sig_of() then speak in the basin's own frame (R_m^T d, the axis widths), so whitened offsets d / sig
mean the same thing with or without rotation.

Discrete conditions (n_disc = K >= 2; conditional toy, 2026-12-11): the condition vector is [one-hot(k) over K | c in
R^{d_c}], and condition k shifts every basin's log-weight by D[k, m] and the level by b[k]:

    log w(k, c) = log_softmax(phi(c) B + D[k]),   b(k, c) = phi(c) L + b[k]

Basin centres and shapes are the same in every condition (delta = 0) and every basin is present in every condition.
D ~ U(-disc_w, disc_w) per (k, m), centred over k (owner 2026-12-10: weights shift by up to 2 nats between
conditions, i.e. disc_w 1), and b ~ N(0, disc_level^2) per k centred over k and rescaled by sqrt(K / (K - 1)), from
their own generator (seed + 4242); the average condition is the base target. K = 1: no shift (a centred single row is zero) and no one-hot column (a one-hot over one
condition carries no information), so n_disc 1 is the base target bit for bit. log Z(k, c), mode masses and exact
draws go through log_w / level, so they stay exact per condition.

Condition families (2026-12-11; every knob off reproduces the above bit for bit):

Discrete operations (disc_op 'sperm' / 'sperm_t', K >= 2, every row circular): condition k is the torus isometry
g_k(x) = wrap(P_k x + t_k), P_k a signed permutation (P_k[j, perm_k[j]] = sgn_k[j]) and t_k in {0, 1}^N ('sperm_t'; 0
for 'sperm'); g_0 = identity. Cell (k, m) is the exact pushforward of basin m: centre wrap(P_k mu_m + t_k), rotation
P_k R_m, widths s_m, so log Z, masses and barriers are those of the base. Own basins (disc_rho > 0, hier): in each
condition round(disc_rho x n_meta) metastable basins are replaced by a basin of that condition alone, placed rigidly
(the slot's shape and weight, a new frame Q and centre u) behind b_major from every other head of the condition. The
condition vector's discrete columns (cond_in): the one-hot ('onehot'), [vec(P_k) | t_k] ('op') or both ('both').

Continuous molecule axis (cc, hier with d_c >= 1): every property of metastable basin j is a multi-octave random-feature
field of the real condition c, G(c) = sum_l rho^l Phi_l(c) A_l / sqrt(sum_l rho^2l), Phi_l = sqrt(2/F) cos(c W_l + u_l),
W_l ~ N(0, (freq lac^l)^2), so E[G^2] = 1 and rho (the property's roughness) weights the higher octaves. Position:
z_j = pos_amp G / sqrt(N) whitened, centre wrap(mu0 + R_m (s_m * z_j)). Major position (pos_major_amp): one field per
major basin A, a chart displacement d_A = pos_major_amp w_geo G_A / sqrt(N) (w_geo = the geometric mean of the layout's
axis widths) added to every component of A (as z_j += s_j^-1 R_j^T d_A), so a major's basins move together and keep
their relative placement. Weight: log w += w_amp G + gate + step. Width:
s_m exp(width_amp (tanh G - 1)) (only shrinks). Level: level_amp G. Gates (split / merge): sibling pairs (a, b) whose
weights fall by `off` nats on opposite signs of G (sharpness gate_sharp, threshold gate_thr). Step (a harsh condition
step, h = sigmoid(step_sharp c_0)): step_n basins appear (even list positions) or vanish (odd) across c_0 = 0, and every
other basin moves by step_shift h e_j and shifts its log weight by step_w h eps_j. log Z(c) = the level.

Mixed (n_mol >= 1, cc and K >= 2): row r is molecule r // K under condition r % K; cells are the operation pushforward of
the molecule's cc basins, own basins carry their slot's field in their own frame."""
import math

import torch

_LOG2PI = math.log(2.0 * math.pi)


def _gamma_draw(shape, k, gen, dev):
    """Gamma(k, 1) draws (k >= 1) by Marsaglia-Tsang rejection on gen; bounded at 200 rounds (acceptance > 0.95)."""
    d = k - 1.0 / 3.0
    c = 1.0 / math.sqrt(9.0 * d)
    out = torch.empty(shape, dtype=torch.float64, device=dev)
    todo = torch.ones(shape, dtype=torch.bool, device=dev)
    for _ in range(200):
        x = torch.randn(shape, dtype=torch.float64, generator=gen, device=dev)
        u = torch.rand(shape, dtype=torch.float64, generator=gen, device=dev)
        v = (1.0 + c * x) ** 3
        ok = todo & (v > 0) & (torch.log(u) < 0.5 * x * x + d - d * v + d * torch.log(v.clamp_min(1e-300)))
        out[ok] = (d * v)[ok]
        todo &= ~ok
        if not bool(todo.any()):
            return out
    raise RuntimeError('_gamma_draw: rejection did not finish in 200 rounds')

# continuous-condition (cc) settings: run.py's cc_<key> knobs; every amplitude 0 = no dependence on c
CC_DEFAULTS = dict(pos_amp=0.0, pos_rough=0.0, w_amp=0.0, w_rough=0.0, width_amp=0.0, width_rough=0.0,
                   level_amp=0.0, level_rough=0.0, gates=0, gate_thr=0.0, gate_sharp=4.0, gate_rough=0.0, off=12.0,
                   step_n=0, step_shift=0.0, step_w=0.0, step_sharp=50.0, freq=2.0, oct=3, lac=3.0, feat=32,
                   pos_major_amp=0.0, pos_major_rough=0.0)
DISC_OPS = ('', 'sperm', 'sperm_t')
COND_INS = ('onehot', 'op', 'both')
DRAWS = ('uniform', 'grid', 'sobol', 'mid')


def _wrap(u):
    return u - 2.0 * torch.round(u / 2.0)


def real_conditions(n, d_c, seed, draw='uniform'):
    """[n, d_c] real condition points (float64, CPU): 'uniform' on [-1, 1]^d_c; 'grid' (d_c 1) c_i = -1 + (2i + 1)/n;
    'mid' (d_c 1) the n midpoints of the grid of n + 1, -1 + 2(i + 1)/(n + 1); 'sobol' a scrambled Sobol set."""
    f64 = torch.float64
    if draw == 'uniform':
        g = torch.Generator().manual_seed(int(seed))
        return torch.rand(n, d_c, generator=g, dtype=f64) * 2 - 1
    if draw in ('grid', 'mid'):
        if d_c != 1:
            raise ValueError(f"draw {draw!r} needs d_c 1, got {d_c}")
        i = torch.arange(n, dtype=f64)
        return (-1.0 + (2 * i + 1) / n if draw == 'grid' else -1.0 + 2.0 * (i + 1) / (n + 1))[:, None]
    if draw == 'sobol':
        if d_c < 1:
            raise ValueError('draw sobol needs d_c >= 1')
        return torch.quasirandom.SobolEngine(d_c, scramble=True, seed=int(seed)).draw(n, dtype=f64) * 2 - 1
    raise ValueError(f'draw {draw!r}: one of {DRAWS}')


# ---------------------------------------------------------------- hierarchical landscape (owner, 2026-12-03)
HIER_DEFAULTS = dict(majors=6, metas=4, nests=3, w_min=0.006, ratio=(8.0, 30.0), vol=100.0, turn=0.14,
                     b_major=10.0, b_meta=(2.0, 5.0), b_nest=(0.5, 1.0), f_major=2.0, f_meta=2.0, f_nest=1.0)
MAX_TRIES = 50       # redraws of one placement (nested component, metastable basin) before the layout gives up
MAX_MAJOR_TRIES = 200
CHUNK_ELEMS = 2 ** 25
DENSITY_CHUNK_ELEMS = 2 ** 22   # log_r / resp: smaller (the circular rows' periodic images multiply the [rows, M, N]
# arrays; U-Many256 at 2^25 still asked 1.25 GB at once); no RNG, so the values do not depend on it   # row-chunking threshold for [rows, M, N] float64 intermediates (2026-12-06: H5's 32k-draw eval
# and U-Many256's 65k-draw eval ran out of memory; every earlier problem stays below it, so computes as before)
W_MAX = 0.19         # widest basin axis: MixtureTarget keeps the nearest periodic image only (guard at 0.2)


def _rotation(N, g, turn):
    """A random rotation: Haar (turn None), or exp(turn x K) with K = (G - G^T) / 2, G standard normal (turn 0 = the
    chart's own axes; larger turn = further from them)."""
    G = torch.randn(N, N, generator=g, dtype=torch.float64)
    if turn is None:
        q, r = torch.linalg.qr(G)
        return q * torch.sign(torch.diagonal(r))[None, :]
    return torch.linalg.matrix_exp(float(turn) * 0.5 * (G - G.T))


def line_energy(mu, R, s, logw, a, b, G=801):
    """[G] -log sum_j w_j N(x; mu_j, R_j diag(s_j^2) R_j^T) (unnormalised weights, constant dropped) along the straight
    torus path from a to a + wrap(b - a), nearest periodic image (all rows circular)."""
    t = torch.linspace(0.0, 1.0, G, dtype=torch.float64, device=a.device)
    x = a + t[:, None] * _wrap(b - a)
    d = _wrap(x[:, None, :] - mu[None])                                     # [G, J, N]
    y = torch.einsum('gjd,jde->gje', d, R) / s[None]
    return -torch.logsumexp(logw - 0.5 * (y ** 2).sum(-1) - torch.log(s).sum(-1), -1)


def line_energy_batch(mu, R, s, logw, a, bs, G=801):
    """[H, G] line_energy from a to each end bs [H, N] (one batched pass)."""
    t = torch.linspace(0.0, 1.0, G, dtype=torch.float64, device=a.device)
    x = a[None, None] + t[None, :, None] * _wrap(bs - a[None])[:, None, :]      # [H, G, N]
    d = _wrap(x[:, :, None, :] - mu[None, None])                            # [H, G, J, N]
    y = torch.einsum('hgjd,jde->hgje', d, R) / s[None, None]
    return -torch.logsumexp(logw - 0.5 * (y ** 2).sum(-1) - torch.log(s).sum(-1), -1)


def line_barrier(E):
    """Barrier (nats = kT) between the two ends of an energy profile E [G]: the best pass k, scored from the shallower
    side, max_k [E_k - max(min E[:k+1], min E[k:])] (>= 0). It is 0 for a single well or a monotone profile, and for
    two wells it is the climb out of the shallower one to the highest point between them."""
    lo_l = torch.cummin(E, 0).values
    lo_r = torch.flip(torch.cummin(torch.flip(E, (0,)), 0).values, (0,))
    return float((E - torch.maximum(lo_l, lo_r)).max().clamp_min(0.0))


def hier_layout(N, seed=0, **kw):
    """A rugged landscape on the torus [-1, 1)^N as a Gaussian mixture: `majors` major basins, each holding `metas`
    metastable basins, each holding `nests` nested components (M = majors x metas x nests).

    Shape: every metastable basin has its own rotation (_rotation(turn)) and principal widths log-spaced from w_min x v
    to w_min x v x r (axis k is the k-th stiffest in every basin), r log-uniform in `ratio` (the stiff/soft ratio), v
    log-uniform in [vol^(-1/2N), vol^(1/2N)] (a volume factor; w_min is the median stiffest width), redrawn while the
    widest axis exceeds W_MAX. Its nested components share that shape (detail inside a basin).
    Mass: a component's weight is exp(-(F_major + F_meta + F_nest)), each F uniform in [0, f_level] kT.
    Placement by barrier height (line_barrier on the straight path, kT, with the whole mixture placed so far):
      nested: a new component goes along a random whitened direction of its basin from a random earlier component of
        the same basin (the basin built alone at the origin), at the distance giving a barrier uniform in b_nest;
      metastable: a new basin goes along a random direction from a random earlier basin of the same major, heaviest
        component to heaviest component, barrier uniform in b_meta;
      either is redrawn while it sits behind a barrier below 0.9 x the level's lower bound from any sibling;
      major: the first basin's heaviest component goes to a uniform random point; the whole major is redrawn until the
        barrier from each of its metastable basins' heaviest components to every earlier major's is >= b_major.
    Barriers are pairwise and on straight paths, so the minimum-energy path between two basins can be lower.
    Returns dict(mu [M, N], R [M, N, N], s [M, N], logw [M] (normalised), major [M], meta [M] (long; meta indexes the
    metastable basin globally), barriers: the barriers achieved at placement per level (kT), params)."""
    p = {**HIER_DEFAULTS, **kw}
    f64 = torch.float64
    g = torch.Generator().manual_seed(int(seed) + 31337)
    U = lambda lo, hi: lo + (hi - lo) * float(torch.rand((), generator=g, dtype=f64))
    pick = lambda n: int(torch.randint(n, (), generator=g))
    unit = lambda: (lambda v: v / v.norm())(torch.randn(N, generator=g, dtype=f64))
    lo_r, hi_r = p['ratio']
    placed = []          # (mu, R, s, logw, major, meta) of every accepted component
    heads_all = []       # (index into placed, major) of every accepted metastable basin's heaviest component
    ach = {'nest': [], 'meta': [], 'major': []}

    def mix(extra, base=True):
        allc = ([c[:4] for c in placed] if base else []) + extra
        return (torch.stack([c[0] for c in allc]), torch.stack([c[1] for c in allc]),
                torch.stack([c[2] for c in allc]), torch.tensor([c[3] for c in allc], dtype=f64))

    def barrier(m, a, b):
        return line_barrier(line_energy(*m, a, b))

    def place(make, a, v, B, fixed, base):
        """Distance t along v from a whose straight-path barrier (a -> a + t v, mixture = placed (if base) + fixed +
        make(t)) is B; returns (t, achieved barrier). Bounded: t doubles x1.5 up to 4 (else raise), then 50 halvings."""
        bar = lambda t: barrier(mix(fixed + make(t), base), a, a + t * v)
        hi = 0.01
        while bar(hi) < B:
            hi *= 1.5
            if hi > 4.0:
                raise ValueError('hier_layout: barrier unreachable within the period; lower the barrier or widths')
        lo = 0.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if bar(mid) < B else (lo, mid)
        return hi, bar(hi)

    def shape():
        for _ in range(MAX_TRIES):
            r = math.exp(U(math.log(lo_r), math.log(hi_r)))
            v = math.exp(U(-1.0, 1.0) * math.log(p['vol']) / (2 * N))
            s = p['w_min'] * v * r ** torch.linspace(0.0, 1.0, N, dtype=f64)
            if float(s[-1]) <= W_MAX:
                return s
        raise ValueError('hier_layout: basin widths keep exceeding W_MAX; lower w_min, ratio or vol')

    meta_id = 0
    for A in range(p['majors']):
        Fa = U(0.0, p['f_major'])
        for _attempt in range(MAX_MAJOR_TRIES):
            comps, heads = [], []          # this major: (mu, R, s, logw, meta); heads index into comps
            got_n, got_m = [], []
            for b_ in range(p['metas']):
                s = shape()
                Rm = _rotation(N, g, p['turn'])
                Fm = U(0.0, p['f_meta'])
                nests = [(torch.zeros(N, dtype=f64), -(Fa + Fm + U(0.0, p['f_nest'])))]
                for k in range(1, p['nests']):
                    w = -(Fa + Fm + U(0.0, p['f_nest']))
                    base_n = [(nm, Rm, s, nw) for nm, nw in nests]
                    for _try in range(MAX_TRIES):
                        j = pick(len(nests))
                        vdir = Rm @ (s * unit())
                        vdir = vdir / vdir.norm()
                        t, got = place(lambda t, j=j, vdir=vdir: [(nests[j][0] + t * vdir, Rm, s, w)], nests[j][0],
                                       vdir, U(*p['b_nest']), base_n, base=False)
                        cand = nests[j][0] + t * vdir
                        m_ = mix(base_n + [(cand, Rm, s, w)], base=False)
                        if all(barrier(m_, cand, nm) >= 0.9 * p['b_nest'][0] for nm, _ in nests):
                            break
                    else:
                        raise ValueError('hier_layout: could not place a nested component; lower nests or b_nest')
                    nests.append((cand, w))
                    got_n.append(got)
                hd = max(range(len(nests)), key=lambda q: nests[q][1])
                if not heads:
                    shift = (torch.rand(N, generator=g, dtype=f64) * 2 - 1) - nests[hd][0]
                    new = [(_wrap(nm + shift), Rm, s, nw) for nm, nw in nests]
                else:
                    fixed = [c[:4] for c in comps]
                    for _try in range(MAX_TRIES):
                        a = comps[heads[pick(len(heads))]][0]
                        vdir = unit()
                        mk = lambda t, a=a, vdir=vdir, nests=nests, hd=hd: [
                            (_wrap(nm - nests[hd][0] + a + t * vdir), Rm, s, nw) for nm, nw in nests]
                        t, got = place(mk, a, vdir, U(*p['b_meta']), fixed, base=True)
                        new = mk(t)
                        m_ = mix(fixed + new)
                        if all(barrier(m_, new[hd][0], comps[h][0]) >= 0.9 * p['b_meta'][0] for h in heads):
                            break
                    else:
                        raise ValueError('hier_layout: could not place a metastable basin; lower metas or b_meta')
                    got_m.append(got)
                heads.append(len(comps) + hd)
                comps += [c + (meta_id + b_,) for c in new]
            if heads_all:
                m_ = mix([c[:4] for c in comps])
                bmin = min(barrier(m_, comps[h][0], placed[i][0]) for h in heads for i, _ in heads_all)
                if bmin < p['b_major']:
                    continue
                ach['major'].append(bmin)
            break
        else:
            raise ValueError('hier_layout: could not place a major basin behind b_major; fewer majors or lower b')
        ach['nest'] += got_n
        ach['meta'] += got_m
        heads_all += [(len(placed) + h, A) for h in heads]
        placed += [c[:4] + (A, c[4]) for c in comps]
        meta_id += p['metas']
    lw = torch.tensor([c[3] for c in placed], dtype=f64)
    return dict(mu=_wrap(torch.stack([c[0] for c in placed])), R=torch.stack([c[1] for c in placed]),
                s=torch.stack([c[2] for c in placed]), logw=torch.log_softmax(lw, 0),
                major=torch.tensor([c[4] for c in placed]), meta=torch.tensor([c[5] for c in placed]),
                barriers=ach, params=p)


class MixtureTarget:
    def __init__(self, N=1, kinds='b', d_c=1, M=1, sigma=0.15, smooth=1.0, mode_amp=0.6, weight_spread=0.0,
                 level_amp=2.0, n_feat=16, seed=0, device='cpu', aniso=1.0, rot=0, hier=None, width_mult=None,
                 n_disc=0, disc_w=0.0, disc_level=0.0, disc_op='', disc_rho=0.0, cond_in='onehot', cc=None, n_mol=0,
                 check_c=None, skew=0.0):
        """skew a in (0, 1] (hier only): every basin axis lopsided, the log-gamma profile per axis in the basin frame,
        log n(u) = -(e^{e a u} - 1 - e a u) / a^2 - log s - log Z_a, u = y / s, sign e = +-1 per (basin, axis) from its
        own generator, Z_a = e^k k^-k Gamma(k) / a, k = 1 / a^2: same minimum and same curvature there as the Gaussian
        (a -> 0), a steep wall on one side and an exponential tail on the other; 0 = Gaussian (bit for bit).
        cc: a dict of CC_DEFAULTS keys (the continuous molecule axis; needs hier and d_c >= 1), None = off.
        check_c [n, d_c]: the real condition points the cc separation guard and the mixed own-basin placement are
        checked at (run.py passes the training and held-out points); None = a fixed set (grid / Sobol, 33 points)."""
        kinds = kinds * N if len(kinds) == 1 else kinds
        lay = None
        if cc is not None and hier is None:
            raise ValueError('cc (continuous condition fields) needs a hierarchical layout (hier)')
        if hier is not None:   # a rugged hierarchical landscape (hier_layout); every row circular; d_c 0, or the cc path
            if (d_c != 0 and cc is None) or (cc is not None and d_c < 1) or set(kinds) != {'c'} or aniso != 1.0 or rot:
                raise ValueError("hier needs d_c 0 (or d_c >= 1 with cc), every row circular (kinds 'c' * N), aniso 1 "
                                 "and rot 0 (it sets its own shapes and rotations)")
            lay = hier_layout(N, seed=seed, **dict(hier))
            M = int(lay['mu'].shape[0])
        if len(kinds) != N or set(kinds) - {'b', 'c'}:
            raise ValueError(f"kinds {kinds!r}: one of 'b' (bounded) or 'c' (circular) per row, N = {N}")
        self.N, self.kinds, self.d_c, self.M, self.sigma = N, kinds, d_c, M, float(sigma)
        self.dev = torch.device(device)
        dd = dict(dtype=torch.float64, device=self.dev)
        g = torch.Generator().manual_seed(int(seed))
        rn = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64).to(self.dev)
        ru = lambda *s: torch.rand(*s, generator=g, dtype=torch.float64).to(self.dev)
        self.K = n_feat
        # the cc path reads its own fields, not phi: no W draw, so every later draw (u, the layout's weights) is the d_c
        # 0 target's (all cc amplitudes 0 = that target bit for bit, the level aside)
        self.W = rn(d_c if cc is None else 0, n_feat) * float(smooth)
        if cc is not None:
            self.W = torch.zeros(d_c, n_feat, dtype=torch.float64, device=self.dev)
        self.u = ru(n_feat) * 2 * math.pi
        self.circ = torch.tensor([k == 'c' for k in kinds], device=self.dev)
        # mode centres: a base point plus mode_amp x a random-feature function of c
        self.base = ru(M, N) * 2 - 1
        self.A = rn(n_feat, M, N) * float(mode_amp)
        self.B = rn(n_feat, M) * float(weight_spread)
        self.L = rn(n_feat) * float(level_amp)
        # per-mode, per-row widths sig [M, N]: sigma everywhere (aniso 1), or stretched basins (aniso r > 1): in each
        # mode a random half of the rows (rounded down) are soft, sigma x sqrt(r), the rest stiff, sigma / sqrt(r)
        # (stiff/soft width ratio r; the geometric-mean width stays sigma for even N). Axis-aligned. Drawn from its own
        # generator so aniso 1 leaves every other random draw of the target unchanged.
        self.aniso = float(aniso)
        self.sig = torch.full((M, N), self.sigma, **dd)
        if self.aniso != 1.0:
            ga = torch.Generator().manual_seed(int(seed) + 7777)
            for m in range(M):
                soft = torch.randperm(N, generator=ga)[: N // 2]
                row = torch.full((N,), self.sigma / math.sqrt(self.aniso), dtype=torch.float64)
                row[soft] = self.sigma * math.sqrt(self.aniso)
                self.sig[m] = row.to(self.dev)
        if width_mult is not None:   # mixed basin widths: mode m's widths scaled by width_mult[m] (one factor per mode)
            wm = torch.as_tensor([float(v) for v in width_mult], **dd)
            if wm.shape != (M,) or bool((wm <= 0).any()):
                raise ValueError(f'width_mult: {M} positive factors (one per mode), got {list(width_mult)}')
            self.sig = self.sig * wm[:, None]
        self.rot = bool(rot)
        if self.rot:
            if not all(k == 'c' for k in kinds):
                raise ValueError("rot needs every row circular (kinds 'c' * N)")
            if float(self.sig.max()) > 0.2:
                raise ValueError("rot keeps the nearest periodic image only: basin widths must stay <= 0.2")
            gr = torch.Generator().manual_seed(int(seed) + 9999)
            q, r = torch.linalg.qr(torch.randn(M, N, N, generator=gr, dtype=torch.float64))
            self.R = (q * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))[:, None, :]).to(self.dev)   # [M, N, N]
        self.hier = lay
        if lay is not None:   # the layout replaces the centres, widths, rotations and weights
            self.base = lay['mu'].to(self.dev)
            self.A = torch.zeros_like(self.A)
            self.sig = lay['s'].to(self.dev)
            self.R = lay['R'].to(self.dev)
            self.rot = True
            phi0 = math.sqrt(2.0 / self.K) * torch.cos(self.u)              # phi(c) for d_c 0
            self.B = phi0[:, None] * lay['logw'].to(self.dev)[None, :] / (phi0 @ phi0)
            self.sigma = float(lay['params']['w_min'])
            self.groups = {'major': lay['major'].to(self.dev), 'meta': lay['meta'].to(self.dev)}
            if float(self.sig.max()) > 0.2:
                raise ValueError("hier: a basin wider than 0.2 (nearest periodic image only); lower w_min, ratio or vol")
        self.skew = float(skew)
        if self.skew != 0.0:
            if lay is None or not 0.0 < self.skew <= 1.0:
                raise ValueError(f'skew {skew}: needs a hierarchical layout (hier) and 0 < skew <= 1')
            gk = torch.Generator().manual_seed(int(seed) + 4242)
            self.skew_eps = (torch.randint(0, 2, (M, N), generator=gk) * 2 - 1).to(**dd)
            k = 1.0 / self.skew ** 2
            self._skew_lz = k - k * math.log(k) + math.lgamma(k) - math.log(self.skew)
        # images of a wrapped normal: enough that the truncation is far below float64 resolution
        n_img = int(math.ceil(8.0 * float(self.sig.max()) / 2.0)) + 1
        self.img = torch.arange(-n_img, n_img + 1, **dd) * 2.0
        # discrete conditions (module docstring): K one-hot columns first (none at K <= 1), then the d_c real ones
        self.n_disc = int(n_disc)
        if self.n_disc < 0:
            raise ValueError(f'n_disc {n_disc}: >= 0 (0 or 1 = no discrete condition)')
        self.k_cols = self.n_disc if self.n_disc > 1 else 0
        self.cond_dim = self.k_cols + self.d_c
        self.D = torch.zeros(max(self.n_disc, 1), self.M, **dd)
        self.b_k = torch.zeros(max(self.n_disc, 1), **dd)
        if self.k_cols:
            gd = torch.Generator().manual_seed(int(seed) + 4242)
            Kd = self.n_disc
            sc = math.sqrt(Kd / (Kd - 1.0))
            D = (2.0 * torch.rand(Kd, self.M, generator=gd, dtype=torch.float64) - 1.0) * float(disc_w)
            b = torch.randn(Kd, generator=gd, dtype=torch.float64) * float(disc_level)
            self.D = (D - D.mean(0, keepdim=True)).to(self.dev)
            self.b_k = ((b - b.mean()) * sc).to(self.dev)
        # ---------------------------------------------------------------- condition families (module docstring)
        self.disc_op, self.cond_in, self.n_mol, self.disc_rho = str(disc_op), str(cond_in), int(n_mol), float(disc_rho)
        Kd = self.n_disc
        if self.disc_op not in DISC_OPS:
            raise ValueError(f'disc_op {disc_op!r}: one of {DISC_OPS}')
        if self.cond_in not in COND_INS:
            raise ValueError(f'cond_in {cond_in!r}: one of {COND_INS}')
        if self.disc_op and (Kd < 2 or not self.rot):
            raise ValueError('disc_op maps conditions by torus isometries: needs n_disc >= 2 and a rotated target with '
                             'every row circular (rot 1 or hier)')
        if not 0.0 <= self.disc_rho <= 1.0:
            raise ValueError(f'disc_rho {disc_rho}: a share of the metastable basins, in [0, 1]')
        if self.disc_rho > 0 and (lay is None or Kd < 2):
            raise ValueError('disc_rho (own basins per condition) needs hier and n_disc >= 2')
        if self.cond_in != 'onehot' and not self.disc_op:
            raise ValueError("cond_in 'op' / 'both' feeds the operations: needs disc_op")
        if self.n_mol and (cc is None or Kd < 2):
            raise ValueError('n_mol (molecules x space groups) needs cc (hier, d_c >= 1) and n_disc >= 2')
        self.meta = lay['meta'].to(self.dev) if lay is not None else None
        self.cc, self.cc_width, self.cc_sep_min = None, False, None
        self.Rk = self.own = self.ucen = self.ucen0 = self.perm = self.sgn = self.t_k = self.op_vec = None
        self.groups_k = None
        if check_c is None and cc is not None:
            check_c = real_conditions(33, d_c, 0, 'grid' if d_c == 1 else 'sobol')
        if cc is not None:
            self._build_cc(dict(cc), int(seed), lay)
        if self.disc_op or self.disc_rho > 0:
            self._build_ops(int(seed))
            if self.disc_rho > 0:   # (mixed: checked at every check point's z and widths)
                zs = [(None, None)]
                if self.cc is not None:
                    q = self._cc_real(check_c.to(self.dev))
                    zs = list(zip(q['z'], q['ls']))
                self._place_own(int(seed), lay, zs)
        if self.k_cols and self.cond_in != 'onehot':   # discrete columns: [one-hot |] [vec(P_k) | t_k]
            self.k_cols = (Kd if self.cond_in == 'both' else 0) + int(self.op_vec.shape[1])
            self.cond_dim = self.k_cols + self.d_c
        if self.cc is not None:
            self._cc_guard(check_c.to(self.dev))

    # ---------------------------------------------------------------- condition families: construction
    def _build_ops(self, seed):
        """perm / sgn / t_k [K, N], Rk [K, M, N, N] (P_k R_m), op_vec [K, N^2 (+ N)] (generator seed + 6161); every
        operation the identity when disc_op is '' (own basins alone). Redraws a duplicate operation at most MAX_TRIES
        times."""
        K, N = self.n_disc, self.N
        f64 = torch.float64
        perm, sgn, tt = [torch.arange(N)], [torch.ones(N, dtype=f64)], [torch.zeros(N, dtype=f64)]
        g = torch.Generator().manual_seed(seed + 6161)
        for k in range(1, K):
            if not self.disc_op:
                perm.append(torch.arange(N)), sgn.append(torch.ones(N, dtype=f64)), tt.append(torch.zeros(N, dtype=f64))
                continue
            for _ in range(MAX_TRIES):
                p = torch.randperm(N, generator=g)
                s = 1.0 - 2.0 * torch.randint(0, 2, (N,), generator=g).to(f64)
                t = torch.randint(0, 2, (N,), generator=g).to(f64)
                if self.disc_op != 'sperm_t':
                    t = torch.zeros(N, dtype=f64)
                if not any(torch.equal(p, a) and torch.equal(s, b) and torch.equal(t, c) for a, b, c in zip(perm, sgn, tt)):
                    break
            else:
                raise ValueError(f'disc_op: no new operation for condition {k} in {MAX_TRIES} draws (N {N} has too few '
                                 f'signed permutations for n_disc {K})')
            perm.append(p), sgn.append(s), tt.append(t)
        self.perm = torch.stack(perm).to(self.dev)
        self.sgn = torch.stack(sgn).to(self.dev)
        self.t_k = torch.stack(tt).to(self.dev)
        self.Rk = torch.stack([self.R[:, self.perm[k], :] * self.sgn[k][None, :, None] for k in range(K)])
        P = torch.zeros(K, N, N, dtype=f64, device=self.dev)
        P.scatter_(2, self.perm[:, :, None], self.sgn[:, :, None])
        self.op_vec = torch.cat([P.reshape(K, N * N)] + ([self.t_k] if self.disc_op == 'sperm_t' else []), 1)

    def _map(self, v, k):
        """wrap(P_k v + t_k) on the last axis."""
        return _wrap(v[..., self.perm[k]] * self.sgn[k] + self.t_k[k])

    def _place_own(self, seed, lay, zs):
        """Own basins (generator seed + 6262): per condition k, round(disc_rho x n_meta) metastable basins replaced, each
        by its shape and weight in a new frame Q at a uniform centre u, accepted when the straight-path barrier from u to
        every other head of condition k (the non-replaced shared heads mapped by g_k, the own heads placed so far;
        layout weights) is >= b_major at every check point zs [(z [J, N], width log-scale [J])]; MAX_MAJOR_TRIES
        draws per basin, then ValueError."""
        f64, N, K, M = torch.float64, self.N, self.n_disc, self.M
        meta, lw = lay['meta'], lay['logw']
        mu0, R0, s0 = lay['mu'], lay['R'], lay['s']
        J = int(meta.max()) + 1
        n_own = int(round(self.disc_rho * J))
        if n_own == 0:
            raise ValueError(f'disc_rho {self.disc_rho}: round(disc_rho x {J} metastable basins) = 0 own basins')
        comps = [(meta == j).nonzero().flatten() for j in range(J)]
        head = [int(cm[lw[cm].argmax()]) for cm in comps]
        g = torch.Generator().manual_seed(seed + 6262)
        units = [sorted(torch.randperm(J, generator=g)[:n_own].tolist()) for _ in range(K)]
        b_major, turn = float(lay['params']['b_major']), lay['params']['turn']
        own = torch.zeros(K, M, dtype=torch.bool)
        ucen = torch.full((K, M, N), float('nan'), dtype=f64)
        Rk = self.Rk.cpu().clone()
        perm, sgn, tk = self.perm.cpu(), self.sgn.cpu(), self.t_k.cpu()
        mp = lambda v, k: _wrap(v[..., perm[k]] * sgn[k] + tk[k])
        for k in range(K):
            for j in units[k]:
                own[k, comps[j]] = True
            placed = []   # own units placed so far in condition k
            for j in units[k]:
                cm, h = comps[j], head[j]
                rel = torch.einsum('de,nd->ne', R0[h], _wrap(mu0[cm] - mu0[h]))     # R_h^T offset from the head
                hi = int((cm == h).nonzero())
                for _try in range(MAX_MAJOR_TRIES):
                    u = torch.rand(N, generator=g, dtype=f64) * 2 - 1
                    Q = _rotation(N, g, turn)
                    cand = _wrap(u[None] + rel @ Q.T)
                    ok = True
                    for z, ls in zs:
                        zc = torch.zeros(J, N, dtype=f64) if z is None else z.cpu()
                        sc = torch.ones(J, dtype=f64) if ls is None else torch.exp(ls.cpu())
                        sh = ~own[k]
                        m_sh = sh.nonzero().flatten()
                        c_sh = mp(_wrap(mu0[m_sh] + torch.einsum('mde,me->md', R0[m_sh], s0[m_sh] * zc[meta[m_sh]])), k)
                        mus, Rs, ss, ws = [c_sh], [Rk[k, m_sh]], [s0[m_sh] * sc[meta[m_sh], None]], [lw[m_sh]]
                        hd = [c_sh[(m_sh == head[jj]).nonzero().flatten()] for jj in range(J)
                              if bool(sh[head[jj]])]
                        for (cm2, Q2, cen2, h2i) in placed + [(cm, Q, cand, hi)]:
                            j2 = int(meta[cm2[0]])
                            cc_ = _wrap(cen2 + (Q2 @ (s0[cm2] * zc[j2]).T).T)
                            mus.append(cc_), Rs.append(Q2.expand(len(cm2), N, N)), ws.append(lw[cm2])
                            ss.append(s0[cm2] * sc[j2])
                            if Q2 is not Q:
                                hd.append(cc_[h2i:h2i + 1])
                            else:
                                a = cc_[h2i]
                        if not hd:   # the condition's first head when every unit is its own (disc_rho 1): no other
                            break    # head to keep apart from, so the candidate is accepted
                        E = line_energy_batch(torch.cat(mus), torch.cat(Rs), torch.cat(ss), torch.cat(ws), a,
                                              torch.cat(hd))
                        if min(line_barrier(e) for e in E) < b_major:
                            ok = False
                            break
                    if ok:
                        break
                else:
                    raise ValueError(f'disc_rho: cannot place an own basin of condition {k} behind b_major; lower '
                                     f'disc_rho')
                placed.append((cm, Q, cand, hi))
                ucen[k, cm] = cand
                Rk[k, cm] = Q
        self.own = own.to(self.dev)
        self.ucen = ucen.to(self.dev)
        self.ucen0 = torch.nan_to_num(self.ucen, nan=0.0)
        self.Rk = Rk.to(self.dev)
        self.own_units = units
        n_maj = int(lay['major'].max()) + 1
        maj = lay['major'].to(self.dev).expand(K, M).clone()
        maj[self.own] = (n_maj + self.meta.expand(K, M))[self.own]
        self.groups_k = {'major': maj, 'meta': self.meta.expand(K, M).clone()}

    def _build_cc(self, cc, seed, lay):
        """The cc fields (generator seed + 6060: every octave's W_l, u_l, then A_l per property, then the major
        position field's A_l) and structure (generator seed + 6363: sibling pairs, the gated pairs, the step set, unit
        shift directions e and weight shifts eps). Every draw happens whatever the amplitudes."""
        bad = set(cc) - set(CC_DEFAULTS)
        if bad:
            raise ValueError(f'cc: unknown keys {sorted(bad)}')
        p = {**CC_DEFAULTS, **cc}
        f64, N, dc = torch.float64, self.N, self.d_c
        meta, major = lay['meta'], lay['major']
        J = int(meta.max()) + 1
        gs = torch.Generator().manual_seed(seed + 6363)
        pairs = []
        for A in sorted(set(major.tolist())):
            ms = sorted(set(meta[major == A].tolist()))
            pm = torch.randperm(len(ms), generator=gs).tolist()
            pairs += [(ms[pm[i]], ms[pm[i + 1]]) for i in range(0, len(ms) - 1, 2)]
        pairs = [pairs[i] for i in torch.randperm(len(pairs), generator=gs).tolist()]
        n_gate, n_step = int(p['gates']), int(p['step_n'])
        if n_gate > len(pairs):
            raise ValueError(f'cc_gates {n_gate}: at most the {len(pairs)} sibling pairs')
        gated = pairs[:n_gate]
        gset = {a for pr in gated for a in pr}
        free = [j for j in torch.randperm(J, generator=gs).tolist() if j not in gset]
        if n_step > len(free):
            raise ValueError(f'cc_step_n {n_step}: at most the {len(free)} metastable basins outside the gates')
        e = torch.randn(J, N, generator=gs, dtype=f64)
        e = e / e.norm(dim=1, keepdim=True)
        eps = torch.randn(J, generator=gs, dtype=f64)
        gf = torch.Generator().manual_seed(seed + 6060)
        L, F = int(p['oct']), int(p['feat'])
        W, U = [], []
        for l in range(L):
            W.append(torch.randn(dc, F, generator=gf, dtype=f64) * (float(p['freq']) * float(p['lac']) ** l))
            U.append(torch.rand(F, generator=gf, dtype=f64) * 2 * math.pi)
        A = {}
        for name, D in (('pos', J * N), ('w', J), ('width', J), ('level', 1), ('gate', len(pairs))):
            A[name] = [torch.randn(F, D, generator=gf, dtype=f64).to(self.dev) for _ in range(L)]
        n_maj = int(major.max()) + 1
        A['pos_major'] = [torch.randn(F, n_maj * N, generator=gf, dtype=f64).to(self.dev) for _ in range(L)]
        step = free[:n_step]
        other = torch.ones(J, dtype=torch.bool)
        other[step] = False
        # per metastable basin j: its major, frame R_j and widths s_j (its components share them); w_geo
        first = torch.tensor([int((meta == j).nonzero()[0]) for j in range(J)])
        s_j = lay['s'][first]
        self.cc = dict(p=p, J=J, W=[w.to(self.dev) for w in W], U=[u.to(self.dev) for u in U], A=A, pairs=pairs,
                       gated=gated, step=step, other=other.to(self.dev), e=e.to(self.dev), eps=eps.to(self.dev),
                       n_maj=n_maj, maj_j=major[first].to(self.dev), R_j=lay['R'][first].to(self.dev),
                       s_j=s_j.to(self.dev), w_geo=float(torch.exp(torch.log(s_j).mean())))
        self.cc_width = float(p['width_amp']) != 0.0

    def _cc_field(self, feats, name, rough):
        A = self.cc['A'][name]
        w = [float(rough) ** l for l in range(len(A))]
        nrm = math.sqrt(sum(v * v for v in w))
        return sum(wl * (f @ a) for wl, f, a in zip(w, feats, A)) / nrm

    def _cc_eval(self, cr):
        """The cc properties at real points cr [n, d_c]: z [n, J, N] (whitened position offset), dlw [n, J] (log-weight
        shift: field, gates, step), ls [n, J] (log width scale), b [n] (level)."""
        q, p = self.cc, self.cc['p']
        n, J, N, F = cr.shape[0], q['J'], self.N, int(p['feat'])
        dd = dict(dtype=torch.float64, device=self.dev)
        feats = [math.sqrt(2.0 / F) * torch.cos(cr @ W + U) for W, U in zip(q['W'], q['U'])]
        z = torch.zeros(n, J, N, **dd)
        dlw = torch.zeros(n, J, **dd)
        ls = torch.zeros(n, J, **dd)
        b = torch.zeros(n, **dd)
        if float(p['pos_amp']):
            z = float(p['pos_amp']) * self._cc_field(feats, 'pos', p['pos_rough']).view(n, J, N) / math.sqrt(N)
        if float(p['pos_major_amp']):   # chart displacement d_A per major, whitened in each basin's frame
            dA = (float(p['pos_major_amp']) * q['w_geo'] / math.sqrt(N)
                  * self._cc_field(feats, 'pos_major', p['pos_major_rough']).view(n, q['n_maj'], N))
            z = z + torch.einsum('njd,jde->nje', dA[:, q['maj_j']], q['R_j']) / q['s_j'][None]
        if float(p['w_amp']):
            dlw = dlw + float(p['w_amp']) * self._cc_field(feats, 'w', p['w_rough'])
        if float(p['width_amp']):
            ls = float(p['width_amp']) * (torch.tanh(self._cc_field(feats, 'width', p['width_rough'])) - 1.0)
        if float(p['level_amp']):
            b = float(p['level_amp']) * self._cc_field(feats, 'level', p['level_rough'])[:, 0]
        off = float(p['off'])
        if q['gated']:
            Gg = self._cc_field(feats, 'gate', p['gate_rough'])
            kap, thr = float(p['gate_sharp']), float(p['gate_thr'])
            for i, (a, bb) in enumerate(q['gated']):
                dlw[:, a] = dlw[:, a] - off * (1.0 - torch.sigmoid(kap * (Gg[:, i] - thr)))
                dlw[:, bb] = dlw[:, bb] - off * (1.0 - torch.sigmoid(kap * (-Gg[:, i] - thr)))
        if q['step']:
            h = torch.sigmoid(float(p['step_sharp']) * cr[:, 0])
            for i, j in enumerate(q['step']):   # even list positions appear at c_0 > 0, odd ones vanish
                dlw[:, j] = dlw[:, j] - off * ((1.0 - h) if i % 2 == 0 else h)
            o = q['other']
            z = z + float(p['step_shift']) * h[:, None, None] * q['e'][None] * o[None, :, None]
            dlw = dlw + float(p['step_w']) * h[:, None] * q['eps'][None] * o[None]
        return {'z': z, 'dlw': dlw, 'ls': ls, 'b': b}

    def _cc_real(self, cr):
        """_cc_eval on the distinct rows of cr only (a repeated condition is computed once), then spread back."""
        cr = cr.to(torch.float64)
        if cr.shape[0] == 0:
            return self._cc_eval(cr)
        uq, inv = torch.unique(cr, dim=0, return_inverse=True)
        return {k: v[inv] for k, v in self._cc_eval(uq).items()}

    def _cc(self, c):
        return self._cc_real(c[:, self.k_cols:])

    def _cc_guard(self, pts):
        """Separation guard on cc motion: at every point of pts [n, d_c] (and every discrete condition), the straight-path
        barrier between every pair of metastable heads whose centres lie within 8 x (sum of their widest axes) is
        >= b_nest[0] (the smallest barrier the layout puts inside one basin: below it two heads have merged into one
        basin), with the layout's weights (a gate or step is a designed weight change, not a collision). Pairs farther
        apart hold each other's density below exp(-32) and are not scored. ValueError naming the pair and point; the
        minimum is self.cc_sep_min."""
        lay = self.hier
        thr = float(lay['params']['b_nest'][0])
        lw = lay['logw'].to(self.dev)
        J = self.cc['J']
        heads = torch.tensor([int((self.meta == j).nonzero().flatten()[lw[self.meta == j].argmax()]) for j in range(J)],
                             device=self.dev)
        K = max(self.n_disc, 1)
        best = (math.inf, None, None)
        for i in range(pts.shape[0]):
            cr = pts[i:i + 1].expand(K, -1)
            cv = cr if not self.k_cols else self._cond_rows(torch.arange(K, device=self.dev), cr)
            mu, s = self.mu(cv), self._sig_rows(cv).expand(K, self.M, self.N)
            Rr = self.R.expand(K, -1, -1, -1) if self.Rk is None else self.Rk
            for k in range(K):
                hm = mu[k, heads]
                d = _wrap(hm[:, None] - hm[None]).norm(dim=-1)
                reach = s[k, heads].max(-1).values
                near = torch.triu(d < 8.0 * (reach[:, None] + reach[None]), 1)
                for a in range(J):
                    bs = near[a].nonzero().flatten()
                    if not bs.numel():
                        continue
                    E = line_energy_batch(mu[k], Rr[k], s[k], lw, hm[a], hm[bs], G=401)
                    for bi, e in zip(bs.tolist(), E):
                        v = line_barrier(e)
                        if v < best[0]:
                            best = (v, (int(heads[a]), int(heads[bi])), (pts[i].tolist(), k))
        self.cc_sep_min = best[0]
        if best[0] < thr:
            raise ValueError(f'cc: heads {best[1]} at condition (c, k) {best[2]} sit behind a {best[0]:.2f} kT barrier, '
                             f'below b_nest[0] = {thr:.2f} (two basins merge); lower cc_pos_amp / cc_pos_major_amp')

    def _cond_rows(self, k, cr):
        """Condition vectors [n, cond_dim] of discrete conditions k [n] at real points cr [n, d_c]."""
        parts = []
        if self.cond_in in ('onehot', 'both'):
            parts.append(torch.nn.functional.one_hot(k, self.n_disc).to(cr.dtype))
        if self.cond_in in ('op', 'both'):
            parts.append(self.op_vec[k].to(cr.dtype))
        return torch.cat(parts + [cr], 1)

    # ---------------------------------------------------------------- condition functions
    def cond_index(self, c):
        """[n] long: each row's discrete condition k (argmax of its one-hot columns; cond_in 'op': the nearest
        operation vector); zeros without discrete conditions."""
        if not self.k_cols:
            return torch.zeros(c.shape[0], dtype=torch.long, device=c.device)
        if self.cond_in == 'op':
            w = int(self.op_vec.shape[1])
            return torch.cdist(c[:, :w].to(torch.float64), self.op_vec.to(c.device)).argmin(1)
        return c[:, :self.n_disc].argmax(1)

    def phi(self, c):
        cc = c[:, self.k_cols:] if self.k_cols else c   # the real columns only
        return math.sqrt(2.0 / self.K) * torch.cos(cc.to(torch.float64) @ self.W + self.u)

    def mu(self, c):
        """[n, M, N] mode centres: wrapped on circular rows, 0.75 tanh(.) inside the box on bounded rows (cc: the
        layout's centres moved by R_m (s_m * z_j(c))); with operations / own basins, condition k's cells."""
        z = None
        if self.cc is not None:
            z = self._cc(c)['z']
            g = self.base + torch.einsum('mde,nme->nmd', self.R, self.sig * z[:, self.meta])
        else:
            g = self.base + torch.einsum('nk,kmd->nmd', self.phi(c), self.A)
        m0 = torch.where(self.circ, _wrap(g), 0.75 * torch.tanh(g))
        return m0 if self.Rk is None else self._op_layer(m0, c, z)

    def _op_layer(self, m0, c, z):
        """Condition k's cells from the base centres m0 [n, M, N]: shared cells wrap(P_k m0 + t_k), own cells (own
        basins) wrap(u + Q (s_m * z_j(c)))."""
        k = self.cond_index(c)
        out = torch.empty_like(m0)
        for kk in torch.unique(k).tolist():
            sel = k == kk
            v = self._map(m0[sel], kk)
            if self.own is not None and bool(self.own[kk].any()):
                oc = self.ucen0[kk].expand_as(v)
                if z is not None:
                    oc = oc + torch.einsum('mde,nme->nmd', self.Rk[kk], self.sig * z[sel][:, self.meta])
                v = torch.where(self.own[kk][None, :, None], _wrap(oc), v)
            out[sel] = v
        return out

    def log_w(self, c):
        if self.cc is not None:   # the d_c 0 base weights (phi0 B, as that target computes them) + the cc shifts
            phi0 = math.sqrt(2.0 / self.K) * torch.cos(
                torch.zeros(c.shape[0], self.K, dtype=torch.float64, device=self.dev) + self.u)
            lw = phi0 @ self.B + self._cc(c)['dlw'][:, self.meta]
            if self.k_cols:
                lw = lw + self.D[self.cond_index(c)]
            return torch.log_softmax(lw, -1)
        if self.k_cols:
            return torch.log_softmax(self.phi(c) @ self.B + self.D[self.cond_index(c)], -1)
        return torch.log_softmax(self.phi(c) @ self.B, -1)

    def level(self, c):
        if self.cc is not None:
            b = self._cc(c)['b']
            return b + self.b_k[self.cond_index(c)] if self.k_cols else b
        if self.k_cols:
            return self.phi(c) @ self.L + self.b_k[self.cond_index(c)]
        return self.phi(c) @ self.L

    def sample_conditions(self, n, seed, draw='uniform'):
        """[n, cond_dim] conditions: the real part from real_conditions(draw) (default uniform on [-1, 1]^{d_c}); with
        discrete conditions row i is condition i % K (its discrete columns, cond_in) in front of its c (so n = K lists
        each condition once). Mixed (n_mol): n / K real points, each repeated for the K conditions (row r = point r // K
        under condition r % K)."""
        if self.n_mol:
            if n % self.n_disc:
                raise ValueError(f'mixed conditions: n {n} must be a multiple of n_disc {self.n_disc}')
            cr = real_conditions(n // self.n_disc, self.d_c, seed, draw).repeat_interleave(self.n_disc, 0)
        else:
            cr = real_conditions(n, self.d_c, seed, draw)
        cr = cr.to(self.dev)
        if not self.k_cols:
            return cr
        return self._cond_rows(torch.arange(n, device=self.dev) % self.n_disc, cr)

    # ---------------------------------------------------------------- densities
    def _log_box_mass(self, mu):
        """[n, M] log of each mode's mass inside the box (sum over bounded rows; circular rows give 0)."""
        s = self.sig
        m = torch.special.ndtr((1 - mu) / s) - torch.special.ndtr((-1 - mu) / s)
        return torch.where(self.circ, torch.zeros_like(m), torch.log(m)).sum(-1)

    def _sig_rows(self, c):
        """Per-row widths [n, M, N] when the cc widths vary with c; else the fixed widths [M, N]."""
        if not self.cc_width:
            return self.sig
        return self.sig[None] * torch.exp(self._cc(c)['ls'][:, self.meta])[..., None]

    def R_of(self, c, modes):
        """[n, N, N] the basin frame of modes [n] at conditions c [n] (operations / own basins: condition k's)."""
        if self.Rk is None:
            return self.R[modes]
        if c is None:
            raise ValueError("the basin frames depend on the condition (disc_op / disc_rho): pass each row's condition")
        return self.Rk[self.cond_index(c), modes]

    def _log_comp(self, x, mu, c=None):
        """[n, M] log prod_d n_d(x_d; mu_md, sigma) (the per-mode density on the chart, not renormalised). c: the rows'
        conditions (needed when the frames or widths depend on it)."""
        if self.cc_width and c is None:
            raise ValueError('the basin widths depend on the condition (cc_width_amp): pass each row\'s condition')
        s = self._sig_rows(c)                                               # [M, N] (or [n, M, N])
        d = x.to(torch.float64)[:, None, :] - mu                           # [n, M, N]
        if self.rot:   # basin frame y = R_m^T wrap(d), nearest image
            if self.Rk is None:
                y = torch.einsum('nmd,mde->nme', _wrap(d), self.R)
            else:   # condition k's frames, one condition at a time
                if c is None:
                    raise ValueError('the basin frames depend on the condition: pass each row\'s condition')
                k = self.cond_index(c)
                dw = _wrap(d)
                y = torch.empty_like(dw)
                for kk in torch.unique(k).tolist():
                    sel = k == kk
                    y[sel] = torch.einsum('nmd,mde->nme', dw[sel], self.Rk[kk])
            if self.skew:
                v = (self.skew * self.skew_eps * y / s).clamp(max=600.0)
                return (-(torch.exp(v) - 1.0 - v) / self.skew ** 2 - torch.log(s) - self._skew_lz).sum(-1)
            return (-0.5 * (y / s) ** 2 - torch.log(s) - 0.5 * _LOG2PI).sum(-1)
        lin = -0.5 * (d / s) ** 2 - torch.log(s) - 0.5 * _LOG2PI
        dw = _wrap(d)[..., None] + self.img                                 # [n, M, N, images]
        circ = torch.logsumexp(-0.5 * (dw / s[..., None]) ** 2, -1) - torch.log(s) - 0.5 * _LOG2PI
        return torch.where(self.circ, circ, lin).sum(-1)

    def _chunk_rows(self, n, elems=None):
        """Rows per chunk so the [rows, M, N] intermediates stay under `elems` (CHUNK_ELEMS); n itself (no chunking)
        when they fit, so every target that fitted before computes exactly as before."""
        k = max(1, (elems or CHUNK_ELEMS) // (int(self.sig.shape[0]) * int(self.N)))
        return n if n <= k else k

    def log_r(self, x, c):
        """[n] log R(x | c) (rows in chunks when n x M x N is large: row-wise, so the values do not change)."""
        k = self._chunk_rows(x.shape[0], DENSITY_CHUNK_ELEMS)   # row-wise: any chunking gives the same values
        if k < x.shape[0]:
            return torch.cat([self.log_r(x[i:i + k], c[i:i + k]) for i in range(0, x.shape[0], k)])
        return self.level(c) + torch.logsumexp(self.log_w(c) + self._log_comp(x, self.mu(c), c), -1)

    def log_z(self, c):
        """[n] exact log Z(c)."""
        return self.level(c) + torch.logsumexp(self.log_w(c) + self._log_box_mass(self.mu(c)), -1)

    def mode_mass(self, c):
        """[n, M] each mode's mass under p(. | c)."""
        return torch.softmax(self.log_w(c) + self._log_box_mass(self.mu(c)), -1)

    def resp(self, x, c):
        """[n, M] each mode's responsibility for x (p(m | x, c)): the soft assignment mode masses are read with."""
        k = self._chunk_rows(x.shape[0], DENSITY_CHUNK_ELEMS)   # row-wise: any chunking gives the same values
        if k < x.shape[0]:
            return torch.cat([self.resp(x[i:i + k], c[i:i + k]) for i in range(0, x.shape[0], k)])
        return torch.softmax(self.log_w(c) + self._log_comp(x, self.mu(c), c), -1)

    @torch.no_grad()
    def sample(self, c, gen=None, modes=None):
        """One exact draw per row of c: (x [n, N], mode index [n]). modes [n] (long): draw row i from mode modes[i]
        (exact within the mode, i.e. the target restricted to that mode) instead of picking the mode by its mass."""
        n = c.shape[0]
        k = self._chunk_rows(n)
        if k < n:   # large n x M x N (e.g. 288 components x 32k draws): exact draws chunk by chunk (other RNG order)
            out = [self.sample(c[i:i + k], gen=gen, modes=None if modes is None else modes[i:i + k])
                   for i in range(0, n, k)]
            return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])
        mu = self.mu(c)
        m = torch.multinomial(self.mode_mass(c), 1, generator=gen).squeeze(-1) if modes is None else modes
        mu = mu[torch.arange(n, device=self.dev), m]                       # [n, N]
        s = self._sig_rows(c)[torch.arange(n, device=self.dev), m] if self.cc_width else self.sig[m]   # [n, N]
        z = torch.randn(n, self.N, dtype=torch.float64, generator=gen, device=self.dev)
        lo, hi = torch.special.ndtr((-1 - mu) / s), torch.special.ndtr((1 - mu) / s)
        uu = lo + (hi - lo) * torch.rand(n, self.N, dtype=torch.float64, generator=gen, device=self.dev)
        box = (mu + s * torch.special.ndtri(uu.clamp(1e-300, 1 - 1e-16))).clamp(-1.0, 1.0)
        if self.rot:
            if self.skew:   # log-gamma per axis: u = e ln(t / k) / a, t ~ Gamma(k, 1)
                k = 1.0 / self.skew ** 2
                z = self.skew_eps[m] * torch.log(_gamma_draw((n, self.N), k, gen, self.dev) / k) / self.skew
            return _wrap(mu + torch.einsum('nde,ne->nd', self.R_of(c, m), s * z)), m
        x = torch.where(self.circ, _wrap(mu + s * z), box)
        return x, m

    def sig_of(self, modes, c=None):
        """[n, N] the per-row widths of modes [n] (at conditions c [n]: required when the cc widths vary)."""
        if self.cc_width:
            if c is None:
                raise ValueError("the basin widths depend on the condition (cc_width_amp): pass each row's condition")
            return self._sig_rows(c)[torch.arange(modes.shape[0], device=self.dev), modes]
        return self.sig[modes]

    def kick(self, x, scale, gen=None):
        """x plus N(0, scale^2) per row: wrapped on circular rows, reflected at the walls on bounded rows."""
        return self.fold(x + scale * torch.randn(x.shape, dtype=x.dtype, generator=gen, device=x.device))

    def kick_radius(self, x, radius, gen=None):
        """x moved by radius [n] along a uniform random direction in R^N, then folded onto the chart like kick()."""
        d = torch.randn(x.shape, dtype=x.dtype, generator=gen, device=x.device)
        d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return self.fold(x + radius.to(x.dtype)[:, None] * d)

    def fold(self, y):
        """Points off the chart folded back onto it: wrapped on circular rows, reflected at the walls on bounded rows."""
        t = torch.remainder(y + 1.0, 4.0)                                    # reflection = a fold of period 4
        refl = torch.where(t > 2.0, 4.0 - t, t) - 1.0
        return torch.where(self.circ, _wrap(y), refl.clamp(-1.0, 1.0))

    def offsets(self, x, c, modes):
        """[n, N] x minus the centre of mode modes[i] of condition c[i], per row (wrapped on circular rows); with rot,
        in the basin's own frame (R_m^T d)."""
        mu = self.mu(c)[torch.arange(x.shape[0], device=self.dev), modes]
        d = x.to(torch.float64) - mu
        if self.rot:   # the basin's own frame
            return torch.einsum('nd,nde->ne', _wrap(d), self.R_of(c, modes))
        return torch.where(self.circ, _wrap(d), d)
