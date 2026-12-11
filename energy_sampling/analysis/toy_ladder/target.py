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
draws go through log_w / level, so they stay exact per condition."""
import math

import torch

_LOG2PI = math.log(2.0 * math.pi)


def _wrap(u):
    return u - 2.0 * torch.round(u / 2.0)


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
    t = torch.linspace(0.0, 1.0, G, dtype=torch.float64)
    x = a + t[:, None] * _wrap(b - a)
    d = _wrap(x[:, None, :] - mu[None])                                     # [G, J, N]
    y = torch.einsum('gjd,jde->gje', d, R) / s[None]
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
                 n_disc=0, disc_w=0.0, disc_level=0.0):
        kinds = kinds * N if len(kinds) == 1 else kinds
        lay = None
        if hier is not None:   # a rugged hierarchical landscape (hier_layout); unconditional, every row circular
            if d_c != 0 or set(kinds) != {'c'} or aniso != 1.0 or rot:
                raise ValueError("hier needs d_c 0, every row circular (kinds 'c' * N), aniso 1 and rot 0 (it sets "
                                 "its own shapes and rotations)")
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
        self.W = rn(d_c, n_feat) * float(smooth)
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

    # ---------------------------------------------------------------- condition functions
    def cond_index(self, c):
        """[n] long: each row's discrete condition k (argmax of its one-hot columns); zeros without discrete
        conditions."""
        if not self.k_cols:
            return torch.zeros(c.shape[0], dtype=torch.long, device=c.device)
        return c[:, :self.k_cols].argmax(1)

    def phi(self, c):
        cc = c[:, self.k_cols:] if self.k_cols else c   # the real columns only
        return math.sqrt(2.0 / self.K) * torch.cos(cc.to(torch.float64) @ self.W + self.u)

    def mu(self, c):
        """[n, M, N] mode centres: wrapped on circular rows, 0.75 tanh(.) inside the box on bounded rows."""
        g = self.base + torch.einsum('nk,kmd->nmd', self.phi(c), self.A)
        return torch.where(self.circ, _wrap(g), 0.75 * torch.tanh(g))

    def log_w(self, c):
        if self.k_cols:
            return torch.log_softmax(self.phi(c) @ self.B + self.D[self.cond_index(c)], -1)
        return torch.log_softmax(self.phi(c) @ self.B, -1)

    def level(self, c):
        if self.k_cols:
            return self.phi(c) @ self.L + self.b_k[self.cond_index(c)]
        return self.phi(c) @ self.L

    def sample_conditions(self, n, seed):
        """[n, cond_dim] conditions: c uniform on [-1, 1]^{d_c}; with discrete conditions row i is condition i % K
        (one-hot) in front of its c (so n = K lists each condition once)."""
        g = torch.Generator().manual_seed(int(seed))
        cr = (torch.rand(n, self.d_c, generator=g, dtype=torch.float64) * 2 - 1).to(self.dev)
        if not self.k_cols:
            return cr
        oh = torch.nn.functional.one_hot(torch.arange(n, device=self.dev) % self.n_disc, self.n_disc).to(cr.dtype)
        return torch.cat([oh, cr], 1)

    # ---------------------------------------------------------------- densities
    def _log_box_mass(self, mu):
        """[n, M] log of each mode's mass inside the box (sum over bounded rows; circular rows give 0)."""
        s = self.sig
        m = torch.special.ndtr((1 - mu) / s) - torch.special.ndtr((-1 - mu) / s)
        return torch.where(self.circ, torch.zeros_like(m), torch.log(m)).sum(-1)

    def _log_comp(self, x, mu):
        """[n, M] log prod_d n_d(x_d; mu_md, sigma) (the per-mode density on the chart, not renormalised)."""
        s = self.sig                                                        # [M, N]
        d = x.to(torch.float64)[:, None, :] - mu                           # [n, M, N]
        if self.rot:   # basin frame y = R_m^T wrap(d), nearest image
            y = torch.einsum('nmd,mde->nme', _wrap(d), self.R)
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
        return self.level(c) + torch.logsumexp(self.log_w(c) + self._log_comp(x, self.mu(c)), -1)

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
        return torch.softmax(self.log_w(c) + self._log_comp(x, self.mu(c)), -1)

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
        s = self.sig[m]                                                     # [n, N]
        z = torch.randn(n, self.N, dtype=torch.float64, generator=gen, device=self.dev)
        lo, hi = torch.special.ndtr((-1 - mu) / s), torch.special.ndtr((1 - mu) / s)
        uu = lo + (hi - lo) * torch.rand(n, self.N, dtype=torch.float64, generator=gen, device=self.dev)
        box = (mu + s * torch.special.ndtri(uu.clamp(1e-300, 1 - 1e-16))).clamp(-1.0, 1.0)
        if self.rot:
            return _wrap(mu + torch.einsum('nde,ne->nd', self.R[m], s * z)), m
        x = torch.where(self.circ, _wrap(mu + s * z), box)
        return x, m

    def sig_of(self, modes):
        """[n, N] the per-row widths of modes [n]."""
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
            return torch.einsum('nd,nde->ne', _wrap(d), self.R[modes])
        return torch.where(self.circ, _wrap(d), d)
