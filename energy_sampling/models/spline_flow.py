"""The exact-density spline flows over the crystal latent: the unconditional LatentFlow and the conditional
ConditionalLatentFlow (an autoregressive rational-quadratic spline per block, a masked-MLP or causal-transformer
conditioner, an optional atom-token molecule encoder, and the level head log Z(c)), with their block inverses.

Moved verbatim from inn_modeller.py (2026-10-27) so a policy class in models/ can build them without importing the
INN trainer; inn_modeller.py re-imports every name. Wiki: ar-spline-flow.md."""
import contextlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from energies.ar_transformer import NORMS, CausalTransformerConditioner
from energies.prior_flow import (_Block, _Flow, _MADE, _rq_spline, _wrap, invert_block, rq_spline_inverse,
                                  takes_row_features)


def quat_to_rotmat(q):
    """Unit quaternions [..., 4] (w, x, y, z) -> rotation matrices [..., 3, 3]."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1
                       ).reshape(q.shape[:-1] + (3, 3))


class _RowNormCap(torch.autograd.Function):
    """Identity forward; backward scales each row's incoming gradient [n, d] to at most cap x the median row norm over
    the rows whose gradient is not zero, and writes base_top_share / base_capped_frac into stats (a dict, or None)."""

    @staticmethod
    def forward(ctx, t, cap, stats):
        ctx.cap, ctx.stats = cap, stats
        return t.view_as(t)

    @staticmethod
    def backward(ctx, grad):
        n = grad.norm(dim=-1)
        on = n > 0
        if not bool(on.any()):
            return grad, None, None
        scale = torch.where(on, torch.clamp(ctx.cap * n[on].median() / n.clamp_min(1e-30), max=1.0),
                            torch.ones_like(n))
        if ctx.stats is not None:
            sq = n[on].double() ** 2
            ctx.stats['base_top_share'] = float(sq.max() / sq.sum())
            ctx.stats['base_capped_frac'] = float((scale[on] < 1.0).double().mean())
        return grad * scale.unsqueeze(-1), None, None


def _pin(x, live):
    """x with the rows live marks False (pad slots of a mixed-group FD state, energies/fd_coordinates.py::
    FDSlotLayout) set to 0; live None: x."""
    return x if live is None else torch.where(live, x, torch.zeros_like(x))


@torch.no_grad()
def invert_block_cached(blk, y, ctx=None, extra_of=None, extra_step=None, live=None):
    """invert_block for a block whose conditioner is a CausalTransformerConditioner: the conditioner decodes one row
    per step through its key/value cache (CausalTransformerConditioner.decode) instead of running d full passes, and
    each step inverts that row's spline at y. Same arithmetic per row as invert_block, so the same x to rounding; with
    the layers in bf16 the decode's one-token path and forward's full pass round differently, and a trained map's
    conditioning amplifies that (--tf_fp32 runs them in the input's precision).
    ctx: a _ContextBlock's context, as its forward takes it (_ContextFlow.context_input's first output).
    extra_of: for a conditioner with per-row features, a function of the block's rows x [b, d] filled so far (zero
    beyond) returning those features (_ContextFlow.row_extra).
    extra_step: in place of extra_of, a function returning a stepper whose row(x, i) gives row i's features [b, k]
    from the rows fixed so far (models/fd_row_describer.py::RowStepper): one row's work per decode step instead of
    every row's.
    live: [b, d] bool, False on a row's pad slots, which are pinned at 0 as each is solved (None: none)."""
    b = y.shape[0]
    x = torch.zeros_like(y)
    bnd = blk.is_bounded if getattr(blk, 'has_bounded', False) else None
    mh = getattr(blk, 'min_height', None)
    td = getattr(blk, 'tied', False)
    nb = blk.n_bins

    def solve_row(i, p):
        shift, sp = p[:, -1:], p[:, :3 * nb].view(b, 1, 3, nb)
        sl = slice(i, i + 1)
        mhi = mh[sl] if mh is not None else None
        if bnd is None:
            z = rq_spline_inverse(y[:, sl], sp, blk.bound[sl], blk.is_wrap[sl], min_height=mhi, tied=td)
        else:
            z = rq_spline_inverse(y[:, sl], sp, blk.bound[sl], blk.is_wrap[sl], bnd[sl], shift, mhi, td)
            shift = torch.where(bnd[sl], torch.zeros_like(shift), shift)
        x[:, sl] = _pin(torch.where(blk.is_wrap[sl], _wrap(z - shift), z - shift),
                        None if live is None else live[:, sl])

    row_of = None
    if extra_step is not None:
        st = extra_step()
        row_of = lambda i: st.row(x, i)                                    # noqa: E731
    elif extra_of is not None:
        row_of = lambda i: extra_of(x)[:, i]                               # noqa: E731
    blk.made.decode(lambda: blk._feats(x), solve_row, b, y.dtype, ctx, extra_of=row_of)
    return x


def invert_differentiable(blk, y, ctx=None, extra_of=None, live=None):
    """A block's inverse at y with the autograd graph kept (prior_flow.invert_block and
    _ContextBlock.invert run without one). After blk.d passes the result is the exact
    preimage for any parameter value, so the graph through the passes carries its exact
    derivative. live: [b, d] bool, pad slots (False) pinned at 0 on every pass (None: none)."""
    x = torch.zeros_like(y)
    bnd = blk.is_bounded if getattr(blk, 'has_bounded', False) else None
    mh = getattr(blk, 'min_height', None)
    td = getattr(blk, 'tied', False)
    for _ in range(blk.d):
        if ctx is None:
            p = (blk.made(blk._feats(x)) if extra_of is None else blk.made(blk._feats(x), None, extra_of(x))
                 ).view(y.shape[0], blk.d, blk.n_params)
            shift, sp = p[..., -1], p[..., :3 * blk.n_bins].view(y.shape[0], blk.d, 3, blk.n_bins)
        else:
            shift, sp = blk.spline_params(x, ctx, None if extra_of is None else extra_of(x))
        if bnd is None:
            z = rq_spline_inverse(y, sp, blk.bound, blk.is_wrap, min_height=mh, tied=td)
        else:
            z = rq_spline_inverse(y, sp, blk.bound, blk.is_wrap, bnd, shift, mh, td)
            shift = torch.where(bnd, torch.zeros_like(shift), shift)
        x = _pin(torch.where(blk.is_wrap, _wrap(z - shift), z - shift), live)
    return x


# ---------------------------------------------------------------- mixture-CDF layer on the wrapped rows
_MIX_EPS = 1e-6               # weight of a uniform component: keeps the map invertible and its log-det bounded
_MIX_S = (0.002, 0.5)         # component scale range on the [-1, 1) circle


def _mix_parts(mp, k):
    """Mixture parameters from raw head outputs [.., 3k]: log weights, centres on [-1, 1), scales."""
    logw = torch.log_softmax(mp[..., :k], dim=-1)
    off = -1.0 + (2.0 * torch.arange(k, device=mp.device, dtype=mp.dtype) + 1.0) / k   # evenly spaced at init
    c = _wrap(mp[..., k:2 * k] + off)
    s = _MIX_S[0] + (_MIX_S[1] - _MIX_S[0]) * torch.sigmoid(mp[..., 2 * k:3 * k])
    return logw, c, s


def _mix_cdf(z, mp, k):
    """u = 2 G(z) - 1 and log du/dz, for G the CDF on [-1, 1) of a mixture of k wrapped logistics (five periodic
    images each) plus a uniform component of weight _MIX_EPS. z, u: [.., d]; mp: [.., d, 3k]. The density of the
    mixture on [-1, 1) is dG/dz, so du/dz = 2 dG/dz."""
    logw, c, s = _mix_parts(mp, k)
    zz = z.unsqueeze(-1)
    cdf = torch.zeros_like(c)
    tot = torch.zeros_like(c)
    lpdf = []
    for n in (-4.0, -2.0, 0.0, 2.0, 4.0):   # five images: the density is periodic to < 1e-6 nats at scale 0.5
        a, lo, hi = (zz - c + n) / s, (-1.0 - c + n) / s, (1.0 - c + n) / s
        cdf = cdf + torch.sigmoid(a) - torch.sigmoid(lo)
        tot = tot + torch.sigmoid(hi) - torch.sigmoid(lo)
        lpdf.append(F.logsigmoid(a) + F.logsigmoid(-a) - torch.log(s))
    cdf = cdf / tot
    lpdf = torch.logsumexp(torch.stack(lpdf, -1), -1) - torch.log(tot)          # [.., d, k] component log densities
    g = (1.0 - _MIX_EPS) * (torch.exp(logw) * cdf).sum(-1) + _MIX_EPS * 0.5 * (z + 1.0)
    log_dens = torch.logaddexp(math.log(1.0 - _MIX_EPS) + torch.logsumexp(logw + lpdf, -1),
                               torch.full_like(z, math.log(_MIX_EPS * 0.5)))
    return (2.0 * g - 1.0).clamp(-1.0, 1.0), log_dens + math.log(2.0)


def _mix_inverse(u, mp, k, iters=40):
    """z with _mix_cdf(z) = u, by bisection on [-1, 1] (G is monotone)."""
    lo, hi = torch.full_like(u, -1.0), torch.full_like(u, 1.0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        below = _mix_cdf(mid, mp, k)[0] < u
        lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
    return 0.5 * (lo + hi)


class _MixBlock(_Block):
    """_Block with a mixture-CDF layer on its wrapped rows before the spline (data side): x -> rotate -> u = G(z) ->
    spline -> y. The conditioner's head carries 3k extra outputs per row (weights, centres, scales). The density in a
    gap between components falls like the logistic tail, with no learned bin height needed to empty it."""

    def __init__(self, order, wrap_mask, n_bins, hidden, bound, bounded_mask=None, mix_k=8):
        super().__init__(order, wrap_mask, n_bins, hidden, bound, bounded_mask)
        if self.has_bounded:
            raise NotImplementedError("--mix_k with --bounded_rows")
        self.mix_k = int(mix_k)
        self.n_out = self.n_params + 3 * self.mix_k

    def widen_head(self):
        """Give the transformer conditioner's head the 3k mixture outputs per row (zero weights, zero bias)."""
        m = self.made
        old = m.head
        new = nn.Linear(old.in_features, self.n_out).to(old.weight.device, old.weight.dtype)
        with torch.no_grad():
            new.weight.zero_()
            new.bias.zero_()
            new.bias[:self.n_params] = old.bias
        m.head, m.n_params = new, self.n_out

    def _split(self, p):
        b = p.shape[0]
        p = p.view(b, self.d, self.n_out)
        shift = p[..., self.n_params - 1]
        sp = p[..., :3 * self.n_bins].view(b, self.d, 3, self.n_bins)
        return shift, sp, p[..., self.n_params:]

    def forward_per_dim(self, x):
        shift, sp, mp = self._split(self.made(self._feats(x)))
        z = torch.where(self.is_wrap, _wrap(x + shift), x + shift)
        u, ldm = _mix_cdf(z, mp, self.mix_k)
        u = torch.where(self.is_wrap, u, z)
        ldm = torch.where(self.is_wrap, ldm, torch.zeros_like(ldm))
        y, ld = _rq_spline(u, sp, self.bound, self.is_wrap, min_height=self.min_height)
        return y, ld + ldm

    def forward(self, x):
        y, ld = self.forward_per_dim(x)
        return y, ld.sum(-1)

    def invert(self, y, d):
        x = torch.zeros_like(y)
        for _ in range(d):
            shift, sp, mp = self._split(self.made(self._feats(x)))
            u = rq_spline_inverse(y, sp, self.bound, self.is_wrap, min_height=self.min_height)
            z = torch.where(self.is_wrap, _mix_inverse(u, mp, self.mix_k), u)
            x = torch.where(self.is_wrap, _wrap(z - shift), z - shift)
        return x


def parse_block_orders(block_orders, live, n_blocks):
    """One order per block (positions among the live rows) from --block_orders / nf block_orders entries: 'id' (the
    live rows in stored order), 'rev', or '.'-separated latent row indices listing every live row exactly once."""
    d = len(live)
    if len(block_orders) != n_blocks:
        raise ValueError(f"--block_orders needs {n_blocks} entries, got {block_orders}")
    orders = []
    for o in block_orders:
        if o in ('id', 'rev'):
            orders.append(list(range(d)) if o == 'id' else list(range(d))[::-1])
            continue
        rows = [int(r) for r in o.split('.')]
        if sorted(rows) != sorted(live):
            raise ValueError(f"--block_orders entry {o!r} must list each live row {live} exactly once")
        orders.append([live.index(r) for r in rows])
    return orders


def typed_blocks(orders, d):
    """Typed rows: the blocks that read per-row features, those in the chart's own order (the identity). Each reads
    the features of its own input rows, which are functions of the rows before each row in that order, so the block
    stays triangular; a block in another order would read rows it has not fixed yet. None in that order: refused."""
    typed = [o == list(range(d)) for o in orders]
    if not any(typed):
        raise NotImplementedError("typed rows need at least one block in the chart's own order (block_orders 'id')")
    return typed


class LatentFlow(nn.Module):
    """q(x) over the full latent: a spline flow on the live rows, dead rows pinned at 0."""

    def __init__(self, dim, wrap_mask, dead_rows, n_blocks, n_bins, hidden, bound, seed, transformer=None,
                 block_orders=None, half_rows=(), bounded_rows=(), mix_k=0, describer=None, mlp_ratio=4):
        super().__init__()
        self.mix_k = int(mix_k)
        dead = {int(d) for d in dead_rows}
        live = [i for i in range(dim) if i not in dead]
        # bounded rows: linear latent rows modelled on the closed interval [-1, 1] (a spline with no tails and a
        # uniform base), so q has no mass outside the latent box on them
        self.bounded_rows = [int(r) for r in bounded_rows]
        if any(r not in live or wrap_mask[r] for r in self.bounded_rows):
            raise ValueError(f"--bounded_rows {self.bounded_rows}: each must be a live linear (unwrapped) row")
        live_bnd = [i in self.bounded_rows for i in live]
        # rows whose distribution repeats every half period (x and x + 1 are images of one crystal): the
        # flow models the folded row stretched back onto the full circle, u = 2 (((x + 1) mod 1) - 1) + 1,
        # and a draw picks one of the two images uniformly. Two images at half the measure each leave the
        # density unchanged, q(x) = q_flow(u), so log_prob needs no correction term.
        self.half_rows = [int(r) for r in half_rows]
        if any(r not in live or not wrap_mask[r] for r in self.half_rows):
            raise ValueError(f"--fold_half_rows {self.half_rows}: each must be a live wrapped row")
        self.dim = dim
        self.register_buffer('live_idx', torch.tensor(live, dtype=torch.long))
        live_wrap = [bool(wrap_mask[i]) for i in live]
        self.flow = _Flow(live_wrap, n_blocks=n_blocks, n_bins=n_bins, hidden=tuple(hidden), bound=bound, seed=seed,
                          bounded_mask=live_bnd)
        if block_orders is not None:  # one order per block, replacing _Flow's alternation
            self.flow.orders = parse_block_orders(block_orders, live, n_blocks)
            self.flow.blocks = nn.ModuleList(
                (_MixBlock(o, live_wrap, n_bins, tuple(hidden), bound, live_bnd, self.mix_k) if self.mix_k
                 else _Block(o, live_wrap, n_bins, tuple(hidden), bound, live_bnd)) for o in self.flow.orders)
        elif self.mix_k:
            raise NotImplementedError("--mix_k needs --block_orders")
        # describer: typed rows, as ConditionalLatentFlow's (models/fd_row_describer.py): every block in the chart's
        # own order reads the features of its own input rows (typed_blocks), the others are plain. Every row bounded
        # or a circle, so no row is standardised and each block's input is a point of the chart. The molecule radius
        # is per row (set_row_radius)
        self.describer = describer
        typed = {}
        is_typed = [False] * len(self.flow.orders)
        if describer is not None:
            from models.fd_row_describer import FD_TYPES
            if (transformer is None or describer.dim != len(live) or self.half_rows or self.mix_k
                    or not all(self.flow.unit_base.tolist())):
                raise NotImplementedError("typed rows need the transformer conditioner, no folded or mixture rows, "
                                          "and every row bounded or a circle on the describer's chart")
            is_typed = typed_blocks(self.flow.orders, len(live))
            typed = dict(row_types=describer.types, n_types=len(FD_TYPES), extra_dim=describer.k)
        self.register_buffer('row_radius', None, persistent=False)
        if transformer is not None:  # (width, layers, heads): each block's MADE replaced by a causal transformer
            for blk, order, t in zip(self.flow.blocks, self.flow.orders, is_typed):
                blk.made = CausalTransformerConditioner(order, blk.feat_dim.tolist(), n_bins, *transformer,
                                                        mlp_ratio=mlp_ratio, **(typed if t else {}))
                if isinstance(blk, _MixBlock):
                    blk.widen_head()
        elif self.mix_k:
            raise NotImplementedError("--mix_k needs --conditioner transformer")

    def set_bf16(self, on: bool):
        """The transformer conditioners' layers in bf16 (the default) or in the input's precision."""
        for blk in self.flow.blocks:
            if isinstance(blk.made, CausalTransformerConditioner):
                blk.made.bf16 = bool(on)

    def set_row_radius(self, radius, mol=None):
        """Typed rows: the molecule radius per row [n] (Angstrom) of the next call, and with prefix features its
        molecule inputs [n, 3] (models/fd_row_describer.py::mol_inputs)."""
        self.row_radius, self.row_volume = radius, mol

    def row_extra(self, z):
        """Typed rows: the describer's per-row features [b, d, k] of the block's rows z [b, d]; None without one."""
        if self.describer is None:
            return None
        r = self.row_radius
        if r is None or r.shape[0] != z.shape[0]:
            raise RuntimeError(f"typed rows need one molecule radius per row (set_row_radius): "
                               f"{None if r is None else r.shape[0]} for {z.shape[0]} rows")
        return self.describer(z, r, self.row_volume)

    def row_extra_step(self):
        """Typed rows: a stepper giving one row's features at a time (invert_block_cached's extra_step)."""
        return self.describer.stepper(self.row_radius, self.row_volume, None, self.flow.mu.device)

    def _fold(self, x):
        if not self.half_rows:
            return x
        x = x.clone()
        x[:, self.half_rows] = 2.0 * (torch.remainder(x[:, self.half_rows] + 1.0, 1.0) - 1.0) + 1.0
        return x

    def _unfold(self, x):
        if not self.half_rows:
            return x
        x = x.clone()
        image = torch.randint(0, 2, (x.shape[0], len(self.half_rows)), device=x.device).to(x.dtype)
        x[:, self.half_rows] = (x[:, self.half_rows] - 1.0) / 2.0 + image
        return x

    def to_base(self, x, c=None):
        """The base-space point of x, and log|det| of the map that takes it there."""
        f = self.flow
        x = self._fold(x)[:, self.live_idx]
        z = torch.where(f.is_wrap, _wrap(x), (x - f.mu) / f.sd)
        ld = x.new_zeros(x.shape[0]) - torch.log(f.sd[~f.is_wrap]).sum()
        for blk in f.blocks:   # typed rows: a typed block reads the features of its own input
            z, l = blk(z, self.row_extra(z)) if takes_row_features(blk) else blk(z)
            ld = ld + l
        return z, ld

    def log_prob(self, x, c=None):
        f = self.flow
        xl = self._fold(x)[:, self.live_idx]
        return f.log_prob(xl, None if self.describer is None else self.row_extra)

    @torch.no_grad()
    def sample(self, n, c=None, return_base: bool = False):
        f = self.flow
        dev, dtype = f.mu.device, f.mu.dtype
        z0 = torch.where(f.unit_base, 2.0 * torch.rand(n, f.d, device=dev, dtype=dtype) - 1.0,
                         torch.randn(n, f.d, device=dev, dtype=dtype))
        z = z0
        for blk in reversed(list(f.blocks)):
            if isinstance(blk, _MixBlock):
                z = blk.invert(z, f.d)
            elif isinstance(blk.made, CausalTransformerConditioner):
                z = invert_block_cached(blk, z, None,
                                        extra_step=self.row_extra_step if takes_row_features(blk) else None)
            else:
                z = invert_block(blk, z, f.d)
        x = torch.zeros(n, self.dim, device=dev, dtype=dtype)
        x[:, self.live_idx] = torch.where(f.is_wrap, _wrap(z), z * f.sd + f.mu)
        x = self._unfold(x)
        return (x, z0) if return_base else x

    def rsample(self, z0, c=None):
        """The draw sample() makes from base points z0, differentiable in the parameters."""
        if self.half_rows:
            raise NotImplementedError("rsample with --fold_half_rows: the image choice is not part of z0")
        if self.mix_k:
            raise NotImplementedError("rsample with --mix_k: the mixture inverse is a bisection")
        f = self.flow
        z = z0
        for blk in reversed(list(f.blocks)):
            z = invert_differentiable(blk, z, None, self.row_extra if takes_row_features(blk) else None)
        x = torch.zeros(z0.shape[0], self.dim, device=z0.device, dtype=z0.dtype)
        x[:, self.live_idx] = torch.where(f.is_wrap, _wrap(z), z * f.sd + f.mu)
        return x


class _ContextMADE(_MADE):
    """_MADE whose first hidden layer and whose output also read a context vector, unmasked."""

    def __init__(self, order, wrap_mask, hidden, n_bins, context_dim):
        super().__init__(order, wrap_mask, hidden, n_bins)
        self.ctx_hidden = nn.Linear(context_dim, hidden[0], bias=False)
        self.ctx_out = nn.Linear(context_dim, self.net[-1].out_features, bias=False)
        nn.init.zeros_(self.ctx_out.weight)  # with the zero head, each block is still the identity at step 0

    def forward(self, feats, ctx):
        h = self.net[0](feats) + self.ctx_hidden(ctx)
        for layer in self.net[1:]:
            h = layer(h)
        return h + self.ctx_out(ctx)


class _ContextBlock(_Block):
    """_Block whose conditioner is a _ContextMADE. Bounded rows as _Block's: the closed [-1, 1], no tails, no shift."""

    def __init__(self, order, wrap_mask, n_bins, hidden, bound, context_dim, bounded_mask=None):
        super().__init__(order, wrap_mask, n_bins, hidden, bound, bounded_mask)
        self.made = _ContextMADE(order, wrap_mask, hidden, n_bins, context_dim)

    def spline_params(self, x, ctx, extra=None):
        """extra: per-row features [b, d, k] for a conditioner built to take them (typed rows), else None."""
        p = (self.made(self._feats(x), ctx) if extra is None else self.made(self._feats(x), ctx, extra)
             ).view(x.shape[0], self.d, self.n_params)
        return p[..., -1], p[..., :3 * self.n_bins].view(x.shape[0], self.d, 3, self.n_bins)

    def forward(self, x, ctx, extra=None, live=None, per_row: bool = False):
        """live: [b, d] bool, False on a row's pad slots (a mixed-group FD state): they go in and come out as 0 and
        add nothing to the log-det, so the block is a map of the live rows alone and the pads, constant given the
        row's group, tell later rows nothing. None: every row live. per_row: the log-det per row [b, d] (pads 0) in
        place of its sum (ConditionalLatentFlow.log_prob rows)."""
        x = _pin(x, live)
        shift, sp = self.spline_params(x, ctx, extra)
        if self.has_bounded:
            z = x + torch.where(self.is_bounded, torch.zeros_like(shift), shift)
            z = torch.where(self.is_wrap, _wrap(z), z)
            y, ld = _rq_spline(z, sp, self.bound, self.is_wrap, self.is_bounded, shift, self.min_height, self.tied)
        else:
            z = x + shift
            z = torch.where(self.is_wrap, _wrap(z), z)
            y, ld = _rq_spline(z, sp, self.bound, self.is_wrap, min_height=self.min_height, tied=self.tied)
        ld = _pin(ld, live)
        return _pin(y, live), (ld if per_row else ld.sum(-1))

    @torch.no_grad()
    def invert(self, y, ctx, extra_of=None, live=None):
        """x with forward(x, ctx) == y: one more coordinate exact per pass, whatever the order; pad slots (live
        False) pinned at 0 on every pass."""
        x = torch.zeros_like(y)
        for _ in range(self.d):
            shift, sp = self.spline_params(x, ctx, None if extra_of is None else extra_of(x))
            if self.has_bounded:
                z = rq_spline_inverse(y, sp, self.bound, self.is_wrap, self.is_bounded, shift, self.min_height,
                                      self.tied)
                shift = torch.where(self.is_bounded, torch.zeros_like(shift), shift)
            else:
                z = rq_spline_inverse(y, sp, self.bound, self.is_wrap, min_height=self.min_height, tied=self.tied)
            x = _pin(torch.where(self.is_wrap, _wrap(z - shift), z - shift), live)
        return x


#: atom graphs an encoder keeps per atom-table key (nf_policy's per-molecule table: one key per molecule set)
ATOM_GRAPH_CACHE = 8


def _atom_graph(enc, z, pos, n, key=None):
    """(mask [u, a], batch [nodes], z [nodes], pos [nodes, 3], ptr [u + 1], edges, flat [nodes]) of an atom table:
    the radius graph within each molecule and the flat indices of its atom slots. With `key` (an atom table that names
    its molecule set, ConditionalLatentFlow.set_atom_table) the graph is kept on the encoder and reused, so a step on a
    known molecule set builds no graph and reads no count back from the device."""
    from mxtaltools.models.functions.radial_graph import build_radial_graph
    cache = enc.__dict__.setdefault('_graphs', {})
    ck = None if key is None else (key, str(z.device), pos.dtype, tuple(z.shape))
    if ck is not None and ck in cache:
        return cache[ck]
    u, a = z.shape
    mask = torch.arange(a, device=z.device)[None, :] < n[:, None]
    batch = torch.arange(u, device=z.device)[:, None].expand(u, a)[mask]
    zf, pf = z[mask], pos[mask]
    ptr = F.pad(torch.cumsum(n, 0), (1, 0))
    edges = build_radial_graph(pf, batch, ptr, enc.cutoff, enc.max_neighbors)['edge_index']
    out = (mask, batch, zf, pf, ptr, edges, torch.nonzero(mask.reshape(-1)).reshape(-1))
    if ck is not None:
        if len(cache) >= ATOM_GRAPH_CACHE:
            cache.pop(next(iter(cache)))
        cache[ck] = out
    return out


def _scatter_nodes(h, flat, u, a):
    """[u, a, dim] with each node's row h at its atom slot (flat, _atom_graph) and zeros on padding; out of place, so
    it carries the gradient, and it reads nothing back from the device."""
    return h.new_zeros(u * a, h.shape[-1]).index_copy(0, flat, h).reshape(u, a, h.shape[-1])


class AtomEncoder(nn.Module):
    """A molecule as tokens, one per atom, for the conditional flow to cross-attend to.

    Node inputs are the atomic number and the atom's coordinates in the frame the latent's orientation rows rotate
    from (the standard frame), PointNet style; mxtaltools' ScalarGNN runs radial-basis message passing over a radius
    graph within each molecule. Each atom's token is its node embedding with an embedding of its coordinates
    re-appended, projected to the transformer width; an attention pool gives one vector per molecule. Not
    rotation-invariant by design: the condition and its orientation target share the frame. Norms see the batch index,
    so a molecule's tokens do not depend on the molecules encoded with it."""

    def __init__(self, width, node_dim=128, convs=3, cutoff=10.0, radial=32, pooled_dim=128, max_neighbors=64):
        super().__init__()
        from mxtaltools.models.graph_models.graph_neural_network import ScalarGNN
        self.cutoff, self.max_neighbors = float(cutoff), int(max_neighbors)
        self.gnn = ScalarGNN(input_node_dim=4, node_dim=node_dim, fcs_per_gc=1, message_dim=node_dim // 2,
                             embedding_dim=node_dim, num_convs=convs, num_radial=radial, cutoff=cutoff,
                             max_num_neighbors=max_neighbors, atom_type_embedding_dim=16, norm='layer')
        self.pos_emb = nn.Sequential(nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 64))
        self.tok = nn.Linear(node_dim + 64, width)
        self.pool_q = nn.Parameter(torch.zeros(node_dim))
        self.pool_out = nn.Linear(node_dim, pooled_dim)

    def forward(self, z, pos, n, key=None):
        """z [u, a] atomic numbers (0 = padding), pos [u, a, 3], n [u] atoms per molecule -> tokens [u, a, width],
        mask [u, a] (True on atoms), pooled [u, pooled_dim]. key: the atom table's molecule-set key (_atom_graph)."""
        u, a = z.shape
        mask, batch, zf, pf, ptr, edges, flat = _atom_graph(self, z, pos, n, key)
        h = self.gnn(torch.cat([zf.to(pf.dtype)[:, None], pf], -1), pf, batch, edges)       # [nodes, node_dim]
        node = _scatter_nodes(h, flat, u, a)
        tokens = self.tok(torch.cat([node, self.pos_emb(pos)], -1))
        score = (node * self.pool_q).sum(-1).masked_fill(~mask, float('-inf'))
        pooled = self.pool_out((torch.softmax(score, -1)[..., None] * node).sum(1))
        return tokens, mask, pooled


class ChiralChannels(nn.Module):
    """Per-atom pseudoscalars: invariant under rotation, odd under reflection.

    For atom i and channel c, three vectors v_{c,a} = sum_j w_{c,a}(d_ij) (x_j - x_i) / d_ij over its graph neighbours,
    each with its own learned radial filter w_{c,a} (a Gaussian basis on [0, cutoff] under a cosine envelope), and
    chi_{c,i} = asinh(v_{c,1} . (v_{c,2} x v_{c,3})). The triple product is a determinant, so it is unchanged by a
    rotation and changes sign under a reflection; it is zero wherever the local environment has a mirror plane (all
    three vectors then lie in it). asinh keeps it odd and of order one. The molecule's mirror image therefore gives
    each atom -chi, an achiral molecule a pattern equal to its own mirror image's up to the symmetry's atom
    permutation, and a chiral conformer (an achiral molecule's included) one that differs from its mirror image's."""

    def __init__(self, channels=8, radial=16, cutoff=4.0):
        super().__init__()
        self.channels, self.cutoff = int(channels), float(cutoff)
        self.register_buffer('centres', torch.linspace(0.0, self.cutoff, int(radial)))
        self.width = self.cutoff / max(int(radial) - 1, 1)
        self.filters = nn.Linear(int(radial), 3 * self.channels)

    def forward(self, pos, edges):
        """pos [nodes, 3], edges [2, E] (source, target) -> chi [nodes, channels]."""
        src, dst = edges[0], edges[1]
        r = pos[src] - pos[dst]                                              # [E, 3], target to source
        d = r.norm(dim=-1).clamp_min(1e-6)
        env = torch.where(d < self.cutoff, 0.5 * (torch.cos(math.pi * d / self.cutoff) + 1), torch.zeros_like(d))
        basis = torch.exp(-((d[:, None] - self.centres) / self.width) ** 2) * env[:, None]
        w = self.filters(basis).view(-1, self.channels, 3)                   # [E, c, 3]
        msg = w[..., None] * (r / d[:, None])[:, None, None, :]              # [E, c, 3 vectors, 3 xyz]
        v = pos.new_zeros(pos.shape[0], self.channels, 3, 3).index_add_(0, dst, msg)
        trip = (v[:, :, 0] * torch.linalg.cross(v[:, :, 1], v[:, :, 2])).sum(-1)
        return torch.asinh(trip)


#: canonical_frame 'learned': a molecule whose learned axes are shorter than this fraction of its heavy-atom radius
#: (sigma = min(|v1|, |u2|) / r_mol, rotation invariant, so the decision is the same in every presented frame) falls back
#: to its inertial frame, with no gradient (a molecule with a proper point-group symmetry has no continuous equivariant
#: frame, and its learned axes collapse onto the symmetry axis or vanish)
FRAME_FLOOR = 1e-2
CANONICAL_FRAMES = ('none', 'inertial', 'learned')
#: inertial_frame's far-direction softmax temperature (Angstrom): atoms within a few FAR_TAU of the farthest share it
FAR_TAU = 1e-3   # well above float32 coordinate noise (~1e-6 A), well below real farthest-atom gaps


def _scatter_sum(v, batch, u):
    return v.new_zeros((u,) + v.shape[1:]).index_add_(0, batch, v)


def inertial_frame(pf, heavy, batch, u):
    """(centre [u, 3], F [u, 3, 3], r_mol [u]) per molecule of a flat atom list, float64, no gradient: the heavy-atom
    centroid and principal axes (columns e1, e2, e3 by ascending moment), each signed toward the far direction (a
    softmax over heavy-atom distances at FAR_TAU, so near-ties for farthest share it) except the one least aligned with
    it, which is the cross product of the other two, so F is proper. Equivariant, F(Q y) = Q F(y) for a rotation Q, except on exact ties (equal moments, equal
    farthest radii, or two axes orthogonal to the farthest atom: the symmetric molecules). On atoms already
    in mxtaltools' standard frame (align_mol_batch_to_standard_axes) it is the identity to about 1e-6. A molecule with
    fewer than three heavy atoms (no defined heavy-atom axes) uses all its atoms."""
    with torch.no_grad():
        p = pf.to(torch.float64)
        w = heavy.to(torch.float64)
        few = _scatter_sum(w, batch, u) < 3
        w = torch.where(few[batch], torch.ones_like(w), w)
        wc = _scatter_sum(w, batch, u).clamp_min(1.0)
        centre = _scatter_sum(p * w[:, None], batch, u) / wc[:, None]
        d = (p - centre[batch]) * w[:, None]
        C = _scatter_sum(d[:, :, None] * d[:, None, :], batch, u)
        inertia = C.diagonal(dim1=1, dim2=2).sum(-1)[:, None, None] * torch.eye(3, dtype=p.dtype, device=p.device) - C
        _, V = torch.linalg.eigh(inertia)                     # ascending moments, axes as columns
        r = torch.where(w > 0, d.norm(dim=-1), torch.full_like(d[:, 0], -1.0))
        rmax = torch.full((u,), -2.0, dtype=p.dtype, device=p.device).scatter_reduce(0, batch, r, 'amax')
        # the far direction: a softmax over the weighted atoms' distances (temperature FAR_TAU, Angstrom), not one
        # farthest atom. The weights depend on distances only, so the direction is exactly equivariant even when two
        # atoms tie for farthest (a lowest-index pick flips under float32 rotation there); where the farthest atom leads
        # by several FAR_TAU it is that atom's direction, as in mxtaltools' rule
        a = torch.where(w > 0, torch.exp((r - rmax[batch]) / FAR_TAU), torch.zeros_like(r))
        far = _scatter_sum(a[:, None] * d, batch, u) / _scatter_sum(a, batch, u).clamp_min(1e-300)[:, None]
        overlap = torch.einsum('uki,uk->ui', V, far)
        V = V * torch.where(overlap < 0, -1.0, 1.0).to(p.dtype)[:, None, :]
        # the axis least aligned with the farthest atom (a planar molecule's normal: overlap exactly 0) is rebuilt as
        # the cross product of the other two, in cyclic order, so F is proper and its sign never rests on a vanishing
        # overlap (mxtaltools' standard-axes rule, made proper)
        k = (overlap.abs() / far.norm(dim=-1, keepdim=True).clamp_min(1e-12)).argmin(-1)
        e1, e2, e3 = V[:, :, 0], V[:, :, 1], V[:, :, 2]
        c1, c2, c3 = torch.linalg.cross(e2, e3), torch.linalg.cross(e3, e1), torch.linalg.cross(e1, e2)
        e1 = torch.where((k == 0)[:, None], c1, e1)
        e2 = torch.where((k == 1)[:, None], c2, e2)
        e3 = torch.where((k == 2)[:, None], c3, e3)
        F = torch.stack([e1, e2, e3], -1)
        return centre, F, rmax.clamp_min(1e-6)


def _nan_safe(t):
    """t with its incoming gradient's non-finite entries zeroed (backward only). The learned frame's gradient runs
    through rotate_orientation's matrix-to-quaternion step (mxtaltools crystal_fd so3, a sqrt under torch.where), which
    is NaN where the turned orientation is exactly the identity or a half turn about an axis; those rows then pass no
    gradient into the frame head rather than poisoning the step."""
    if t.requires_grad:
        t.register_hook(lambda g: torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0))
    return t


class SplitAtomEncoder(nn.Module):
    """A molecule as an invariant trunk and a point stream (docs/design/conditional_ar_architecture.md §5.1).

    The trunk is mxtaltools' ScalarGNN on atomic numbers alone: geometry enters only through interatomic distances
    (radial basis on a radius graph), so its node features h_i and their pool s do not change when the molecule is
    rotated or reflected. The point stream is a second ScalarGNN on the same graph whose node input is [Z_i, h_i,
    MLP(x_i)], x_i the atom's coordinates in the standard frame (the frame the orientation rows rotate from); it gives
    per-atom point tokens and their pool p. Information runs from the trunk into the point stream and never back: s is
    a function of distances and elements only. Both pools are mxtaltools' AugSoftmaxAggregation, sum_i x_i
    (softmax_i(t x_i) + b) per channel. point_convs 0 makes the point stream a per-atom MLP (no edges).
    chirality > 0: the trunk's node input also carries that many ChiralChannels pseudoscalars, so h_i and s stay
    invariant under rotation but tell a chiral molecule from its mirror image (and everything that reads them, the
    level head included, can)."""

    def __init__(self, width, node_dim=128, convs=3, cutoff=10.0, radial=32, pooled_dim=128, max_neighbors=64,
                 point_convs=None, chirality=0, canonical='none'):
        super().__init__()
        from mxtaltools.models.graph_models.graph_neural_network import ScalarGNN
        from mxtaltools.models.modules.augmented_softmax_aggregator import AugSoftmaxAggregation
        if canonical not in CANONICAL_FRAMES:
            raise ValueError(f"canonical frame {canonical!r}: one of {CANONICAL_FRAMES}")
        # canonical 'inertial' / 'learned' (nf canonical_frame): the point stream reads the atoms in a frame F computed
        # from them (inertial_frame; 'learned' adds per-atom weighted displacement vectors from the invariant trunk,
        # Gram-Schmidt, the head's last layer zero so it starts at the inertial frame), and forward(..., return_frame=
        # True) also returns F, which the flow uses to re-express the orientation rows (ConditionalLatentFlow.to_base)
        self.canonical = canonical
        if canonical == 'learned':
            self.frame_head = nn.Sequential(nn.Linear(node_dim + 1, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(),
                                            nn.Linear(64, 2))
            nn.init.zeros_(self.frame_head[-1].weight)
            nn.init.zeros_(self.frame_head[-1].bias)
        self.cutoff, self.max_neighbors = float(cutoff), int(max_neighbors)
        point_convs = convs if point_convs is None else int(point_convs)
        gnn = dict(node_dim=node_dim, fcs_per_gc=1, message_dim=node_dim // 2, embedding_dim=node_dim,
                   num_radial=radial, cutoff=cutoff, max_num_neighbors=max_neighbors, atom_type_embedding_dim=16,
                   norm='layer')
        self.chiral = ChiralChannels(int(chirality)) if chirality else None
        self.gnn = ScalarGNN(input_node_dim=1 + int(chirality), num_convs=convs, **gnn)
        self.pos_emb = nn.Sequential(nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 64))
        self.point = ScalarGNN(input_node_dim=1 + node_dim + 64, num_convs=point_convs, **gnn)
        self.s_pool = AugSoftmaxAggregation(channels=node_dim)
        self.p_pool = AugSoftmaxAggregation(channels=node_dim)
        self.s_out = nn.Linear(node_dim, pooled_dim)
        self.p_out = nn.Linear(node_dim, pooled_dim)
        self.tok = nn.Linear(node_dim, width)

    def forward(self, z, pos, n, key=None, return_frame=False):
        """z [u, a] atomic numbers (0 = padding), pos [u, a, 3], n [u] atoms per molecule -> point tokens
        [u, a, width], mask [u, a], s [u, pooled_dim] (invariant), p [u, pooled_dim] (frame-dependent; invariant too
        under a canonical frame), and with return_frame the frame F [u, 3, 3] (float64, proper; the identity when
        canonical is 'none'). key: the atom table's molecule-set key (_atom_graph)."""
        u, a = z.shape
        mask, batch, zf, pf, ptr, edges, flat = _atom_graph(self, z, pos, n, key)
        zf = zf.to(pos.dtype)[:, None]
        x0 = zf if self.chiral is None else torch.cat([zf, self.chiral(pf, edges)], -1)
        h = self.gnn(x0, pf, batch, edges)                       # [nodes, node_dim], rotation invariant
        s = self.s_out(self.s_pool(h, batch, dim_size=u))
        F, pc = None, pf
        if self.canonical != 'none':
            F, centre = self._frame(h, pf, zf[:, 0] > 1, batch, u)
            # the atoms in the frame: u_i = F^T (y_i - centre), invariant; the radius graph and the trunk keep the
            # presented positions (distances only), so _atom_graph's cache stays valid
            pc = torch.einsum('nij,ni->nj', F[batch], pf.to(torch.float64) - centre[batch]).to(pf.dtype)
        pt = self.point(torch.cat([zf, h, self.pos_emb(pc)], -1), pc, batch, edges)  # [nodes, node_dim]
        p = self.p_out(self.p_pool(pt, batch, dim_size=u))
        out = (self.tok(_scatter_nodes(pt, flat, u, a)), mask, s, p)
        if return_frame:
            if F is None:
                F = torch.eye(3, dtype=torch.float64, device=pos.device).expand(u, 3, 3)
            out = out + (F,)
        return out

    def _frame(self, h, pf, heavy, batch, u):
        """(F [u, 3, 3] float64 proper, centre [u, 3] float64) of the presented atoms: the inertial frame, or the
        learned one (falling back to inertial below FRAME_FLOOR, with no gradient)."""
        centre, F_in, r_mol = inertial_frame(pf, heavy, batch, u)
        if self.canonical == 'inertial':
            return F_in, centre
        d = pf.to(torch.float64) - centre[batch]
        a = self.frame_head(torch.cat([h, d.norm(dim=-1, keepdim=True).to(h.dtype)], -1)).to(torch.float64)
        v = _scatter_sum(a[:, :, None] * d[:, None, :], batch, u)            # [u, 2, 3]
        v1, v2 = F_in[:, :, 0] + v[:, 0], F_in[:, :, 1] + v[:, 1]
        n1 = v1.norm(dim=-1, keepdim=True)
        e1 = v1 / n1.clamp_min(1e-9)
        w2 = v2 - (v2 * e1).sum(-1, keepdim=True) * e1
        n2 = w2.norm(dim=-1, keepdim=True)
        e2 = w2 / n2.clamp_min(1e-9)
        F_l = torch.stack([e1, e2, torch.linalg.cross(e1, e2)], -1)
        # v1, v2 start as the inertial unit axes; sigma compares the learned axes' lengths with the molecule's size,
        # in the head's own units (each a_k-weighted sum of displacements, so Angstrom)
        sigma = torch.minimum(n1[:, 0], n2[:, 0]) / r_mol
        fall = sigma < FRAME_FLOOR
        self.last_fallback_frac = float(fall.float().mean()) if u else 0.0
        F = torch.where(fall[:, None, None], F_in, _nan_safe(F_l))
        return F, centre


class _ResMLP(nn.Module):
    """Linear in, residual blocks (LayerNorm, Linear, SiLU, Linear), then LayerNorm and linear out."""

    def __init__(self, n_in, width, n_out, blocks=2):
        super().__init__()
        self.inp = nn.Linear(n_in, width)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
            for _ in range(blocks))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, n_out))

    def forward(self, x):
        h = self.inp(x)
        for blk in self.blocks:
            h = h + blk(h)
        return self.out(h)


class _ContextFlow(nn.Module):
    """The blocks of a conditional flow, the condition's embedding, and the level head."""

    def __init__(self, wrap_mask, cond_dim, context_dim, context_hidden, n_blocks, n_bins, hidden, bound, seed,
                 transformer=None, atoms=None, bounded_mask=None, frames=False, describer=None, mlp_ratio=4,
                 level_hidden=256, mirror=False, orders=None):
        super().__init__()
        d = len(wrap_mask)
        # bounded dims (see _Block) are not standardised and take a uniform base, as wrapped dims do
        bmask = [False] * d if bounded_mask is None else [bool(b) for b in bounded_mask]
        self.register_buffer('is_bounded', torch.tensor(bmask, dtype=torch.bool), persistent=False)
        self.register_buffer('unit_base', torch.tensor([bool(w) or b for w, b in zip(wrap_mask, bmask)],
                                                       dtype=torch.bool), persistent=False)
        # atoms: AtomEncoder settings (dict). The condition is then the molecule itself: column 0 of c is the condition
        # id, looked up in an atom table (set_atom_table), and any further columns (temperature) pass through.
        # frames: columns 1-4 of c are a unit quaternion, the frame the row's molecule is presented in (its atoms are
        # rotated by it before encoding); mirror (with frames): column 5 is the frame's parity, -1 reflecting the
        # atoms through x -> -x before the rotation
        # atoms['encoder']: 'xyz' (AtomEncoder: coordinates in the node input; one pooled vector feeds the context and
        # the level head) or 'split' (SplitAtomEncoder: the level head reads the invariant pool s, the context reads
        # s and the point pool p). atoms['cross']: the blocks cross-attend to the atom tokens (False: pooled only)
        atoms = None if atoms is None else dict(atoms)
        self.encoder = atoms.pop('encoder', 'xyz') if atoms is not None else None
        self.cross = bool(atoms.pop('cross', True)) if atoms is not None else False
        # atoms['mol_scalars']: the width of per-molecule invariant scalars (set_mol_scalars) read by the level head and
        # the context beside the pooled molecule; 0 = none
        self.n_mol_scalars = int(atoms.pop('mol_scalars', 0)) if atoms is not None else 0
        # atoms['bottleneck'] (> 0): each pooled molecule vector (the split encoder's s and p, the xyz encoder's pool)
        # is projected to that width and bounded by tanh before anything reads it; atoms['bottleneck_noise'] adds
        # N(0, noise^2) to it per row in training mode, so at most bottleneck x 1/2 log(1 + 1/noise^2) nats of the
        # molecule pass per vector. 0 = the pooled vectors as the encoder gives them
        self.bottleneck = int(atoms.pop('bottleneck', 0) or 0) if atoms is not None else 0
        self.bottleneck_noise = float(atoms.pop('bottleneck_noise', 0.0) or 0.0) if atoms is not None else 0.0
        # atoms['canonical'] (nf canonical_frame; split encoder only): 'inertial' or 'learned' encode the molecule in a
        # frame F computed from its presented atoms (SplitAtomEncoder), and context_frame returns F per row for the
        # orientation rows' re-expression (ConditionalLatentFlow.set_row_frame); 'none' = no frame
        self.canonical = atoms.pop('canonical', 'none') if atoms is not None else 'none'
        # atoms['sym_ops']: the width of e_g (models/sym_ops.py::SymOpEncoder over the row's space group's operations),
        # read by the level head and the context beside the pooled molecule; 0 = none. Option A of the design: with g
        # given, the level is log Z(m, g)
        self.n_sym = int(atoms.pop('sym_ops', 0)) if atoms is not None else 0
        sym_hidden = int(atoms.pop('sym_hidden', 128)) if atoms is not None else 128
        # atoms['sym_tokens']: each operation of the row's group is also a token of the cross-attention memory, beside
        # the atom tokens (static: a function of g alone, so every slot may read it)
        self.sym_tokens = bool(atoms.pop('sym_tokens', False)) if atoms is not None else False
        if self.encoder not in (None, 'xyz', 'split', 'none'):
            raise ValueError(f"atom encoder {self.encoder!r}: 'xyz', 'split' or 'none'")
        if self.encoder == 'none':
            if self.cross or self.sym_tokens:
                raise ValueError("atom encoder 'none' has no atom tokens to cross-attend to")
            for k in ('node_dim', 'convs', 'cutoff', 'radial', 'point_convs', 'chirality'):
                atoms.pop(k, None)   # the encoder's settings: nothing reads them
        self.atoms = atoms is not None
        self.frames = bool(frames)
        self.mirror = bool(mirror)
        if self.mirror and not self.frames:
            raise ValueError("a frame's parity column (mirror) rides with the frame's quaternion: it needs frames")
        if self.frames and not self.atoms:
            raise NotImplementedError("molecule frames need the atom-token condition")
        self.frame_cols = 4 * int(self.frames) + int(self.mirror)   # condition columns after the id that are the frame
        self.d, self.bound = d, bound
        self.register_buffer('is_wrap', torch.tensor(wrap_mask, dtype=torch.bool))
        self.register_buffer('mu', torch.zeros(d))
        self.register_buffer('sd', torch.ones(d))
        self.register_buffer('c_mu', torch.zeros(cond_dim))
        self.register_buffer('c_sd', torch.ones(cond_dim))

        g = torch.Generator().manual_seed(seed)
        if orders is None:   # orders: one per block (parse_block_orders), else the same alternation as _Flow
            orders = []
            for b in range(n_blocks):
                if b % 3 == 0:
                    orders.append(list(range(d)))
                elif b % 3 == 1:
                    orders.append(list(range(d))[::-1])
                else:
                    orders.append(torch.randperm(d, generator=g).tolist())
        self.orders = orders
        self.blocks = nn.ModuleList(
            _ContextBlock(o, wrap_mask, n_bins, hidden, bound, context_dim, bmask) for o in orders)
        # describer: typed rows (models/fd_row_describer.py::FDRowDescriber), whose per-row features are physical
        # functions of a block's input rows: every block in the chart's own order reads those of its own input
        # (typed_blocks), the others are plain. Every row bounded or a circle (as on the FD chart), so no row is
        # standardised and each block's input is a point of the chart, a crystal
        self.describer = describer
        typed = {}
        is_typed = [False] * len(orders)
        if describer is not None:
            from models.fd_row_describer import FD_TYPES
            if transformer is None or describer.dim != d or not all(self.unit_base.tolist()):
                raise NotImplementedError("typed rows need the transformer conditioner and every row bounded or a "
                                          "circle on the describer's chart")
            is_typed = typed_blocks(orders, d)
            typed = dict(row_types=describer.types, n_types=len(FD_TYPES), extra_dim=describer.k)
        self.register_buffer('row_radius', None, persistent=False)
        self.row_live = None   # [n, d] bool per row of the next call, False on pad slots (set_row_live); None: all live
        if transformer is not None:  # (width, layers, heads): each block's _ContextMADE replaced by a causal transformer
            for blk, order, t in zip(self.blocks, orders, is_typed):
                blk.made = CausalTransformerConditioner(order, blk.feat_dim.tolist(), n_bins, *transformer,
                                                        context_dim=context_dim, cross=self.atoms and self.cross,
                                                        mlp_ratio=mlp_ratio, **(typed if t else {}))
        elif self.atoms:
            raise NotImplementedError("atom tokens need --conditioner transformer (the MADE has no cross-attention)")
        n_in = n_ctx = cond_dim
        if self.atoms:
            width = transformer[0]
            if self.encoder == 'none':   # the molecule route without an encoder: scalars and condition columns only
                pooled = 0
            else:
                self.atom_encoder = (SplitAtomEncoder(width, canonical=self.canonical, **atoms) if self.encoder == 'split'
                                     else AtomEncoder(width, **atoms))
                pooled = (self.atom_encoder.s_out if self.encoder == 'split'
                          else self.atom_encoder.pool_out).out_features
                if self.bottleneck:
                    self.bn_s = nn.Linear(pooled, self.bottleneck)
                    if self.encoder == 'split':
                        self.bn_p = nn.Linear(self.atom_encoder.p_out.out_features, self.bottleneck)
                    pooled = self.bottleneck
            # pooled molecule + the columns after the id (and after the frame); the split encoder's context also reads p
            n_in = pooled + cond_dim - 1 - self.frame_cols + self.n_mol_scalars + self.n_sym
            if self.n_sym:
                from models.sym_ops import SymOpEncoder
                self.sym_encoder = SymOpEncoder(out_dim=self.n_sym, hidden=sym_hidden)
                self.row_groups = None
            if self.sym_tokens:
                if not self.n_sym or not self.cross:
                    raise ValueError("op tokens join the cross-attention memory beside e_g: they need sym_ops and "
                                     "a cross-attending conditioner")
                self.op_tok = nn.Linear(sym_hidden, width)          # an operation's state -> a memory token
                self.op_seg = nn.Parameter(0.02 * torch.randn(width))   # tells an operation token from an atom's
            n_ctx = n_in + ((self.bottleneck or self.atom_encoder.p_out.out_features) if self.encoder == 'split'
                            else 0)
            for name in ('atom_z', 'atom_pos', 'atom_n', 'atom_scalars'):
                self.register_buffer(name, None, persistent=False)
        self.context = _ResMLP(n_ctx, context_hidden, context_dim)
        self.level = _ResMLP(n_in, int(level_hidden), 1)   # nf level_hidden
        nn.init.zeros_(self.level.out[-1].weight)
        nn.init.zeros_(self.level.out[-1].bias)
        self._shared = None   # context_input's results by condition tensor while ConditionalLatentFlow.shared_context is open

    def set_atom_table(self, z, pos, n, key=None):
        """Per condition id: atomic numbers [n_cond, a] (0 = padding), standard-frame coordinates [n_cond, a, 3] and
        atom counts [n_cond]; data, not weights (rebuilt from the conditions files on every start). key: a hashable
        name of the table's molecule set, given when each table row is a distinct molecule that the next calls use
        (nf_policy's per-molecule table); the whole table is then encoded with no unique() over the condition ids and
        its atom graph is reused (_atom_graph). None: the ids index rows, and only the ids present are encoded."""
        self.atom_z, self.atom_pos, self.atom_n = z, pos, n
        self.atom_key = key

    def set_row_live(self, live):
        """Per row of the next calls, in the rows' order (not by condition id: a scrambled condition does not move a
        row's pads): [n, d] bool, False on the slots the row's space group leaves empty (energies/fd_coordinates.py::
        FDSlotLayout.live_mask over the flow's rows); None: every row live."""
        self.row_live = live

    def live_rows(self, n):
        """The live mask [n, d] of the next call's n rows, or None."""
        live = self.row_live
        if live is None:
            return None
        if tuple(live.shape) != (n, self.d):
            raise RuntimeError(f"row live mask {tuple(live.shape)} for {n} rows of {self.d} (set_row_live)")
        return live

    def set_row_groups(self, groups):
        """Per condition id: the space group [n_cond] (long) whose e_g the level head and the context read."""
        self.row_groups = groups

    def set_mol_scalars(self, scalars):
        """Per condition id: the molecule's invariant scalars [n_cond, n_mol_scalars] (models/nf_policy.py::
        MOL_SCALARS), beside the atom table."""
        if scalars.shape[-1] != self.n_mol_scalars:
            raise ValueError(f"{scalars.shape[-1]} molecule scalars, the flow reads {self.n_mol_scalars}")
        self.atom_scalars = scalars

    def set_row_radius(self, radius, mol=None):
        """Typed rows: the molecule radius [n_cond] (Angstrom, MolData.radius) per condition id, beside the atom
        table, and with prefix features its molecule inputs [n_cond, 3] (models/fd_row_describer.py::mol_inputs)."""
        self.row_radius, self.row_volume = radius, mol

    def row_extra(self, x, c):
        """Typed rows: the describer's per-row features [b, d, k] of the block's rows x [b, d] under conditions c
        (column 0 the condition id); None without a describer."""
        if self.describer is None:
            return None
        if self.row_radius is None:
            raise RuntimeError("typed rows need the molecule radii (set_row_radius)")
        cid = c[:, 0].round().long()
        vol = None if self.row_volume is None else self.row_volume[cid]
        return self.describer(x, self.row_radius[cid], vol)

    def row_extra_step(self, c):
        """Typed rows: a stepper giving one row's features at a time under conditions c (invert_block_cached's
        extra_step)."""
        if self.row_radius is None:
            raise RuntimeError("typed rows need the molecule radii (set_row_radius)")
        cid = c[:, 0].round().long()
        vol = None if self.row_volume is None else self.row_volume[cid]
        return self.describer.stepper(self.row_radius[cid], vol, c.shape[0], c.device)

    def context_input(self, c):
        """What every block and the level head read: (embedded vector, atom tokens, atom mask) and the level head's
        input in atom mode, else the embedded standardised condition and the standardised condition. While
        ConditionalLatentFlow.shared_context is open, a repeat call on the same tensor with gradients enabled returns
        the first such call's result (no-grad calls, the draws', are not kept)."""
        return self.context_frame(c)[0]

    def context_frame(self, c):
        """(context_input(c), F [n, 3, 3] float64 per row, or None without a canonical frame): one encoder pass for
        both, through the same memo."""
        memo = self._shared
        if memo is None or not torch.is_grad_enabled():
            return self._context_full(c)
        hit = memo.get(id(c))
        if hit is None or hit[0] is not c:
            hit = memo[id(c)] = (c, self._context_full(c))   # c is held, so its id is not reused inside the block
        return hit[1]

    def _context_input(self, c):
        return self._context_full(c)[0]

    def _context_full(self, c):
        if not self.atoms:
            s = self.standardise(c)
            return (self.context(s), s), None
        cid = c[:, 0].round().long()
        key = getattr(self, 'atom_key', None)
        if self.atom_z is None:
            raise RuntimeError("a condition id with no atoms in the atom table")
        # a keyed table (set_atom_table) was checked for empty rows where it was built; reading the ids' counts back
        # would stall every step on the device
        if key is None and bool((self.atom_n[cid] == 0).any()):
            raise RuntimeError("a condition id with no atoms in the atom table")
        dtype = self.c_mu.dtype   # the flow's own precision (a double copy for the round-trip check), as standardise
        if key is not None and not self.frames:
            # one table row per distinct molecule, every one used: encode the table as it stands
            mol, inv = torch.arange(self.atom_z.shape[0], device=cid.device), cid
            pos = self.atom_pos.to(dtype)
            first = 1
        elif self.frames:
            # one encoding per (molecule, frame), the atoms (reflected, for a parity -1 frame, then) rotated into the
            # row's frame
            first = 1 + self.frame_cols
            uniq, inv = torch.unique(c[:, :first], dim=0, return_inverse=True)
            mol = uniq[:, 0].round().long()
            pos = self.atom_pos[mol].to(dtype)
            if self.mirror:
                parity = torch.where(uniq[:, 5] < 0, -1.0, 1.0).to(dtype)
                pos = torch.cat([pos[..., :1] * parity[:, None, None], pos[..., 1:]], -1)
            pos = pos @ quat_to_rotmat(uniq[:, 1:5].to(dtype)).transpose(1, 2)
        else:
            mol, inv = torch.unique(cid, return_inverse=True)
            pos = self.atom_pos[mol].to(dtype)
            first = 1
        rest = c[:, first:].to(dtype)   # the condition columns after the id (temperature, space group, Z'), as given
        if self.n_mol_scalars:          # invariant molecule scalars: read by the level head and the context alike
            if self.atom_scalars is None:
                raise RuntimeError("the flow reads molecule scalars and none are set (set_mol_scalars)")
            rest = torch.cat([self.atom_scalars[mol].to(dtype)[inv], rest], -1)
        if self.n_sym:                  # e_g of each row's space group, from its operations
            if self.row_groups is None:
                raise RuntimeError("the flow reads e_g and no space groups are set (set_row_groups)")
            groups, ginv = torch.unique(self.row_groups.to(cid.device)[cid], return_inverse=True)
            rest = torch.cat([self.sym_encoder.embed(groups.tolist()).to(dtype)[ginv], rest], -1)
        gkey = key if (key is not None and not self.frames) else None   # the graph is the table's only when unrotated
        if self.encoder == 'none':
            return (self.context(rest), rest), None
        F_rows = None
        if self.encoder == 'split':
            enc_out = self.atom_encoder(self.atom_z[mol], pos, self.atom_n[mol], key=gkey,
                                        return_frame=self.canonical != 'none')
            tokens, mask, s_inv, p = enc_out[:4]
            if self.canonical != 'none':
                F_rows = enc_out[4][inv]
            s_row, p_row = s_inv[inv], p[inv]
            if self.bottleneck:
                s_row, p_row = self._squeeze(self.bn_s, s_row), self._squeeze(self.bn_p, p_row)
            s = torch.cat([s_row, rest], -1)
            vec = self.context(torch.cat([s_row, p_row, rest], -1))
        else:
            tokens, mask, pooled = self.atom_encoder(self.atom_z[mol], pos, self.atom_n[mol], key=gkey)
            pooled_row = pooled[inv]
            if self.bottleneck:
                pooled_row = self._squeeze(self.bn_s, pooled_row)
            s = torch.cat([pooled_row, rest], -1)
            vec = self.context(s)
        if self.cross and self.sym_tokens:   # the row's group's operations beside its molecule's atoms
            ops, op_mask = self.sym_encoder.op_states(groups.tolist())
            op_tokens = (self.op_tok(ops.to(dtype)) + self.op_seg.to(dtype))[ginv]
            return ((vec, torch.cat([tokens[inv], op_tokens], 1), torch.cat([mask[inv], op_mask[ginv]], 1)), s), F_rows
        return (((vec, tokens[inv], mask[inv]) if self.cross else vec), s), F_rows

    def _squeeze(self, lin, v):
        """atoms['bottleneck']: tanh(lin(v)), plus N(0, bottleneck_noise^2) per row in training mode, unless inside
        models/nf_policy.py::NFPolicy.clean_condition."""
        v = torch.tanh(lin(v))
        if self.training and self.bottleneck_noise > 0 and not getattr(self, 'condition_noise_off', False):
            v = v + self.bottleneck_noise * torch.randn_like(v)
        return v

    def set_scaler(self, x):
        """Standardise the LINEAR dims only; wrapped dims must stay on the circle, and bounded dims on their
        interval."""
        mu, sd = x.mean(0), x.std(0).clamp_min(1e-4)
        self.mu.copy_(torch.where(self.unit_base, torch.zeros_like(mu), mu))
        self.sd.copy_(torch.where(self.unit_base, torch.ones_like(sd), sd))

    def set_condition_scaler(self, c):
        self.c_mu.copy_(c.mean(0))
        self.c_sd.copy_(c.std(0).clamp_min(1e-4))

    def standardise(self, c):
        return (c.to(self.c_mu.dtype) - self.c_mu) / self.c_sd


class ConditionalLatentFlow(nn.Module):
    """q(x | c): LatentFlow with every block reading an embedding of the condition vector c."""

    def __init__(self, dim, wrap_mask, dead_rows, cond_dim, context_dim, context_hidden,
                 n_blocks, n_bins, hidden, bound, seed, transformer=None, atoms=None, bounded_rows=(), frames=False,
                 describer=None, mlp_ratio=4, level_hidden=256, mirror=False, block_orders=None):
        super().__init__()
        dead = {int(d) for d in dead_rows}
        live = [i for i in range(dim) if i not in dead]
        # bounded rows: linear rows modelled on the closed interval [-1, 1], as LatentFlow's
        self.bounded_rows = [int(r) for r in bounded_rows]
        if any(r not in live or wrap_mask[r] for r in self.bounded_rows):
            raise ValueError(f"bounded_rows {self.bounded_rows}: each must be a live linear (unwrapped) row")
        self.dim = dim
        self.register_buffer('live_idx', torch.tensor(live, dtype=torch.long))
        self.flow = _ContextFlow([bool(wrap_mask[i]) for i in live], cond_dim, context_dim, context_hidden,
                                 n_blocks, n_bins, tuple(hidden), bound, seed, transformer=transformer, atoms=atoms,
                                 bounded_mask=[i in self.bounded_rows for i in live], frames=frames,
                                 describer=describer, mlp_ratio=mlp_ratio, level_hidden=level_hidden, mirror=mirror,
                                 orders=(None if block_orders is None
                                         else parse_block_orders(block_orders, live, n_blocks)))
        self._frame_rows = None   # set_row_frame: the orientation rows a canonical frame re-expresses

    def set_row_frame(self, rows):
        """canonical_frame (NFPolicy): the chart rows (theta, phi, r; energies.fd_coordinates.frame_rows) re-expressed
        for the frame F the encoder computes per row (_ContextFlow.context_frame). The blocks then model the canonical
        rows: to_base maps R -> R F (rotate_orientation(x, F^T), its Haar log-Jacobian added to log q), and sample /
        rsample map a draw back, R_c -> R_c F^T. Every caller's x stays the presented (or standard) row."""
        if self.flow.canonical == 'none':
            raise ValueError("set_row_frame needs a flow built with a canonical frame")
        self._frame_rows = tuple(int(r) for r in rows)

    def _row_turn(self, x, F, inverse: bool):
        """(x with its orientation rows re-expressed, log |dx'/dx| [n]): to the canonical frame (inverse False,
        R -> R F) or back from it (inverse True, R -> R F^T)."""
        from energies.fd_coordinates import rotate_orientation
        if F is None:
            raise RuntimeError("a canonical-frame flow got no frame for its rows (context_frame returned none)")
        xt, lj = rotate_orientation(x, F if inverse else F.transpose(1, 2), rows=self._frame_rows)
        return xt.to(x.dtype), lj.to(x.dtype)

    def to_base(self, x, c, detach_context: bool = False, per_row: bool = False):
        """(z, log-det [n]); per_row: (z, log-det, each row's own part of it [n, d], the canonical frame's
        log-Jacobian [n] or None). A row's part is its standardisation and its log-derivative in every block (pads 0);
        the log-det is computed as without per_row. With every block in the chart's own order (their composition is then
        one triangular map in that order), a row's part plus its base term is log q(x_j | x_<j, c) in the canonical frame (the frame map moves the orientation rows alone)."""
        f = self.flow
        full, F = f.context_frame(c)
        ctx = full[0]
        if detach_context:   # the blocks train, the condition's encoder does not (scramble_conditions)
            ctx = tuple(t.detach() for t in ctx) if isinstance(ctx, tuple) else ctx.detach()
        lj_frame = None
        if self._frame_rows is not None:
            x, lj_frame = self._row_turn(x, F, inverse=False)
        x = x[:, self.live_idx]
        live = f.live_rows(x.shape[0])
        z = _pin(torch.where(f.is_wrap, _wrap(x), (x - f.mu) / f.sd), live)
        if live is None:
            ld = x.new_zeros(x.shape[0]) - torch.log(f.sd[self._row_index()[0]]).sum()
        else:
            ld = -_pin(torch.where(f.is_wrap, torch.zeros_like(f.sd), torch.log(f.sd)).expand_as(z), live).sum(-1)
        lr = None
        if per_row:
            lr = -torch.where(f.is_wrap, torch.zeros_like(f.sd), torch.log(f.sd)).expand_as(z)
            lr = lr if live is None else _pin(lr, live)
        for blk in f.blocks:
            e = f.row_extra(z, c) if takes_row_features(blk) else None   # typed rows: of the block's own input
            if per_row:
                z, l = blk(z, ctx, e, per_row=True) if live is None else blk(z, ctx, e, live, per_row=True)
                lr = lr + l
                l = l.sum(-1)
            else:
                z, l = blk(z, ctx, e) if live is None else blk(z, ctx, e, live)
            ld = ld + l
        if lj_frame is not None:
            ld = ld + lj_frame
        return (z, ld, lr, lj_frame) if per_row else (z, ld)

    def _row_index(self):
        """Host-side copies of the row masks to_base and log_prob read: the index of the unwrapped rows (~is_wrap),
        of the Gaussian-base rows (~unit_base), and the number of unit-base rows, rebuilt when either buffer is replaced
        or changed in place. Indexing by them selects the same rows in the same order as the boolean masks did, without
        reading the device (no host sync), so a density pass can be captured as a CUDA graph
        (analysis/toy_ladder/run.py)."""
        f = self.flow
        key = (id(f.is_wrap), f.is_wrap._version, id(f.unit_base), f.unit_base._version, f.is_wrap.device)
        if getattr(self, '_row_key', None) != key:
            w, u = f.is_wrap.tolist(), f.unit_base.tolist()
            idx = lambda m: torch.tensor([i for i, v in enumerate(m) if not v], dtype=torch.long, device=f.is_wrap.device)
            self._row_cache, self._row_key = (idx(w), idx(u), int(sum(bool(v) for v in u))), key
        return self._row_cache

    def log_prob(self, x, c, detach_context: bool = False, rows=None):
        """log q(x | c); on a mixed-group FD state (_ContextFlow.set_row_live) the density of each row's live slots
        alone. rows (flow positions, a list): (log q, [n] the part of log q on those rows: their base terms,
        standardisation and log-derivatives, plus a canonical frame's log-Jacobian), log q computed as without rows.
        Every block in the chart's own order with the rows last (NFPolicy's orientation split): the part is
        log q(x_rows | x_earlier, c)."""
        f = self.flow
        if rows is None:
            z, ld = self.to_base(x, c, detach_context=detach_context)
        else:
            z, ld, lr, lj_frame = self.to_base(x, c, detach_context=detach_context, per_row=True)
        live = f.live_rows(z.shape[0])
        if live is None:
            _, gauss_idx, n_unit = self._row_index()
            zl = z[:, gauss_idx]
            base = (-math.log(2.0) * n_unit
                    - 0.5 * (zl * zl).sum(-1) - 0.5 * math.log(2 * math.pi) * zl.shape[1])
        else:
            unit, gauss = f.unit_base & live, ~f.unit_base & live
            zl = torch.where(gauss, z, torch.zeros_like(z))
            base = (-math.log(2.0) * unit.sum(-1) - 0.5 * (zl * zl).sum(-1)
                    - 0.5 * math.log(2 * math.pi) * gauss.sum(-1))
        if rows is None:
            return base + ld
        b_row = torch.where(f.unit_base, torch.full_like(z, -math.log(2.0)), -0.5 * z * z - 0.5 * math.log(2 * math.pi))
        b_row = b_row if live is None else _pin(b_row, live)
        part = (lr + b_row)[:, list(rows)].sum(-1)
        return base + ld, (part if lj_frame is None else part + lj_frame)

    @torch.no_grad()
    def base_sample(self, n):
        """n base points z0 [n, d] as sample() draws them (uniform on [-1, 1] on unit-base rows, standard normal
        elsewhere, dead rows pinned); rsample(z0, c) maps them to the draw sample() would make."""
        f = self.flow
        dev, dtype = f.mu.device, f.mu.dtype
        return _pin(torch.where(f.unit_base, 2.0 * torch.rand(n, f.d, device=dev, dtype=dtype) - 1.0,
                                torch.randn(n, f.d, device=dev, dtype=dtype)), f.live_rows(n))

    @torch.no_grad()
    def sample(self, n, c, return_base: bool = False):
        f = self.flow
        dev, dtype = f.mu.device, f.mu.dtype
        full, F = f.context_frame(c)
        ctx = full[0]
        live = f.live_rows(n)
        z0 = self.base_sample(n)
        z = z0
        extra_of = None if f.describer is None else (lambda x: f.row_extra(x, c))
        extra_step = None if f.describer is None else (lambda: f.row_extra_step(c))
        for blk in reversed(list(f.blocks)):
            if isinstance(blk.made, CausalTransformerConditioner):
                z = invert_block_cached(blk, z, ctx, extra_step=extra_step if takes_row_features(blk) else None,
                                        live=live)   # one decode step (one row's features) per row
            else:
                z = blk.invert(z, ctx, extra_of if takes_row_features(blk) else None, live)
        x = torch.zeros(n, self.dim, device=dev, dtype=dtype)
        x[:, self.live_idx] = _pin(torch.where(f.is_wrap, _wrap(z), z * f.sd + f.mu), live)
        if self._frame_rows is not None:   # the draw is a canonical row: back to the presented frame
            x = self._row_turn(x, F, inverse=True)[0]
        return (x, z0) if return_base else x

    def set_bf16(self, on: bool):
        """The transformer conditioners' layers in bf16 (the default) or in the input's precision, as LatentFlow."""
        for blk in self.flow.blocks:
            if isinstance(blk.made, CausalTransformerConditioner):
                blk.made.bf16 = bool(on)

    @contextlib.contextmanager
    def shared_context(self):
        """Within the block each condition tensor's context (_ContextFlow.context_input: the atom encoder and the
        context network) is computed once with gradients and reused, so an energy step that reads the same conditions
        for log q and for the level head encodes them once. The parameters must not change inside the block."""
        self.flow._shared = {}
        try:
            yield
        finally:
            self.flow._shared = None

    def rsample(self, z0, c):
        """The draw sample() makes from base points z0, differentiable in the parameters."""
        f = self.flow
        full, F = f.context_frame(c)
        ctx = full[0]
        live = f.live_rows(z0.shape[0])
        z = _pin(z0, live)
        extra_of = None if f.describer is None else (lambda x: f.row_extra(x, c))
        for blk in reversed(list(f.blocks)):
            z = invert_differentiable(blk, z, ctx, extra_of if takes_row_features(blk) else None, live)
        x = torch.zeros(z0.shape[0], self.dim, device=z0.device, dtype=z0.dtype)
        x[:, self.live_idx] = _pin(torch.where(f.is_wrap, _wrap(z), z * f.sd + f.mu), live)
        if self._frame_rows is not None:
            x = self._row_turn(x, F, inverse=True)[0]
        return x

    def implicit_draw(self, x, c, base_cap: float = 0.0, base_stats=None):
        """x [n, dim] (wrapped, pinned rows) as a tensor whose value is x and whose derivative in the parameters is that
        of the draw rsample makes from its base point z = to_base(x | c) with z held fixed: by the implicit function
        theorem dx/dtheta = -J^-1 dz/dtheta, J = dz/dx [n, d, d] on the live rows (one parallel pass of to_base, its
        Jacobian by one batched backward over the d outputs; pad slots, which rsample pins at 0, carry none, nor does a
        row where J is singular, e.g. a bounded row past its face, where the spline clamps and log q is -inf, nor a
        non-finite row, whose value stays as given so the term drops it). So the
        pathwise term is exact at the row itself (no regeneration error) and costs a parallel pass where rsample runs d
        sequential ones. base_cap > 0: in a backward through the result, each row's cotangent arriving at its base
        point, -J^-T (the row's cotangent on x), is scaled to at most base_cap x the median over the rows that carry one
        (_RowNormCap), so a row whose J is nearly singular cannot dominate the parameter gradient; base_stats (a dict)
        gets that backward's base_top_share (the largest row's share of the squared norms before the cap) and
        base_capped_frac (the share of those rows scaled). Standard frame only (no canonical frame)."""
        if self._frame_rows is not None:
            raise NotImplementedError("implicit_draw with a canonical frame")
        f = self.flow
        n = x.shape[0]
        li = self.live_idx
        fin = torch.isfinite(x).all(-1)                    # a non-finite row would poison every parameter's gradient
        xr = torch.where(fin[:, None], x.detach(), torch.zeros_like(x)).requires_grad_(True)   # (0 x NaN in backward)
        with torch.enable_grad():
            z = self.to_base(xr, c)[0]                                         # [n, d]: graph to x and theta
            d = z.shape[1]
            eye = torch.eye(d, device=z.device, dtype=z.dtype).unsqueeze(1).expand(d, n, d)
            jac, = torch.autograd.grad(z, xr, grad_outputs=eye, retain_graph=True, is_grads_batched=True)
        J = jac[:, :, li].permute(1, 0, 2).detach().double()                  # [n, d (z_k), d (x_j)]
        live = f.live_rows(n)
        dz = z - z.detach()                                                    # value 0, d/dtheta = dz/dtheta at fixed x
        if live is not None:
            both = live.unsqueeze(-1) & live.unsqueeze(-2)
            J = torch.where(both, J, torch.diag_embed((~live).double()))       # identity on pad slots
            dz = _pin(dz, live)
        sign, logabs = torch.linalg.slogdet(J)
        flat = (sign == 0) | ~torch.isfinite(logabs) | ~fin   # e.g. a bounded row past its face (the spline clamps:
        if flat.any():                                     # no derivative; its log q is not finite, so the term drops it)
            J = torch.where(flat[:, None, None], torch.eye(d, dtype=J.dtype, device=J.device), J)
            dz = torch.where(flat[:, None], torch.zeros_like(dz), dz)
        if base_cap > 0:
            dz = _RowNormCap.apply(dz, float(base_cap), base_stats)
        step = torch.linalg.solve(J, -dz.double().unsqueeze(-1)).squeeze(-1).to(x.dtype)   # -J^-1 dz/dtheta, value 0
        out = x.detach().clone()
        out[:, li] = out[:, li] + step
        return out

    def level(self, c):
        """log Z(c) up to the batch's shared level: the head, zero at initialisation. It reads a detached copy of
        the condition features, so its regression trains the head alone and not the atom encoder every flow block
        reads (the invariant models/gfn.py::GFN._condition_flow keeps on the SDE route)."""
        return self.flow.level(self.flow.context_input(c)[1].detach()).squeeze(-1)
