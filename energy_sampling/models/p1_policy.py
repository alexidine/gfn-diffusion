"""An order-free SDE policy over P1 boxes of N molecules (docs/wiki/p1-boxes.md).

THE STATE is the trainer's raw crystal latent at Z' = N (docs/wiki/latent-dimension-structure.md): rows 0:6 the cell,
then N centroid triplets, then N orientation triplets (theta, phi, r). A centroid row has latent period 2 (one
traverse of the P1 box) and a phi row is an angle; `P1Layout` names the rows.

ONE NETWORK, ONE COPY PER MOLECULE. Every molecule is read by the same weights: a token per molecule from its
orientation (the rotation matrix its latent encodes), its hand and the shared context (cell latent, time, condition).
Tokens exchange messages by attention over the set; the attention logits carry a bias from each pair's centroid
DIFFERENCE, as periodic features. Each token's head gives that molecule's drift (centroid and orientation, mean and
log-variance); the cell's drift is a head over the MEAN of every molecule's cell contribution and the context, so all
molecules contribute to it.

WHAT THIS GIVES BY CONSTRUCTION, and the tests check:
  * permuting the molecules permutes their outputs and leaves the cell's unchanged (no positional encoding, no read
    of the storage order);
  * translating every centroid by one vector changes nothing (only differences enter), and moving one centroid by a
    full period changes nothing (periodic features);
  * with zero_init the heads start at zero: mean 0 and log-variance 0, so GFN's own variance baseline sets the first
    steps.

NOT HERE: a learned backward policy of the same shape, pinning one molecule, reading atoms (a trunk), or any
cell-metric pair feature (Cartesian distances need the molecule radius the length rows are normalised by). The output
is GFN's contiguous blocks [mean(dim) | logvar(dim)] in the latent's own row order (GFN.split_params), behind GFN's
wants_raw_state path; DPLR is not supported (GFN refuses it on that path).
"""
from typing import Optional

import math
import torch
from torch import nn

#: latent period of a centroid row: latent x maps to the fractional coordinate x / 2 + 1 / 2 in a P1 box
CENTROID_PERIOD = 2.0


class P1Layout:
    """Row slices of the Z' = N crystal latent: cell 0:6, centroids 6:6+3N, orientations 6+3N:6+6N."""

    def __init__(self, n_molecules: int):
        self.n = int(n_molecules)
        self.dim = 6 + 6 * self.n

    def split(self, state: torch.Tensor):
        """(cell [B, 6], centroid [B, N, 3], orientation [B, N, 3]) of state [B, dim]."""
        b = state.shape[0]
        return (state[:, :6], state[:, 6:6 + 3 * self.n].reshape(b, self.n, 3),
                state[:, 6 + 3 * self.n:].reshape(b, self.n, 3))

    def join(self, cell: torch.Tensor, centroid: torch.Tensor, orientation: torch.Tensor) -> torch.Tensor:
        """[B, dim] from cell [B, 6], centroid [B, N, 3] and orientation [B, N, 3]."""
        b = cell.shape[0]
        return torch.cat([cell, centroid.reshape(b, -1), orientation.reshape(b, -1)], dim=-1)

    def periodic_rows(self) -> list:
        """[dim] bool: the centroid rows and each molecule's phi row."""
        out = [False] * self.dim
        for i in range(3 * self.n):
            out[6 + i] = True
        for i in range(self.n):
            out[6 + 3 * self.n + 3 * i + 1] = True
        return out


def orientation_features(orientation: torch.Tensor) -> torch.Tensor:
    """[B, N, 9] the rotation matrices the orientation latents [B, N, 3] encode (MXtalTools lat2sph_rotvec,
    sph2cart_rotvec, rotvec2rotmat), flattened row by row."""
    from mxtaltools.common.geometry_utils import lat2sph_rotvec, rotvec2rotmat, sph2cart_rotvec
    b, n, _ = orientation.shape
    rv = sph2cart_rotvec(lat2sph_rotvec(orientation.reshape(-1, 3), 1))
    return rotvec2rotmat(rv).reshape(b, n, 9)


def pair_features(centroid: torch.Tensor) -> torch.Tensor:
    """[B, N, N, 6] sin and cos of 2 pi times the fractional centroid differences f_j - f_i (f = x / 2 per row):
    periodic in each centroid and blind to a common translation."""
    d = (centroid[:, None, :, :] - centroid[:, :, None, :]) * (2 * math.pi / CENTROID_PERIOD)
    return torch.cat([torch.sin(d), torch.cos(d)], dim=-1)


def _mlp(i: int, h: int, o: int, layers: int = 2) -> nn.Sequential:
    mods, d = [], i
    for _ in range(layers - 1):
        mods += [nn.Linear(d, h), nn.SiLU()]
        d = h
    mods.append(nn.Linear(d, o))
    return nn.Sequential(*mods)


class _Block(nn.Module):
    """Pre-norm attention over the molecules with a per-head pair bias, then a per-token feed-forward."""

    def __init__(self, hidden: int, heads: int):
        super().__init__()
        if hidden % heads:
            raise ValueError(f'hidden {hidden} is not a multiple of heads {heads}')
        self.heads, self.dh = heads, hidden // heads
        self.norm1, self.norm2 = nn.LayerNorm(hidden), nn.LayerNorm(hidden)
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.out = nn.Linear(hidden, hidden)
        self.ff = _mlp(hidden, 2 * hidden, hidden)

    def forward(self, tok: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        b, n, h = tok.shape
        q, k, v = self.qkv(self.norm1(tok)).reshape(b, n, 3, self.heads, self.dh).unbind(2)
        logits = torch.einsum('bihd,bjhd->bhij', q, k) / math.sqrt(self.dh) + bias.permute(0, 3, 1, 2)
        att = torch.softmax(logits, dim=-1)
        msg = torch.einsum('bhij,bjhd->bihd', att, v).reshape(b, n, h)
        tok = tok + self.out(msg)
        return tok + self.ff(self.norm2(tok))


class P1SetPolicy(nn.Module):
    """forward(state [B, 6 + 6N], t_emb [B, t_dim], cond [B, cond_dim] or None, hands [B, N] or None) ->
    [B, 2 (6 + 6N)]: GFN's [mean | logvar] blocks. hands default to +1, cond to nothing (cond_dim 0)."""

    #: GFN.predict_next_state hands this policy the raw latent, not the state embedding
    wants_raw_state = True

    def __init__(self, n_molecules: int, t_dim: int, cond_dim: int = 0, hidden: int = 64, heads: int = 4,
                 layers: int = 3, zero_init: bool = True):
        super().__init__()
        self.layout = P1Layout(n_molecules)
        self.dim, self.n, self.cond_dim = self.layout.dim, self.layout.n, int(cond_dim)
        self.ctx = _mlp(6 + t_dim + self.cond_dim, hidden, hidden)
        self.token = _mlp(9 + 1 + hidden, hidden, hidden)
        self.pair = _mlp(6, hidden, heads * layers)
        self.blocks = nn.ModuleList([_Block(hidden, heads) for _ in range(layers)])
        self.heads, self.n_layers = heads, layers
        self.mol_head = _mlp(2 * hidden, hidden, 12)       # centroid 3 + orientation 3, mean and logvar
        self.cell_part = _mlp(hidden, hidden, hidden)       # each molecule's contribution to the cell
        self.cell_head = _mlp(2 * hidden, hidden, 12)      # cell 6, mean and logvar
        if zero_init:
            for head in (self.mol_head, self.cell_head):
                nn.init.zeros_(head[-1].weight)
                nn.init.zeros_(head[-1].bias)

    def forward(self, state: torch.Tensor, t_emb: torch.Tensor, cond: Optional[torch.Tensor] = None,
                hands: Optional[torch.Tensor] = None) -> torch.Tensor:
        if state.shape[-1] != self.dim:
            raise ValueError(f'state has {state.shape[-1]} rows, expected {self.dim} (N = {self.n})')
        b = state.shape[0]
        cell, cen, ori = self.layout.split(state)
        if hands is None:
            hands = state.new_ones(b, self.n)
        if cond is None:
            if self.cond_dim:
                raise ValueError(f'this policy was built for a {self.cond_dim}-wide condition and got none')
            cond = state.new_zeros(b, 0)
        ctx = self.ctx(torch.cat([cell, t_emb, cond], dim=-1))                              # [B, H]
        tok = self.token(torch.cat([orientation_features(ori), hands.to(state.dtype)[..., None],
                                    ctx[:, None].expand(-1, self.n, -1)], dim=-1))          # [B, N, H]
        bias = self.pair(pair_features(cen)).reshape(b, self.n, self.n, self.n_layers, self.heads)
        for i, block in enumerate(self.blocks):
            tok = block(tok, bias[..., i, :])
        mol = self.mol_head(torch.cat([tok, ctx[:, None].expand(-1, self.n, -1)], dim=-1))  # [B, N, 12]
        cell_out = self.cell_head(torch.cat([self.cell_part(tok).mean(1), ctx], dim=-1))  # [B, 12]
        mean = self.layout.join(cell_out[:, :6], mol[..., 0:3], mol[..., 3:6])
        logvar = self.layout.join(cell_out[:, 6:], mol[..., 6:9], mol[..., 9:12])
        return torch.cat([mean, logvar], dim=-1)
