"""SOAP: Adam run in the eigenbasis of a Shampoo preconditioner (Vyas et al. 2024, "SOAP: Improving and Stabilizing
Shampoo using Adam"), written compactly for the toy harness (owner, 2026-12-04: a better-conditioned optimiser for
rugged targets with mixed basin widths).

For each 2-D parameter (higher-rank ones are viewed as [first dim, rest]) the optimiser keeps exponential averages of
the gradient's left and right second moments, L = E[G G^T] and R = E[G^T G], and every `precondition_frequency` steps
takes their eigenvectors Q_L, Q_R. Adam's first and second moments then live in that rotated basis: the gradient is
rotated G' = Q_L^T G Q_R, Adam normalises it there, and the update is rotated back, Q_L (m' / sqrt(v')) Q_R^T. Adam
normalises each coordinate; in Shampoo's eigenbasis the coordinates are the directions along which the gradient
actually varies, so the step is conditioned per direction, not per parameter. Sides longer than `max_precond_dim`
(and 1-D parameters) keep the identity, i.e. plain Adam on that side.

Differences from the reference implementation: the eigenbasis is recomputed with a full symmetric eigendecomposition
(the reference uses one power-iteration + QR step) and Adam's second moment is carried across a basis change as is
(the reference re-projects it); both are standard simplifications at these sizes.

Cost options (2026-12-04, step time): precondition_1d=False gives 1-D parameters (biases, norms) plain Adam, as the
reference does by default (True preconditions them with a full [n, n] right-side statistic, the original behaviour
here); refresh='qr' replaces the eigendecomposition after the first by the reference's one power-iteration step with a
QR re-orthonormalisation, columns sorted by the eigenvalue estimates diag(Q^T M Q) (exp_avg_sq permuted to match).

Step order (2026-12-04, as the reference): the first call only accumulates the statistics and takes their eigenbasis
(no parameter update); every later step projects with the basis of EARLIER gradients, then accumulates the new
gradient and refreshes. Projecting a gradient with a basis built from that same gradient nearly diagonalises it, and
Adam's normalisation then turns the rounding-level off-diagonal entries into full +-1 steps (the original first step
here did this: an lr-sized step in effectively random directions).
"""
import torch


class SOAPLoop(torch.optim.Optimizer):
    """The per-parameter reference loop (one set of kernels per tensor); SOAP below batches it by shape."""
    def __init__(self, params, lr=3e-4, betas=(0.95, 0.95), shampoo_beta=None, eps=1e-8, weight_decay=0.0,
                 precondition_frequency=10, max_precond_dim=2048, precondition_1d=True, refresh='eigh'):
        if refresh not in ('eigh', 'qr'):
            raise ValueError(f"refresh {refresh!r}: eigh or qr")
        defaults = dict(lr=lr, betas=betas, shampoo_beta=shampoo_beta, eps=eps, weight_decay=weight_decay,
                        precondition_frequency=precondition_frequency, max_precond_dim=max_precond_dim,
                        precondition_1d=precondition_1d, refresh=refresh)
        super().__init__(params, defaults)

    @staticmethod
    def _as2d(t):
        return t.reshape(t.shape[0], -1) if t.dim() >= 2 else t.reshape(1, -1)

    @staticmethod
    def _eig(m, prev):
        """Eigenvectors of the symmetric PSD statistic m, with a jitter of 1e-6 x its mean diagonal (it is often rank
        deficient: a batch's gradient spans few directions). eigh can still fail to converge in float32 on such a
        matrix: retried in float64, and if that fails too the previous basis is kept."""
        n = m.shape[0]
        eye = torch.eye(n, device=m.device, dtype=torch.float32)
        mj = m.float() + (1e-6 * m.diagonal().mean().clamp_min(1e-30)) * eye   # (no host sync)
        try:
            return torch.linalg.eigh(mj)[1]
        except RuntimeError:
            try:
                return torch.linalg.eigh(mj.double())[1].float()
            except RuntimeError:
                return prev

    @staticmethod
    def _stats(st, grad, sb):
        if st['useL']:
            st['L'].mul_(sb).add_(grad @ grad.T, alpha=1 - sb)
        if st['useR']:
            st['R'].mul_(sb).add_(grad.T @ grad, alpha=1 - sb)

    @staticmethod
    def _qr(m, q):
        """One power-iteration step on the statistic m from the basis q, re-orthonormalised by QR, its columns first
        sorted by the eigenvalue estimates diag(q^T m q) (descending). Returns the new basis and the sort order."""
        order = torch.argsort((q.T @ m @ q).diagonal(), descending=True)
        q = q[:, order]
        return torch.linalg.qr(m @ q)[0], order

    @staticmethod
    def _rot(st, x):
        """Into the eigenbasis: Q_L^T x Q_R (identity on an unpreconditioned side)."""
        if st['useL']:
            x = st['QL'].T @ x
        if st['useR']:
            x = x @ st['QR']
        return x

    @staticmethod
    def _back(st, x):
        """Out of the eigenbasis: Q_L x Q_R^T."""
        if st['useL']:
            x = st['QL'] @ x
        if st['useR']:
            x = x @ st['QR'].T
        return x

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for g in self.param_groups:
            b1, b2 = g['betas']
            sb = g['shampoo_beta'] if g['shampoo_beta'] is not None else b2
            for p in g['params']:
                if p.grad is None:
                    continue
                grad = self._as2d(p.grad.float())
                st = self.state[p]
                n, m = grad.shape
                if not st:
                    st['step'] = 0
                    st['exp_avg'] = torch.zeros_like(grad)
                    st['exp_avg_sq'] = torch.zeros_like(grad)
                    one_d = p.dim() < 2 and not g['precondition_1d']
                    st['useL'] = 1 < n <= g['max_precond_dim'] and not one_d
                    st['useR'] = 1 < m <= g['max_precond_dim'] and not one_d
                    st['L'] = torch.zeros(n, n, device=grad.device) if st['useL'] else None
                    st['R'] = torch.zeros(m, m, device=grad.device) if st['useR'] else None
                    st['QL'] = torch.eye(n, device=grad.device) if st['useL'] else None
                    st['QR'] = torch.eye(m, device=grad.device) if st['useR'] else None
                if st['step'] == 0 and 'started' not in st:   # first call: statistics and basis only, no update
                    st['started'] = True
                    self._stats(st, grad, sb)
                    if st['useL']:
                        st['QL'] = self._eig(st['L'], st['QL'])
                    if st['useR']:
                        st['QR'] = self._eig(st['R'], st['QR'])
                    continue
                st['step'] += 1
                t = st['step']
                st['exp_avg'].mul_(b1).add_(grad, alpha=1 - b1)
                gp = self._rot(st, grad)
                st['exp_avg_sq'].mul_(b2).addcmul_(gp, gp, value=1 - b2)
                mp = self._rot(st, st['exp_avg'])
                bc1, bc2 = 1 - b1 ** t, 1 - b2 ** t
                upd = self._back(st, (mp / bc1) / ((st['exp_avg_sq'] / bc2).sqrt() + g['eps']))
                # then the statistics take this gradient, and every k steps the basis is refreshed
                self._stats(st, grad, sb)
                if t % g['precondition_frequency'] == 0:
                    if g['refresh'] == 'eigh':
                        if st['useL']:
                            st['QL'] = self._eig(st['L'], st['QL'])
                        if st['useR']:
                            st['QR'] = self._eig(st['R'], st['QR'])
                    else:   # 'qr': the second moment follows the new column order
                        if st['useL']:
                            st['QL'], o = self._qr(st['L'], st['QL'])
                            st['exp_avg_sq'] = st['exp_avg_sq'][o]
                        if st['useR']:
                            st['QR'], o = self._qr(st['R'], st['QR'])
                            st['exp_avg_sq'] = st['exp_avg_sq'][:, o]
                if g['weight_decay'] > 0:
                    p.mul_(1 - g['lr'] * g['weight_decay'])
                p.add_(upd.reshape(p.shape).to(p.dtype), alpha=-g['lr'])
        return loss


class SOAP(torch.optim.Optimizer):
    """SOAPLoop's update, batched: parameters with the same [n, m] view (and the same preconditioned sides) are
    stacked, so each group's statistics, rotations and refreshes are single batched kernels. On a small flow the
    per-tensor loop is kernel-launch bound (~1,000 launches a step on the toy flow, ~40 ms of host time against ~5 ms
    of GPU work); this makes it ~10 launches per shape group. Same arguments and the same arithmetic as SOAPLoop
    (checked against it), one parameter group. A parameter without a gradient at the first step is left out
    (never updated); a later missing gradient counts as zero."""

    def __init__(self, params, lr=3e-4, betas=(0.95, 0.95), shampoo_beta=None, eps=1e-8, weight_decay=0.0,
                 precondition_frequency=10, max_precond_dim=2048, precondition_1d=True, refresh='eigh'):
        if refresh not in ('eigh', 'qr'):
            raise ValueError(f"refresh {refresh!r}: eigh or qr")
        defaults = dict(lr=lr, betas=betas, shampoo_beta=shampoo_beta, eps=eps, weight_decay=weight_decay,
                        precondition_frequency=precondition_frequency, max_precond_dim=max_precond_dim,
                        precondition_1d=precondition_1d, refresh=refresh)
        super().__init__(params, defaults)
        if len(self.param_groups) != 1:
            raise ValueError('SOAP (batched) takes one parameter group')
        self.groups, self.t = None, 0

    @staticmethod
    def _view(p):
        return (p.shape[0], p[0].numel()) if p.dim() >= 2 else (1, p.numel())

    def _build(self, g):
        by = {}
        for p in g['params']:
            if p.grad is None or p.numel() == 0:
                continue
            n, m = self._view(p)
            one_d = p.dim() < 2 and not g['precondition_1d']
            useL = 1 < n <= g['max_precond_dim'] and not one_d
            useR = 1 < m <= g['max_precond_dim'] and not one_d
            by.setdefault((n, m, useL, useR), []).append(p)
        self.groups = []
        for (n, m, useL, useR), ps in by.items():
            k, dev = len(ps), ps[0].device
            z = lambda *s: torch.zeros(k, *s, device=dev)
            eye = lambda d: torch.eye(d, device=dev).expand(k, d, d).clone()
            self.groups.append(dict(params=ps, n=n, m=m, useL=useL, useR=useR, exp_avg=z(n, m), exp_avg_sq=z(n, m),
                                    L=z(n, n) if useL else None, R=z(m, m) if useR else None,
                                    QL=eye(n) if useL else None, QR=eye(m) if useR else None))

    @staticmethod
    def _eigb(M, prev):
        """Batched eigenvectors with SOAPLoop._eig's jitter; on a failure, matrix by matrix with its fallbacks."""
        d = M.shape[-1]
        eye = torch.eye(d, device=M.device)
        Mj = M + (1e-6 * M.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-30))[:, None, None] * eye
        try:
            return torch.linalg.eigh(Mj)[1]
        except RuntimeError:
            return torch.stack([SOAPLoop._eig(M[i], prev[i]) for i in range(M.shape[0])])

    @staticmethod
    def _qrb(M, Q):
        """Batched SOAPLoop._qr: columns sorted by diag(Q^T M Q) (descending), one power step, QR."""
        order = torch.argsort((Q.transpose(-1, -2) @ M @ Q).diagonal(dim1=-2, dim2=-1), dim=-1, descending=True)
        Q = torch.gather(Q, 2, order[:, None, :].expand_as(Q))
        return torch.linalg.qr(M @ Q)[0], order

    @staticmethod
    def _statsb(G, grad, sb):
        if G['useL']:
            G['L'].mul_(sb).add_(grad @ grad.transpose(-1, -2), alpha=1 - sb)
        if G['useR']:
            G['R'].mul_(sb).add_(grad.transpose(-1, -2) @ grad, alpha=1 - sb)

    @staticmethod
    def _rot(G, x):
        if G['useL']:
            x = G['QL'].transpose(-1, -2) @ x
        if G['useR']:
            x = x @ G['QR']
        return x

    @staticmethod
    def _back(G, x):
        if G['useL']:
            x = G['QL'] @ x
        if G['useR']:
            x = x @ G['QR'].transpose(-1, -2)
        return x

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        g = self.param_groups[0]
        if self.groups is None:
            self._build(g)
        first = self.t == 0 and not getattr(self, '_started', False)
        self._started = True
        if not first:
            self.t += 1
        t = self.t
        b1, b2 = g['betas']
        sb = g['shampoo_beta'] if g['shampoo_beta'] is not None else b2
        for G in self.groups:
            ps, n, m = G['params'], G['n'], G['m']
            grad = torch.stack([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(n, m).float()
                                for p in ps])
            if first:   # statistics and basis only, no update
                self._statsb(G, grad, sb)
                if G['useL']:
                    G['QL'] = self._eigb(G['L'], G['QL'])
                if G['useR']:
                    G['QR'] = self._eigb(G['R'], G['QR'])
                continue
            G['exp_avg'].mul_(b1).add_(grad, alpha=1 - b1)
            gp = self._rot(G, grad)
            G['exp_avg_sq'].mul_(b2).addcmul_(gp, gp, value=1 - b2)
            mp = self._rot(G, G['exp_avg'])
            upd = self._back(G, (mp / (1 - b1 ** t)) / ((G['exp_avg_sq'] / (1 - b2 ** t)).sqrt() + g['eps']))
            self._statsb(G, grad, sb)
            if t % g['precondition_frequency'] == 0:
                if g['refresh'] == 'eigh':
                    if G['useL']:
                        G['QL'] = self._eigb(G['L'], G['QL'])
                    if G['useR']:
                        G['QR'] = self._eigb(G['R'], G['QR'])
                else:
                    if G['useL']:
                        G['QL'], o = self._qrb(G['L'], G['QL'])
                        G['exp_avg_sq'] = torch.gather(G['exp_avg_sq'], 1, o[:, :, None].expand_as(G['exp_avg_sq']))
                    if G['useR']:
                        G['QR'], o = self._qrb(G['R'], G['QR'])
                        G['exp_avg_sq'] = torch.gather(G['exp_avg_sq'], 2, o[:, None, :].expand_as(G['exp_avg_sq']))
            if g['weight_decay'] > 0:
                torch._foreach_mul_(ps, 1 - g['lr'] * g['weight_decay'])
            torch._foreach_add_(ps, [u.reshape(p.shape).to(p.dtype) for u, p in zip(upd.unbind(0), ps)],
                                alpha=-g['lr'])
        return loss
