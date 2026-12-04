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
"""
import torch


class SOAP(torch.optim.Optimizer):
    def __init__(self, params, lr=3e-4, betas=(0.95, 0.95), shampoo_beta=None, eps=1e-8, weight_decay=0.0,
                 precondition_frequency=10, max_precond_dim=2048):
        defaults = dict(lr=lr, betas=betas, shampoo_beta=shampoo_beta, eps=eps, weight_decay=weight_decay,
                        precondition_frequency=precondition_frequency, max_precond_dim=max_precond_dim)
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
        mj = m.float() + (1e-6 * float(m.diagonal().mean().clamp_min(1e-30))) * eye
        try:
            return torch.linalg.eigh(mj)[1]
        except RuntimeError:
            try:
                return torch.linalg.eigh(mj.double())[1].float()
            except RuntimeError:
                return prev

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
                    st['useL'] = 1 < n <= g['max_precond_dim']
                    st['useR'] = 1 < m <= g['max_precond_dim']
                    st['L'] = torch.zeros(n, n, device=grad.device) if st['useL'] else None
                    st['R'] = torch.zeros(m, m, device=grad.device) if st['useR'] else None
                    st['QL'] = torch.eye(n, device=grad.device) if st['useL'] else None
                    st['QR'] = torch.eye(m, device=grad.device) if st['useR'] else None
                st['step'] += 1
                t = st['step']
                # second-moment statistics of the raw gradient, and (every k steps, and at the first) their eigenbasis
                if st['useL']:
                    st['L'].mul_(sb).add_(grad @ grad.T, alpha=1 - sb)
                if st['useR']:
                    st['R'].mul_(sb).add_(grad.T @ grad, alpha=1 - sb)
                if t == 1 or t % g['precondition_frequency'] == 0:
                    if st['useL']:
                        st['QL'] = self._eig(st['L'], st['QL'])
                    if st['useR']:
                        st['QR'] = self._eig(st['R'], st['QR'])
                st['exp_avg'].mul_(b1).add_(grad, alpha=1 - b1)
                gp = self._rot(st, grad)
                st['exp_avg_sq'].mul_(b2).addcmul_(gp, gp, value=1 - b2)
                mp = self._rot(st, st['exp_avg'])
                bc1, bc2 = 1 - b1 ** t, 1 - b2 ** t
                upd = self._back(st, (mp / bc1) / ((st['exp_avg_sq'] / bc2).sqrt() + g['eps']))
                if g['weight_decay'] > 0:
                    p.mul_(1 - g['lr'] * g['weight_decay'])
                p.add_(upd.reshape(p.shape).to(p.dtype), alpha=-g['lr'])
        return loss
