"""SOAP for the crystal trainer: Adam run in the eigenbasis of a Shampoo preconditioner (Vyas et al. 2024, "SOAP:
Improving and Stabilizing Shampoo using Adam"), ported from the toy ladder's batched optimiser
(analysis/toy_ladder/soap.py, class SOAP). The update arithmetic is the toy's, line for line; what is added here is
what the crystal trainer's optimizer handling needs (`optimizer: soap`, train.py::Modeller.init_schedulers_optimizers).

The update, per preconditioned parameter (higher-rank ones viewed as [first dim, rest], 1-D ones as [1, n]): exponential
averages of the gradient's left and right second moments, L = E[G G^T] and R = E[G^T G], averaged at shampoo_beta (None
= beta2); their eigenbases Q_L, Q_R, refreshed every `precondition_frequency` steps by a full symmetric
eigendecomposition ('eigh') or, after the first, by one power-iteration step re-orthonormalised by QR ('qr', columns
sorted by diag(Q^T M Q), Adam's second moment permuted to match). Adam's moments live in the rotated basis: G' = Q_L^T G
Q_R, update = Q_L (m' / (sqrt(v') + eps)) Q_R^T with Adam's bias corrections, applied as p -= lr x update. A side longer
than `max_precond_dim`, or of length 1, keeps the identity; with precondition_1d false a 1-D parameter keeps the
identity on both sides (plain Adam-in-SOAP, with SOAP's step order). The first call for a parameter only accumulates
its statistics and takes their basis (no update); every later step projects with the basis of EARLIER gradients, then
accumulates the new gradient and refreshes. weight_decay > 0 is decoupled: p *= 1 - lr x weight_decay before the
update. Parameters of one [n, m] view (and the same preconditioned sides) are stacked into one batch.

Additions over the toy class, none of which changes the arithmetic of a parameter that has a gradient at its group's
first step:
  * several parameter groups, each read for lr, betas, eps, weight_decay and the SOAP settings at every step (the LR
    controller writes param_group['lr']); a batch never spans two groups;
  * groups with `precondition: False` are stepped by torch.optim.Adam over the same group dict and the same
    `self.state` (so they behave exactly as torch Adam, and their state is in this optimizer's state_dict); their
    unstated keys take Adam's defaults (betas 0.9 / 0.999), not SOAP's. The crystal trainer's Z head (flow_model)
    group of optimizers['fused'] is such a group;
  * a parameter with no gradient at its group's first step is not left out for good (the toy's rule): it starts its
    own batch, with its own step count and its own statistics-only first call, at the first step it has a gradient.
    As in the toy, a parameter already in a batch whose gradient is missing at a later step steps with a zero
    gradient (its moments decay and the step continues from them) while any parameter of its batch has one; a batch
    in which no parameter has a gradient is skipped whole, as torch Adam skips a grad=None parameter (no clock
    advance, no moment or statistics update, no movement). The toy never meets that case (its Z head has its own
    optimizer); the crystal trainer does, in the Z-only steps on optimizers['fused'] (z_calibration);
  * state_dict / load_state_dict round-trip the batched state: each parameter's slice is stored under its parameter
    index (exp_avg at the parameter's shape; exp_avg_sq, L, R, QL, QR as [n, m], [n, n], [m, m] slices in their live
    memory layout; soap_step; soap_cohort, the batch it was built in) and the batches are rebuilt on load in that
    layout, so a resumed run continues bit for bit. A state whose groups carry no
    `precondition` key (an Adam optimizer's) is refused with ValueError. The preconditioned groups' SOAP settings
    (SOAP.SETTINGS) stay the constructed ones across a load -- torch's load would replace them with the saved ones --
    and a saved value that differs is printed; lr and weight_decay load as torch loads them.
"""
import torch


class SOAP(torch.optim.Optimizer):
    """The toy ladder's batched SOAP (analysis/toy_ladder/soap.py::SOAP) over one or more parameter groups, with
    `precondition: False` groups on torch Adam (see the module docstring). `adam_kwargs` go to that Adam's
    constructor (e.g. {'fused': True} on CUDA)."""

    # the per-group SOAP settings a load keeps at this optimizer's values (load_state_dict)
    SETTINGS = ('betas', 'shampoo_beta', 'eps', 'precondition_frequency', 'max_precond_dim', 'precondition_1d',
                'refresh')

    def __init__(self, params, lr=3e-4, betas=(0.95, 0.95), shampoo_beta=None, eps=1e-8, weight_decay=0.0,
                 precondition_frequency=10, max_precond_dim=2048, precondition_1d=True, refresh='eigh',
                 adam_kwargs=None):
        if refresh not in ('eigh', 'qr'):
            raise ValueError(f"refresh {refresh!r}: eigh or qr")
        groups = list(params)
        if groups and not isinstance(groups[0], dict):
            groups = [{'params': groups}]
        groups = [dict(g) for g in groups]
        plain = [g for g in groups if g.get('precondition', True) is False]
        self._adam = None
        if plain:
            # Adam builds these groups from what the caller stated, so every key it reads is present at Adam's value
            self._adam = torch.optim.Adam([{k: v for k, v in g.items() if k != 'precondition'} for g in plain],
                                          lr=lr, **(adam_kwargs or {}))
            built = iter(self._adam.param_groups)
            groups = [dict(next(built), precondition=False) if g.get('precondition', True) is False else g
                      for g in groups]
        defaults = dict(lr=lr, betas=betas, shampoo_beta=shampoo_beta, eps=eps, weight_decay=weight_decay,
                        precondition_frequency=precondition_frequency, max_precond_dim=max_precond_dim,
                        precondition_1d=precondition_1d, refresh=refresh, precondition=True)
        super().__init__(groups, defaults)
        for g in self.param_groups:
            if g['precondition'] is not False and g['refresh'] not in ('eigh', 'qr'):
                raise ValueError(f"refresh {g['refresh']!r}: eigh or qr")
        self._link_adam()
        self.batches = []     # the toy's shape groups, each also carrying its param-group index, cohort and clock
        self._built = set()   # id() of every parameter in a batch
        self._cohorts = 0

    def _link_adam(self):
        """The Adam stepping the plain groups reads this optimizer's group dicts and state (re-linked after a load,
        which replaces both)."""
        if self._adam is not None:
            self._adam.param_groups = [g for g in self.param_groups if g['precondition'] is False]
            self._adam.state = self.state

    @staticmethod
    def _view(p):
        return (p.shape[0], p[0].numel()) if p.dim() >= 2 else (1, p.numel())

    def _build(self, gi, g, params):
        """New batches for `params` (all with a gradient now), one per [n, m] view and preconditioned sides, sharing a
        new cohort id; the toy's SOAP._build."""
        by = {}
        for p in params:
            n, m = self._view(p)
            one_d = p.dim() < 2 and not g['precondition_1d']
            useL = 1 < n <= g['max_precond_dim'] and not one_d
            useR = 1 < m <= g['max_precond_dim'] and not one_d
            by.setdefault((n, m, useL, useR), []).append(p)
        cohort, self._cohorts = self._cohorts, self._cohorts + 1
        for (n, m, useL, useR), ps in by.items():
            k, dev = len(ps), ps[0].device
            z = lambda *s: torch.zeros(k, *s, device=dev)
            eye = lambda d: torch.eye(d, device=dev).expand(k, d, d).clone()
            self.batches.append(dict(gi=gi, cohort=cohort, t=0, started=False,
                                     params=ps, n=n, m=m, useL=useL, useR=useR, exp_avg=z(n, m), exp_avg_sq=z(n, m),
                                     L=z(n, n) if useL else None, R=z(m, m) if useR else None,
                                     QL=eye(n) if useL else None, QR=eye(m) if useR else None))
            self._built.update(id(p) for p in ps)

    @staticmethod
    def _eig(m, prev):
        """Eigenvectors of the symmetric PSD statistic m, with a jitter of 1e-6 x its mean diagonal; eigh retried in
        float64 on a failure, and the previous basis kept if that fails too (the toy's SOAPLoop._eig)."""
        n = m.shape[0]
        eye = torch.eye(n, device=m.device, dtype=torch.float32)
        mj = m.float() + (1e-6 * m.diagonal().mean().clamp_min(1e-30)) * eye
        try:
            return torch.linalg.eigh(mj)[1]
        except RuntimeError:
            try:
                return torch.linalg.eigh(mj.double())[1].float()
            except RuntimeError:
                return prev

    @classmethod
    def _eigb(cls, M, prev):
        """Batched eigenvectors with _eig's jitter; on a failure, matrix by matrix with its fallbacks."""
        d = M.shape[-1]
        eye = torch.eye(d, device=M.device)
        Mj = M + (1e-6 * M.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-30))[:, None, None] * eye
        try:
            return torch.linalg.eigh(Mj)[1]
        except RuntimeError:
            return torch.stack([cls._eig(M[i], prev[i]) for i in range(M.shape[0])])

    @staticmethod
    def _qrb(M, Q):
        """Columns sorted by diag(Q^T M Q) (descending), one power step, QR."""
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
        for gi, g in enumerate(self.param_groups):
            if g['precondition'] is False:
                continue
            new = [p for p in g['params'] if p.grad is not None and p.numel() > 0 and id(p) not in self._built]
            if new:
                self._build(gi, g, new)
        for G in self.batches:
            if all(p.grad is None for p in G['params']):
                # no gradient anywhere in the batch (a Z-only step on optimizers['fused']): left untouched, as torch
                # Adam leaves a grad=None parameter -- no clock advance, no moment or statistics decay, no movement
                continue
            g = self.param_groups[G['gi']]
            first = G['t'] == 0 and not G['started']
            G['started'] = True
            if not first:
                G['t'] += 1
            t = G['t']
            b1, b2 = g['betas']
            sb = g['shampoo_beta'] if g['shampoo_beta'] is not None else b2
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
        if self._adam is not None:
            self._adam.step()
        return loss

    # -- state ---------------------------------------------------------------------------------------------------------

    def state_dict(self):
        """torch's state_dict, with each batched parameter's slice stored as that parameter's state (exp_avg at the
        parameter's shape, exp_avg_sq, and L / R / QL / QR where that side is preconditioned, soap_step,
        soap_cohort); the plain (Adam) groups' state as torch Adam stores it."""
        sliced = {}
        for G in self.batches:
            for i, p in enumerate(G['params']):
                # exp_avg first and at the parameter's shape (checkpointing._grown_optimizer_state reads the first
                # shaped entry as the parameter's shape); the rest as their batch slices, strides kept by the copy
                # (to() preserves a dense tensor's layout): eigh / qr return column-major bases, and a restored basis
                # of another layout changes the matmul kernels' rounding, so a resumed run would drift from the
                # uninterrupted one in the last bits. Copied to the CPU, not cloned on the parameter's device: a
                # clone of every slice doubled the state on the GPU at each checkpoint save and ran out of memory
                # under a cuda_memory_fraction cap (2026-12-12); torch's load casts each entry back to its parameter's
                # device
                cpu = lambda t: t.detach().to('cpu', copy=True)
                e = {'exp_avg': cpu(G['exp_avg'][i].reshape(p.shape)), 'exp_avg_sq': cpu(G['exp_avg_sq'][i])}
                for k in ('L', 'R', 'QL', 'QR'):
                    if G[k] is not None:
                        e[k] = cpu(G[k][i])
                e['soap_step'], e['soap_cohort'] = int(G['t']), int(G['cohort'])
                sliced[p] = e
        self.state.update(sliced)
        try:
            return super().state_dict()
        finally:
            for p in sliced:
                self.state.pop(p, None)

    @staticmethod
    def _restack(ts):
        """The per-parameter slices stacked into one batch tensor with the slices' own layout (a column-major basis
        comes back column-major), as the live batch held them."""
        t0 = ts[0]
        out = torch.empty_strided((len(ts),) + tuple(t0.shape), (t0.numel(),) + tuple(t0.stride()),
                                  dtype=t0.dtype, device=t0.device)
        for i, t in enumerate(ts):
            out[i].copy_(t)
        return out

    def load_state_dict(self, state_dict):
        """Refuses (ValueError) a state whose groups are not this optimizer's SOAP / plain pattern -- an Adam
        optimizer's state carries no `precondition` key -- before anything is loaded; else torch's load, then the
        batches rebuilt from the per-parameter slices."""
        saved = [g.get('precondition') for g in state_dict['param_groups']]
        live = [g['precondition'] for g in self.param_groups]
        if any(s is None for s in saved):
            raise ValueError('optimizer state is not a SOAP state (its groups carry no precondition key)')
        if [s is False for s in saved] != [s is False for s in live]:
            raise ValueError(f'SOAP state with plain (Adam) groups at {saved}, this optimizer at {live}')
        own = {gi: {k: g[k] for k in self.SETTINGS} for gi, g in enumerate(self.param_groups)
               if g['precondition'] is not False}
        super().load_state_dict(state_dict)
        # torch's load replaces each group's settings with the saved ones; the SOAP settings stay this optimizer's
        # (the run's `soap` block), and a saved value that differs is printed
        changed = set()
        tup = lambda x: tuple(x) if isinstance(x, list) else x
        for gi, kept in own.items():
            g = self.param_groups[gi]
            for k, v in kept.items():
                was = tup(g[k])
                if was != tup(v):
                    changed.add(f"{k} {was!r} -> {v!r}")
                g[k] = v
        if changed:
            print('SOAP load: settings saved in the checkpoint replaced by this run\'s soap block: '
                  + ', '.join(sorted(changed))
                  + ('; max_precond_dim / precondition_1d apply to parameters first stepped after the load, the '
                     'restored batches keep their saved preconditioned sides'
                     if any(c.startswith(('max_precond_dim', 'precondition_1d')) for c in changed) else ''),
                  flush=True)
        self._link_adam()
        self.batches, self._built, cohorts = [], set(), 0
        for gi, g in enumerate(self.param_groups):
            if g['precondition'] is False:
                continue
            by = {}
            for p in g['params']:
                e = self.state.pop(p, None)
                if not e or 'soap_cohort' not in e:
                    continue
                n, m = self._view(p)
                by.setdefault((int(e['soap_cohort']), n, m, 'L' in e, 'R' in e), []).append((p, e))
            for (c, n, m, useL, useR), pe in by.items():
                stack = lambda k, *s: self._restack([e[k].reshape(*s).float() for _, e in pe])
                self.batches.append(dict(gi=gi, cohort=c, t=int(pe[0][1]['soap_step']), started=True,
                                         params=[p for p, _ in pe], n=n, m=m, useL=useL, useR=useR,
                                         exp_avg=stack('exp_avg', n, m), exp_avg_sq=stack('exp_avg_sq', n, m),
                                         L=stack('L', n, n) if useL else None, R=stack('R', m, m) if useR else None,
                                         QL=stack('QL', n, n) if useL else None,
                                         QR=stack('QR', m, m) if useR else None))
                self._built.update(id(p) for p, _ in pe)
                cohorts = max(cohorts, c + 1)
        self._cohorts = cohorts
