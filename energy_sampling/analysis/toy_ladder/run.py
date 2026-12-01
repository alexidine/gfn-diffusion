"""One arm of the toy convergence ladder (docs/design/toy_convergence_ladder.md): a conditional autoregressive spline
flow fitted to a target with an exact log Z(c), by MLE on noised anchors and then TB, in a thin loop (not train.py).

    python -u analysis/toy_ladder/run.py --name r0_box --battery rung0 [key=value ...]     (from energy_sampling/)

Real pieces (see START-UP below for how they are loaded): the flow (models/spline_flow.py::ConditionalLatentFlow with its _ContextMADE conditioner and
the level head), the losses (gflownet_losses.py::condition_grouped_empirical_z, ::pooled_condition_vargrad) and the LR
schedule shapes (controller.py::lr_schedule_value over {to, steps, kind} segments). The target is target.py.

Protocol. Anchors (owner's recipe): n_cond training conditions and n_held held-out ones; m_s exact draws per condition,
each kicked `kicks` times by N(0, noise^2) (wrapped / reflected); the kicked rows are the stored rows. MLE on the
training conditions' stored rows until the held-out conditions' stored-row NLL has not improved by mle_tol nats for
mle_patience evaluations (bounded by mle_max steps), then TB for tb_steps. MLE's LR ramps geometrically
from lr_from x mle_lr to mle_lr over mle_ramp steps and holds. The MLE -> TB switch (`switch`):
  fresh  (default) the loss changes abruptly, so TB starts afresh: a new Adam, its LR ramping geometrically from
         lr_from x tb_lr to tb_lr over tb_ramp steps (owner, 2026-11-30: with no tween, a fresh low LR)
  tween  no abrupt change: MLE's Adam carries on, its LR moving geometrically from MLE's last LR to tb_lr over
         tb_ramp steps, and the loss is (1 - a) x MLE NLL (mle_batch stored rows) + a x TB loss with a rising linearly
         from 0 to 1 over tween_steps
Either way TB then holds tb_lr and with tb_decay_steps ends on a cosine decay to tb_lr_end x tb_lr. The run also stops at
max_minutes of wall time (a bound, recorded as `stopped`).

TB losses (`loss`), each step on conds_per_step training conditions with fwd_per_cond draws of q and bwd_per_cond
stored rows each (log P_B = 0; log P_F = log q(x | c); log R exact):
  vargrad  condition-grouped VarGrad on the draws alone (condition_grouped_empirical_z, centre in the graph)
  pooled   pooled VarGrad over draws + stored rows (pooled_condition_vargrad, `center`, stored share set by the counts)
  tb       per-row TB against the level head, (head(c) + log q - log R) through a huber of knee `beta`
The level head is trained in every TB loss: in `tb` by the loss itself, otherwise regressed (huber) onto each
condition's log-mean-exp of the draws' log R - log q (detached).

Readouts, at every eval and at the end, on training and held-out conditions (eval_conds of each, eval_samples draws):
KL(p||q) (exact draws of p), KL(q||p), ESS share, log Z error of the importance estimate and of the head, each true
mode's mass under q against p (soft assignment by p's responsibilities), split by whether the anchors drew from that
mode. Written to <out>/metrics.jsonl (one line per eval) and <out>/summary.json; out defaults to
D:/crystal_datasets/local_runs/toy_ladder/<battery>/<name>/. No checkpoints."""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ES = os.path.dirname(os.path.dirname(HERE))
for p in (os.path.dirname(ES), ES, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import ast  # noqa: E402
import builtins  # noqa: E402
import types  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from controller import lr_schedule_value  # noqa: E402
from protocol import HEAD_CENTERS, POOLED_CENTERS  # noqa: E402
from target import MixtureTarget  # noqa: E402

# START-UP. Importing the real modules the usual way costs ~25 s, none of it used here: models/__init__.py runs
# `from .gfn import *`, and gflownet_losses.py's top-level imports (buffer -> utils -> mxtaltools data classes) pull in
# fairchem, MACE, wandb and torch_geometric. So: (1) `models` is registered as a bare package over its directory, so
# `models.spline_flow` runs that file alone (its own imports, energies.*, are light); (2) the two losses are compiled
# verbatim from gflownet_losses.py's source (same file name and line numbers in tracebacks) into a namespace holding
# exactly the module-level names they read; a name they read that is not supplied raises here, not mid-run.
if 'models' not in sys.modules:
    _pkg = types.ModuleType('models')
    _pkg.__path__ = [os.path.join(ES, 'models')]
    sys.modules['models'] = _pkg
from models.spline_flow import ConditionalLatentFlow  # noqa: E402


def _lift(path, names, env):
    tree = ast.parse(open(path, encoding='utf-8').read(), path)
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes} != set(names):
        raise ImportError(f'{path}: missing {set(names) - {n.name for n in nodes}}')
    local = set(names)
    for n in nodes:
        for s in ast.walk(n):
            if isinstance(s, ast.arg):
                local.add(s.arg)
            elif isinstance(s, ast.Name) and not isinstance(s.ctx, ast.Load):
                local.add(s.id)
            elif isinstance(s, ast.FunctionDef):
                local.add(s.name)
    free = {s.id for n in nodes for s in ast.walk(n) if isinstance(s, ast.Name) and isinstance(s.ctx, ast.Load)}
    missing = free - local - set(env) - set(dir(builtins))
    if missing:
        raise ImportError(f'{path}: {sorted(names)} read module names not supplied: {sorted(missing)}')
    ns = dict(env)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), path, 'exec'), ns)
    return [ns[k] for k in names]


condition_grouped_empirical_z, pooled_condition_vargrad = _lift(
    os.path.join(ES, 'gflownet_losses.py'), ['condition_grouped_empirical_z', 'pooled_condition_vargrad'],
    dict(math=math, np=np, torch=torch, F=F, POOLED_CENTERS=POOLED_CENTERS, HEAD_CENTERS=HEAD_CENTERS))

DEFAULTS = dict(
    seed=0,
    # target (target.py)
    N=1, kinds='b', d_c=1, M=1, sigma=0.15, smooth=1.0, mode_amp=0.6, weight_spread=0.0, level_amp=2.0, n_feat=16,
    target_seed=0,
    # anchors
    n_cond=64, n_held=32, m_s=32, kicks=4, noise=0.05,
    # flow
    blocks=2, bins=8, hidden=64, depth=2, context_dim=32, context_hidden=64, level_hidden=64,
    # MLE
    mle_lr=1e-3, mle_batch=512, mle_max=4000, mle_min=200, mle_eval_every=100, mle_patience=5, mle_tol=1e-3,
    mle_ramp=200, lr_from=0.01,
    # TB
    loss='pooled', center='mean', beta=10.0, tb_steps=3000, tb_lr=3e-4, tb_ramp=500, tb_decay_steps=0,
    tb_lr_end=0.1, conds_per_step=16, fwd_per_cond=16, bwd_per_cond=4, head_lr=3e-3, switch='fresh', tween_steps=500,
    # eval / bounds
    eval_every=250, eval_conds=64, eval_samples=1024, kl_bar=0.001, kl_bar_loose=0.01, max_minutes=10.0, mem_frac=0.06, device='cuda',
)


def lme(v, dim=-1):
    return torch.logsumexp(v, dim) - math.log(v.shape[dim])


def schedule(lr, ramp, lr_from, hold_steps=None, decay_steps=0, lr_end=1.0):
    """{to, steps, kind} segments (controller.py's shapes) as multipliers on lr: a geometric ramp from lr_from, a hold,
    and optionally a cosine decay to lr_end."""
    seg = [{'to': lr_from, 'steps': 0, 'kind': 'hold'}, {'to': 1.0, 'steps': int(ramp), 'kind': 'geometric'}]
    if decay_steps:
        seg += [{'to': 1.0, 'steps': int(hold_steps), 'kind': 'hold'},
                {'to': lr_end, 'steps': int(decay_steps), 'kind': 'cosine'}]
    else:
        seg += [{'to': 1.0, 'steps': None, 'kind': 'hold'}]
    return seg


class Arm:
    def __init__(self, cfg):
        self.cfg = c = cfg
        self.dev = torch.device(c['device'])
        if self.dev.type == 'cuda':
            torch.cuda.set_per_process_memory_fraction(float(c['mem_frac']), self.dev.index or 0)
        torch.manual_seed(c['seed'])
        self.gen = torch.Generator(device=self.dev).manual_seed(c['seed'] + 1)
        self.t = MixtureTarget(N=c['N'], kinds=c['kinds'], d_c=c['d_c'], M=c['M'], sigma=c['sigma'],
                               smooth=c['smooth'], mode_amp=c['mode_amp'], weight_spread=c['weight_spread'],
                               level_amp=c['level_amp'], n_feat=c['n_feat'], seed=c['target_seed'], device=self.dev)
        self.C = self.t.sample_conditions(c['n_cond'], seed=1000 + c['target_seed'])
        self.Ch = self.t.sample_conditions(c['n_held'], seed=2000 + c['target_seed'])
        self.X, self.cid, self.cov = self._anchors(self.C)
        self.Xh, self.cidh, self.covh = self._anchors(self.Ch)
        kinds = self.t.kinds
        self.flow = ConditionalLatentFlow(
            dim=c['N'], wrap_mask=[k == 'c' for k in kinds], dead_rows=(), cond_dim=c['d_c'],
            context_dim=c['context_dim'], context_hidden=c['context_hidden'], n_blocks=c['blocks'], n_bins=c['bins'],
            hidden=(c['hidden'],) * c['depth'], bound=5.0, seed=c['seed'],
            bounded_rows=[i for i, k in enumerate(kinds) if k == 'b'], level_hidden=c['level_hidden']).to(self.dev)
        self.flow.flow.set_condition_scaler(self.C.float())
        self.head_params = list(self.flow.flow.level.parameters())
        hp = {id(p) for p in self.head_params}
        self.flow_params = [p for p in self.flow.parameters() if id(p) not in hp]
        self.step, self.phase, self.t0 = 0, 'mle', time.time()
        self.records, self.first_bar = [], {}

    def _anchors(self, C):
        """Stored rows of the conditions C: m_s exact draws each, each kicked `kicks` times. (x [n, N] float32,
        condition index [n], covered [n_cond, M]: the modes the draws came from)."""
        c = self.cfg
        rep = C.repeat_interleave(c['m_s'], 0)
        x, m = self.t.sample(rep, gen=self.gen)
        idx = torch.arange(C.shape[0], device=self.dev).repeat_interleave(c['m_s'])
        cov = torch.zeros(C.shape[0], c['M'], dtype=torch.bool, device=self.dev)
        cov[idx, m] = True
        x = x.repeat_interleave(c['kicks'], 0)
        idx = idx.repeat_interleave(c['kicks'], 0)
        if c['noise'] > 0:
            x = self.t.kick(x, c['noise'], gen=self.gen)
        return x.float(), idx, cov

    # ---------------------------------------------------------------- readouts
    @torch.no_grad()
    def _log_q(self, x, c, chunk=65536):
        return torch.cat([self.flow.log_prob(x[i:i + chunk], c[i:i + chunk]) for i in range(0, x.shape[0], chunk)])

    @torch.no_grad()
    def _sample_q(self, c, chunk=65536):
        return torch.cat([self.flow.sample(c[i:i + chunk].shape[0], c[i:i + chunk]) for i in range(0, c.shape[0], chunk)])

    @torch.no_grad()
    def evaluate(self, C, cov, X=None, cid=None):
        """Readouts on the first eval_conds conditions of C. With the set's stored rows (X, cid): parity statistics,
        each row scored by its residual log q(x) - log p(x) (log p = log R - log Z, exact; 0 everywhere iff q = p), for
        q's own draws ('q_') and for the stored rows ('st_'): quantiles of log p (where the rows sit in the target) and
        of the residual; and self._parity, a sample for the parity plot (log q against log p, by source)."""
        c, t = self.cfg, self.t
        n, S = min(C.shape[0], c['eval_conds']), c['eval_samples']
        C, cov = C[:n], cov[:n]
        rep = C.repeat_interleave(S, 0)
        repf = rep.float()
        log_z = t.log_z(C)                                                     # [n] exact
        xp, _ = t.sample(rep, gen=self.gen)
        log_p = (t.log_r(xp, rep) - log_z.repeat_interleave(S)).view(n, S)
        lq_p = self._log_q(xp.float(), repf).double().view(n, S)
        kl_pq = (log_p - lq_p).mean(1)
        xq = self._sample_q(repf)
        lq = self._log_q(xq, repf).double().view(n, S)
        lr = t.log_r(xq.double(), rep).view(n, S)
        logw = lr - lq
        fin = torch.isfinite(logw)
        logw = torch.where(fin, logw, torch.full_like(logw, -1e30))
        z_is = lme(logw, 1)
        kl_qp = torch.where(fin, lq - lr, torch.zeros_like(lq)).sum(1) / fin.sum(1).clamp_min(1) + log_z
        w = torch.softmax(logw, 1)
        ess = 1.0 / (w * w).sum(1) / S
        head = self.flow.level(C.float()).double()
        mass_q = t.resp(xq.double(), rep).view(n, S, -1).mean(1)              # [n, M]
        mass_p = t.mode_mass(C)
        err = (mass_q - mass_p).abs()
        unc = ~cov
        big = mass_p > 0.05
        lost = big & (mass_q < 0.1 * mass_p)
        q = lambda v, a: float(torch.quantile(v.float(), a))
        # kl_mean_se: the standard error of kl_mean from the draws (the estimator's resolution)
        out = {'kl_med': q(kl_pq, 0.5), 'kl_mean': float(kl_pq.mean()),
               'kl_mean_se': float((log_p - lq_p).var(1).mean().sqrt() / math.sqrt(n * S)), 'kl_p90': q(kl_pq, 0.9),
               'kl_max': float(kl_pq.max()), 'rkl_med': q(kl_qp, 0.5), 'ess_med': q(ess, 0.5),
               'logz_is_err': float((z_is - log_z).abs().mean()),
               'logz_head_err': float((head - log_z).abs().mean()),
               'mass_err_cov': float(err[cov].mean()) if bool(cov.any()) else None,
               'mass_err_unc': float(err[unc].mean()) if bool(unc.any()) else None,
               'p_mass_unc': float(mass_p[unc].sum() / n), 'q_mass_unc': float(mass_q[unc].sum() / n),
               'lost_modes': int(lost.sum()), 'big_modes': int(big.sum()),
               'nonfinite_q': float(1 - fin.float().mean())}
        if X is not None:
            keep = cid < n
            xs, cs = X[keep], cid[keep]
            lp_s = t.log_r(xs.double(), C[cs]) - log_z[cs]
            res_s = self._log_q(xs, C[cs].float()).double() - lp_s
            lp_q = (lr - log_z[:, None])[fin]
            res_q = (lq - lr + log_z[:, None])[fin]
            for tag, lp, rs in (('q', lp_q, res_q), ('st', lp_s, res_s)):
                ok = torch.isfinite(rs)
                for a in (0.1, 0.5, 0.9):
                    out[f'{tag}_logp_p{int(a * 100)}'] = q(lp[ok], a)
                    out[f'{tag}_res_p{int(a * 100)}'] = q(rs[ok], a)
                out[f'{tag}_res_absmed'] = q(rs[ok].abs(), 0.5)
            out['st_logp_below_m10'] = float((lp_s < -10).float().mean())     # stored rows deep in the flanks
            k, m = 8, 128                                                      # parity sample: 8 conditions
            sel = torch.arange(min(k, n), device=self.dev)
            self._parity = {'q_logp': (lr - log_z[:, None])[sel, :m].flatten().tolist(),
                            'q_logq': lq[sel, :m].flatten().tolist(),
                            'q_cond': sel.repeat_interleave(min(m, S)).tolist(),
                            'st_logp': lp_s[cs < k].tolist(), 'st_logq': (res_s + lp_s)[cs < k].tolist(),
                            'st_cond': cs[cs < k].tolist()}
        return out

    def record(self, extra):
        c = self.cfg
        wall = time.time() - self.t0
        rec = {'phase': self.phase, 'step': self.step, 'wall_s': round(wall, 2), **extra}
        self.flow.eval()
        self._parity = None
        rec['train'] = self.evaluate(self.C, self.cov, self.X, self.cid)
        if self._parity is not None:     # parity.jsonl: one line per eval (training conditions)
            self.parity.write(json.dumps({'phase': self.phase, 'step': self.step, **{
                k: [round(v, 3) for v in vs] if 'cond' not in k else vs for k, vs in self._parity.items()}}) + '\n')
        rec['held'] = self.evaluate(self.Ch, self.covh, self.Xh, self.cidh)
        self.flow.train()
        for k in ('train', 'held'):          # first eval with median KL(p||q) below each bar: '<set>' kl_bar, '<set>_loose'
            for key, bar in ((k, c['kl_bar']), (k + '_loose', c['kl_bar_loose'])):
                if key not in self.first_bar and rec[k]['kl_med'] < bar:
                    self.first_bar[key] = {'step': self.step, 'phase': self.phase, 'wall_s': round(wall, 2)}
        self.records.append(rec)
        with open(os.path.join(self.out, 'metrics.jsonl'), 'a') as f:
            f.write(json.dumps(rec) + '\n')
        tr, he = rec['train'], rec['held']
        print(f"[{self.phase} {self.step:5d} {wall:6.1f}s] KL(p||q) med train {tr['kl_med']:.4f} held "
              f"{he['kl_med']:.4f} | logZ err IS {tr['logz_is_err']:.3f} head {tr['logz_head_err']:.3f} | "
              f"lost {tr['lost_modes']}/{tr['big_modes']} | {extra}", flush=True)

    def out_of_time(self):
        return time.time() - self.t0 > 60.0 * self.cfg['max_minutes']

    # ---------------------------------------------------------------- MLE
    @torch.no_grad()
    def held_nll(self):
        return float(-self._log_q(self.Xh, self.Ch[self.cidh].float()).mean())

    def run_mle(self):
        c = self.cfg
        opt = torch.optim.Adam(self.flow_params, lr=c['mle_lr'])
        seg = schedule(c['mle_lr'], c['mle_ramp'], c['lr_from'])
        Cf = self.C.float()
        best, since, nll = math.inf, 0, None
        for s in range(c['mle_max']):
            mult = lr_schedule_value(seg, s)[0]
            for g in opt.param_groups:
                g['lr'] = c['mle_lr'] * mult
            i = torch.randint(0, self.X.shape[0], (c['mle_batch'],), device=self.dev, generator=self.gen)
            loss = -self.flow.log_prob(self.X[i], Cf[self.cid[i]]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            self.step += 1
            self.trace_line(loss, c['mle_lr'] * mult)
            if self.step % c['mle_eval_every'] == 0:
                nll = self.held_nll()
                if nll < best - c['mle_tol']:
                    best, since = nll, 0
                else:
                    since += 1
            if self.step % c['eval_every'] == 0:
                self.record({'loss': loss.item(), 'held_nll': nll, 'lr': c['mle_lr'] * mult})
            if (self.step >= c['mle_min'] and since >= c['mle_patience']) or self.out_of_time():
                break
        self.mle_steps = self.step
        self.mle_opt = opt
        self.mle_lr_end = c['mle_lr'] * mult
        self.mle_trigger = 'patience' if since >= c['mle_patience'] else ('time' if self.out_of_time() else 'mle_max')
        self.record({'loss': loss.item(), 'held_nll': self.held_nll(), 'event': 'mle_end:' + self.mle_trigger})

    # ---------------------------------------------------------------- TB
    def run_tb(self):
        c = self.cfg
        self.phase = 'tb'
        if c['switch'] == 'fresh':
            opt, lr0 = torch.optim.Adam(self.flow_params, lr=c['tb_lr']), c['lr_from']
        elif c['switch'] == 'tween':
            opt, lr0 = self.mle_opt, self.mle_lr_end / c['tb_lr']
        else:
            raise ValueError(f"switch {c['switch']!r}: fresh or tween")
        Cf = self.C.float()
        hopt = torch.optim.Adam(self.head_params, lr=c['head_lr'])
        hold = max(c['tb_steps'] - c['tb_ramp'] - c['tb_decay_steps'], 0)
        seg = schedule(c['tb_lr'], c['tb_ramp'], lr0, hold, c['tb_decay_steps'], c['tb_lr_end'])
        # stored rows grouped by condition, for the aligned draw
        order = torch.argsort(self.cid)
        counts = torch.bincount(self.cid, minlength=self.C.shape[0])
        starts = torch.cumsum(counts, 0) - counts
        B, nf, nb = c['conds_per_step'], c['fwd_per_cond'], c['bwd_per_cond']
        for s in range(c['tb_steps']):
            mult = lr_schedule_value(seg, s)[0]
            for g in opt.param_groups:
                g['lr'] = c['tb_lr'] * mult
            ci = torch.randperm(self.C.shape[0], device=self.dev, generator=self.gen)[:B]
            cf = ci.repeat_interleave(nf)
            xf = self.flow.sample(cf.shape[0], self.C[cf].float())
            cb = ci.repeat_interleave(nb)
            j = starts[cb] + (torch.rand(cb.shape[0], device=self.dev, generator=self.gen) * counts[cb]).long()
            xb = self.X[order[j]]
            lq_f = self.flow.log_prob(xf, self.C[cf].float())
            lr_f = self.t.log_r(xf.double(), self.C[cf]).float()
            stats = {}
            if c['loss'] == 'vargrad':
                _, _, vg = condition_grouped_empirical_z(torch.zeros_like(lq_f), lq_f, lr_f, cf, beta=c['beta'])
                loss = vg.mean()
            else:
                lq_b = self.flow.log_prob(xb, self.C[cb].float())
                lr_b = self.t.log_r(xb.double(), self.C[cb]).float()
                if c['loss'] == 'pooled':
                    f = {'log_r': lr_f, 'log_pb': torch.zeros_like(lr_f), 'log_pf': lq_f, 'condition_id': cf}
                    b = {'log_r': lr_b, 'log_pb': torch.zeros_like(lr_b), 'log_pf': lq_b, 'condition_id': cb}
                    if c['center'] in ('head', 'head_stored'):
                        f['log_z'] = self.flow.level(self.C[cf].float())
                        b['log_z'] = self.flow.level(self.C[cb].float())
                    vg, stats = pooled_condition_vargrad(f, b, beta=c['beta'], center=c['center'])
                    loss = vg.mean()
                elif c['loss'] == 'tb':
                    cc = torch.cat([cf, cb])
                    d = (self.flow.level(self.C[cc].float()) + torch.cat([lq_f, lq_b]) - torch.cat([lr_f, lr_b]))
                    loss = (c['beta'] * torch.nn.functional.smooth_l1_loss(
                        d, torch.zeros_like(d), reduction='none', beta=c['beta'])).mean()
                else:
                    raise ValueError(f"loss {c['loss']!r}: vargrad, pooled or tb")
            if c['switch'] == 'tween' and s < c['tween_steps']:   # (1 - a) MLE + a TB, a rising 0 -> 1
                a = (s + 1) / c['tween_steps']
                i = torch.randint(0, self.X.shape[0], (c['mle_batch'],), device=self.dev, generator=self.gen)
                loss = a * loss - (1 - a) * self.flow.log_prob(self.X[i], Cf[self.cid[i]]).mean()
            if c['loss'] != 'tb':   # the head regressed onto each condition's log-mean-exp of the draws' log w
                lw = (lr_f - lq_f).detach().view(B, nf)
                tgt = lme(lw, 1)
                hl = torch.nn.functional.smooth_l1_loss(self.flow.level(self.C[ci].float()), tgt)
                loss = loss + hl
            opt.zero_grad(set_to_none=True)
            hopt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            hopt.step()
            self.step += 1
            self.trace_line(loss, c['tb_lr'] * mult)
            if self.step % c['eval_every'] == 0 or s == c['tb_steps'] - 1:
                extra = {'loss': loss.item(), 'lr': c['tb_lr'] * mult}
                for k in ('pooled_lambda_b', 'pooled_knee_frac'):
                    if k in stats:
                        extra[k] = float(stats[k])
                self.record(extra)
            if self.out_of_time():
                break

    def trace_line(self, loss, lr, every=10):
        """trace.jsonl: phase, step, LR and training loss every `every` steps (the evals are every eval_every)."""
        if self.step % every == 0:
            self.trace.write(json.dumps({'phase': self.phase, 'step': self.step, 'lr': lr, 'loss': loss.item()}) + '\n')

    def run(self, out):
        self.out = out
        os.makedirs(out, exist_ok=True)
        open(os.path.join(out, 'metrics.jsonl'), 'w').close()
        self.trace = open(os.path.join(out, 'trace.jsonl'), 'w', buffering=1)
        self.parity = open(os.path.join(out, 'parity.jsonl'), 'w', buffering=1)
        json.dump(self.cfg, open(os.path.join(out, 'config.json'), 'w'), indent=1)
        self.record({'event': 'init'})
        self.run_mle()
        mle_end = self.records[-1]
        if self.cfg['tb_steps'] > 0 and not self.out_of_time():
            self.run_tb()
        end = self.records[-1]
        summ = {'config': self.cfg, 'mle_steps': self.mle_steps, 'mle_trigger': self.mle_trigger,
                'stopped': 'time' if self.out_of_time() else 'done', 'wall_s': round(time.time() - self.t0, 1),
                'steps': self.step, 'first_below_kl_bar': self.first_bar, 'mle_end': mle_end, 'end': end,
                'params': sum(p.numel() for p in self.flow.parameters())}
        with open(os.path.join(out, 'summary.json'), 'w') as f:
            json.dump(summ, f, indent=1)
        return summ


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--name', required=True)
    ap.add_argument('--battery', default='scratch')
    ap.add_argument('--out', default=None)
    ap.add_argument('kv', nargs='*', help='key=value overrides of DEFAULTS')
    a = ap.parse_args(argv)
    cfg = dict(DEFAULTS)
    for kv in a.kv:
        k, v = kv.split('=', 1)
        if k not in cfg:
            raise SystemExit(f'unknown key {k!r}; known: {sorted(cfg)}')
        cfg[k] = type(cfg[k])(v) if not isinstance(cfg[k], bool) else v.lower() in ('1', 'true', 'yes')
    cfg['name'], cfg['battery'] = a.name, a.battery
    out = a.out or f'D:/crystal_datasets/local_runs/toy_ladder/{a.battery}/{a.name}'
    return cfg, out


if __name__ == '__main__':
    cfg, out = parse(sys.argv[1:])
    print(json.dumps(cfg), flush=True)
    s = Arm(cfg).run(out)
    e = s['end']
    print(f"DONE {cfg['name']}: {s['steps']} steps ({s['mle_steps']} MLE, trigger {s['mle_trigger']}), "
          f"{s['wall_s']} s; end KL(p||q) median train {e['train']['kl_med']:.4f} held {e['held']['kl_med']:.4f}; "
          f"first below bar {s['first_below_kl_bar']}", flush=True)
