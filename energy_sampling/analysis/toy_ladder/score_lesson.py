"""Score-error anatomy of a flow at the end of MLE (the state TB starts from): where does sigma (grad log q - grad log p)
come from? On q's own draws, per basin, the error is fitted by an affine function of the basin offset u = (x - mu) / w
(e ~ a + B u: a shifted centre and a wrong width, i.e. a wrong temperature); the rest (knot jumps of the spline's
second derivative, wiggles) is the remainder. Line scans through each basin along each axis show the remainder's shape:
a jump detector counts score discontinuities (steps far above the smooth step size).

The target is an exact Gaussian mixture, so inside a basin sigma grad log p = -u: a Gaussian q of width s w has
sigma grad log q = -u / s^2, hence e = sigma grad log q + u = (1 - 1 / s^2) u, B = (1 - 1 / s^2) I and the
score-implied temperature T_score = s^2 = 1 / (1 - b)
(b the mean diagonal of B), to compare with T_draws = var(u) over q's draws in that basin.

Usage (from energy_sampling/analysis/toy_ladder):
  ZOO_LEVEL=11 python score_lesson.py --heats 1.0 0.1 --seed 0 --problem U-Base --out D:/.../zoo11/score_lesson
Outputs: <out>/summary.json, <out>/scan_h<heat>.png, a printed captioned table.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run  # noqa: E402
import zoo  # noqa: E402


def score_q(arm, x, c, chunk=4096):
    """[n, N] grad_x log q at x (no graph), on the plain-math attention path with layer recompute off (as the force
    term does: the fused kernels have no second derivative)."""
    from torch.nn.attention import sdpa_kernel, SDPBackend
    mades = [b.made for b in arm.flow.flow.blocks if hasattr(getattr(b, 'made', None), 'checkpoint_layers')]
    was = [m.checkpoint_layers for m in mades]
    out = []
    try:
        for m in mades:
            m.checkpoint_layers = False
        for i in range(0, x.shape[0], chunk):
            xs = x[i:i + chunk].float().clone().requires_grad_(True)
            with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
                lq = arm.flow.log_prob(xs, c[i:i + chunk].float())
                out.append(torch.autograd.grad(lq.sum(), xs)[0].detach().double())
    finally:
        for m, w in zip(mades, was):
            m.checkpoint_layers = w
    return torch.cat(out)


def score_p(t, x, c):
    xd = x.double().clone().requires_grad_(True)
    with torch.enable_grad():
        return torch.autograd.grad(t.log_r(xd, c).sum(), xd)[0].detach()


@torch.no_grad()
def log_q(arm, x, c, chunk=16384):
    return torch.cat([arm.flow.log_prob(x[i:i + chunk].float(), c[i:i + chunk].float()).double()
                      for i in range(0, x.shape[0], chunk)])


def anatomy(arm, n):
    """Per-basin affine fit of the score error on n draws of q."""
    t, C = arm.t, arm.C
    rep = C[:1].repeat_interleave(n, 0)
    x = arm._sample_q(rep.float()).double()
    ok = torch.isfinite(x).all(1)
    x, rep = x[ok], rep[ok]
    m = t.resp(x, rep).argmax(-1)
    w = t.sig_of(m)                                                    # [n, N] basin widths
    u = t.offsets(x, rep, m) / w                                       # basin offsets, in widths
    e = w * (score_q(arm, x, rep) - score_p(t, x, rep))                # score error, in 1 / widths
    keep = torch.isfinite(e).all(1)
    rows, tot = [], {'ss': 0.0, 'ss_aff': 0.0, 'n': 0}
    for k in range(t.M):
        s = keep & (m == k)
        nk = int(s.sum())
        if nk < 200:
            rows.append({'basin': k, 'n': nk})
            continue
        U, E = u[s], e[s]
        X = torch.cat([torch.ones(nk, 1, dtype=U.dtype, device=U.device), U], 1)   # [nk, N + 1]
        coef = torch.linalg.lstsq(X, E).solution                                    # [N + 1, N]
        R = E - X @ coef
        ss, ss_res = float((E ** 2).sum()), float((R ** 2).sum())
        b = float(torch.diagonal(coef[1:]).mean())
        rows.append({'basin': k, 'n': nk, 'q_share': nk / int(keep.sum()),
                     'rms_err': (ss / E.numel()) ** 0.5, 'rms_affine': ((ss - ss_res) / E.numel()) ** 0.5,
                     'rms_rest': (ss_res / E.numel()) ** 0.5, 'affine_share': 1 - ss_res / ss,
                     'intercept': float(coef[0].abs().mean()), 'b': b,   # score units: centre shift m = a T
                     'T_score': 1.0 / (1.0 - b) if b < 1 else float('inf'),
                     'T_draws': float(U.var(0).mean())})
        tot['ss'] += ss
        tot['ss_aff'] += ss - ss_res
        tot['n'] += E.numel()
    if tot['n'] == 0:
        raise RuntimeError('no basin holds >= 200 of the draws: nothing to fit')
    tot = {'rms_err': (tot['ss'] / tot['n']) ** 0.5, 'rms_affine': (tot['ss_aff'] / tot['n']) ** 0.5,
           'rms_rest': ((tot['ss'] - tot['ss_aff']) / tot['n']) ** 0.5, 'affine_share': tot['ss_aff'] / tot['ss']}
    return rows, tot


def _excess(g):
    """|step - local step| along a scan: the steps with the local slope (running median of 41 steps) removed."""
    d = np.diff(g)
    k = 20
    pad = np.pad(d, k, mode='edge')
    local = np.median(np.lib.stride_tricks.sliding_window_view(pad, 2 * k + 1), -1)
    return np.abs(d - local)


def scans(arm, temps, pts=4001, thr=0.05, max_confirm=60):
    """Line scans through every basin centre along every axis (other rows at the centre), over +-4 of q's own widths
    in that basin (sqrt(temps[k]) basin widths): w d_k log q and w d_k log p against the offset. Jump events: runs of
    grid steps whose excess over the local slope (_excess) is above thr (1 / widths), adjacent steps merged into one
    event; each event is re-scanned on a 20x finer grid and kept only if its excess stays >= half its coarse size (a
    real discontinuity keeps its full size in one step; a steep smooth stretch shrinks with the step)."""
    t, C = arm.t, arm.C
    mu = t.mu(C[:1])[0]                                                # [M, N]
    out = []
    for k in range(t.M):
        qw = float(np.sqrt(temps.get(k, 1.0)))
        for a in range(t.N):
            w = float(t.sig[k, a])
            span = 4 * qw
            if not bool(t.circ[a]):   # a bounded row: stop 1% short of the nearer wall (a reflection would fake jumps)
                span = min(span, 0.99 * (1.0 - abs(float(mu[k, a]))) / w)
            tt = np.linspace(-span, span, pts)

            def line(ts):
                x = mu[k].repeat(len(ts), 1)
                x[:, a] = x[:, a] + torch.as_tensor(ts, dtype=x.dtype, device=x.device) * w
                y = t.fold(x)
                if not torch.allclose(y[:, ~t.circ], x[:, ~t.circ], atol=1e-12, rtol=0):
                    raise RuntimeError(f'basin {k} axis {a}: the scan reaches a wall (reflected rows would fake jumps)')
                return y, C[:1].repeat_interleave(len(ts), 0)
            x, rep = line(tt)
            gq = (score_q(arm, x, rep)[:, a] * w).cpu().numpy()
            gp = (score_p(t, x, rep)[:, a] * w).cpu().numpy()
            ex = _excess(gq)
            idx = np.where(ex > thr)[0]
            events = []   # [start, end] step index runs (gaps <= 2 merged)
            for i in idx:
                if events and i - events[-1][1] <= 2:
                    events[-1][1] = i
                else:
                    events.append([i, i])
            conf = []
            for e0, e1 in events[:max_confirm]:
                i = e0 + int(np.argmax(ex[e0:e1 + 1]))
                lo, hi = tt[max(i - 1, 0)], tt[min(i + 2, pts - 1)]
                tf = np.linspace(lo, hi, 61)
                xf, rf = line(tf)
                gf = (score_q(arm, xf, rf)[:, a] * w).cpu().numpy()
                exf = float(np.max(np.abs(np.diff(gf) - np.median(np.diff(gf)))))
                if exf >= 0.5 * ex[i]:
                    conf.append((tt[i], float(ex[i])))
            inner = [c for c in conf if abs(c[0]) <= 2 * qw]
            out.append({'basin': k, 'axis': a, 'q_width': qw, 'span': span, 't': tt, 'gq': gq, 'gp': gp,
                        'lq_minus_lp': (log_q(arm, x, rep) - t.log_r(x, rep).double()).cpu().numpy(),
                        'events': len(events), 'events_checked': min(len(events), max_confirm),
                        'jumps': len(conf), 'jumps_within_2qw': len(inner),
                        'jump_pos': [c[0] for c in conf], 'jump_size': [c[1] for c in conf],
                        'rms_err_line': float(np.sqrt(np.mean((gq - gp) ** 2)))})
    return out


def figure(sc, heat, ema, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pick = [s for s in sc if s['basin'] == 0]
    fig, ax = plt.subplots(2, len(pick), figsize=(4 * len(pick), 6.4))
    ax = np.atleast_2d(ax)
    for i, s in enumerate(pick):
        a = ax[0, i]
        a.plot(s['t'], s['gp'], color='0.5', lw=2, label='target (exact)')
        a.plot(s['t'], s['gq'], color='C0', lw=1, label='flow q')
        for jp in s['jump_pos']:
            a.axvline(jp, color='C1', lw=0.4, alpha=0.6)
        both = np.concatenate([s['gq'], s['gp']])
        lo, hi = np.percentile(both, [1, 99])
        pad = 0.1 * (hi - lo) + 1e-6
        a.set_ylim(lo - pad, hi + pad)
        a.set_title(f"basin 0, axis {s['axis']}: {s['jumps']} confirmed jumps ({s['jumps_within_2qw']} within 2 q-widths)",
                    fontsize=9)
        a.axhline(0, color='0.85', lw=0.5)
        if i == 0:
            a.set_ylabel('w d/dx log density (1 / basin widths)')
            a.legend(fontsize=8)
        b = ax[1, i]
        lr = s['lq_minus_lp'] - np.interp(0.0, s['t'], s['lq_minus_lp'])
        b.plot(s['t'], lr, color='C3', lw=1)
        b.axhline(0, color='0.85', lw=0.5)
        b.set_xlabel(f"offset (basin widths); q width {s['q_width']:.2g}")
        if i == 0:
            b.set_ylabel('log q - log p (nats, 0 at the centre)')
    fig.suptitle(f"Flow at the end of MLE ({'averaged' if ema else 'raw'} weights), start kicks x{heat:g} "
                 f"({2.5 * heat:g} basin widths, expected T = {6.25 * heat ** 2:.3g}): score along lines through basin 0; "
                 f"orange ticks = confirmed jumps", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--heats', type=float, nargs='+', default=[1.0, 0.1])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--problem', default='U-Base')
    ap.add_argument('--n', type=int, default=16384)
    ap.add_argument('--out', required=True)
    ap.add_argument('--smoke', action='store_true', help='50 MLE steps, 2048 draws: a plumbing check, not a result')
    ap.add_argument('--reuse', action='store_true', help='load <out>/<name>/flow_tb_start.pt instead of training MLE')
    a = ap.parse_args()
    if zoo.LEVEL not in zoo.TB_LEVELS:
        raise SystemExit(f'ZOO_LEVEL={zoo.LEVEL}: set ZOO_LEVEL to a TB level (11) so run_cfg gives the recipe')
    if a.smoke:
        a.n = 2048
    os.makedirs(a.out, exist_ok=True)
    res = {}
    for h in a.heats:
        diff = {} if h == 1.0 else {'start_heat': h}
        cfg = {**run.DEFAULTS, **zoo.run_cfg(diff, a.problem, a.seed)}
        cfg.update(tb_steps=0, mem_frac=0.15, name=f'mle_h{h:g}_s{a.seed}', battery='score_lesson')
        if a.smoke:
            cfg.update(mle_max=50, mle_min=10, mle_ramp=10, mle_decay_steps=40, eval_samples=2048)
        arm = run.Arm(cfg)
        if arm.t.rot or cfg['hier']:
            raise SystemExit('rotated / hierarchical problems: the error is not rotated into the basin frame here')
        ck = os.path.join(a.out, cfg['name'], 'flow_tb_start.pt')
        if a.reuse and os.path.exists(ck):
            st = torch.load(ck, map_location=arm.dev)
            arm.flow.load_state_dict(st['flow'])
            ema = st['ema']
        else:
            arm.run(os.path.join(a.out, cfg['name']))
            ema = getattr(arm, 'mle_ema', None) is not None and bool(cfg['tb_from_ema'])
            if ema:   # the weights TB would start from (run.py: tb_from_ema)
                with torch.no_grad():
                    for p_, e in zip(arm.flow_params, arm.mle_ema):
                        p_.copy_(e)
            torch.save({'flow': arm.flow.state_dict(), 'ema': ema}, ck)
        rows, tot = anatomy(arm, a.n)
        temps = {r['basin']: r['T_draws'] for r in rows if 'T_draws' in r}
        sc = scans(arm, temps)
        figure(sc, h, ema, os.path.join(a.out, f'scan_h{h:g}.png'))
        res[h] = {'basins': rows, 'total': tot,
                  'scans': [{k: v for k, v in s.items() if not isinstance(v, np.ndarray)} for s in sc]}
        print(f"\nStart kicks x{h:g} ({2.5 * h:g} basin widths), {a.problem} seed {a.seed}, {a.n} draws of q at the end "
              f"of MLE ({'averaged' if ema else 'raw'} weights). Score error in 1/basin widths, RMS per row; 'affine' = the part "
              f"a shifted centre and a wrong width explain; T_score from the fitted slope, T_draws = var(offset); "
              f"thermal = 1, the MLE kicks' own T = {6.25 * h ** 2:.3g}.", flush=True)
        print(f"{'basin':>5} {'q share':>8} {'RMS err':>8} {'affine':>7} {'rest':>7} {'aff share':>9} {'T_score':>8} "
              f"{'T_draws':>8}")
        for r in rows:
            if 'rms_err' in r:
                print(f"{r['basin']:>5} {r['q_share']:>8.3f} {r['rms_err']:>8.3f} {r['rms_affine']:>7.3f} "
                      f"{r['rms_rest']:>7.3f} {r['affine_share']:>9.3f} {r['T_score']:>8.3f} {r['T_draws']:>8.3f}")
        print(f"{'all':>5} {'':>8} {tot['rms_err']:>8.3f} {tot['rms_affine']:>7.3f} {tot['rms_rest']:>7.3f} "
              f"{tot['affine_share']:>9.3f}")
        js = [s['jumps_within_2qw'] for s in sc]
        sz = [z for s in sc for z in s['jump_size']]
        print(f"line scans ({len(sc)} lines through basin centres, +-4 q-widths, 4001 points): confirmed score jumps "
              f"within 2 q-widths of the centre per line: median {np.median(js):g}, max {max(js)}; jump size median "
              f"{np.median(sz) if sz else 0:.3f}, 90th pct {np.percentile(sz, 90) if sz else 0:.3f} (1/basin widths); "
              f"line RMS score error median {np.median([s['rms_err_line'] for s in sc]):.3f}; events above threshold "
              f"{sum(s['events'] for s in sc)}, checked {sum(s['events_checked'] for s in sc)}, confirmed "
              f"{sum(s['jumps'] for s in sc)}", flush=True)
    with open(os.path.join(a.out, 'summary.json'), 'w') as f:
        json.dump(res, f, indent=1, default=float)


if __name__ == '__main__':
    main()
