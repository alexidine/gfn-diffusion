"""Push-2 step A readouts from the diagnosis battery's existing logs (dx1-dx9), no new training.

    python analysis/toy_ladder/existing_readouts.py [--root D:/crystal_datasets/local_runs/toy_ladder] [--out FILE]

Per arm-seed, from metrics.jsonl / per_mode.jsonl / parity.jsonl / config.json:

1. Width ratio s/sigma of q's modes, from the median log p of q's draws (metrics q_logp_p50, log p = log R - log Z,
   pooled over the 64 training conditions x 1024 draws). For an isotropic Gaussian mode in N dims, exact draws sit at
   peak - chi2_N / 2 and draws of a Gaussian of width s at peak - (s/sigma)^2 chi2_N / 2, so

       s/sigma = sqrt((peak - q_logp_p50) / (peak - median log p of exact draws))

   peak = log(1/M) - (N/2) log(2 pi sigma^2) (equal weights; box truncation checked below). The exact-draw median is
   computed from the target itself on the run's training conditions (target.py). Valid only for equal-weight targets
   (weight_spread 0): with unequal weights the peaks differ by log w_m and the column is n/a.
   Independent check (columns 'vol'): q's own density volume, from the median log q of q's draws in parity.jsonl
   (8 conditions x 128 per eval): for a Gaussian mode of width s, median log q = Pq - median(chi2_N)/2 with
   Pq = peak - N log(s/sigma), so s/sigma = exp((peak - median log q - median(chi2_N)/2) / N), after removing q's
   mode-weight concentration per condition (lost modes raise the kept modes' log q). It uses log q only, so
   it does not see where q's modes sit: a q mode off p's centre (or anisotropic) reads wider on the log p route than
   on the volume route; the gap is misplacement/shape, not width. (A log q vs log p regression slope was tried and
   rejected: offsets dilute it, so it reads 0.2-0.5 wider than both routes even where they agree.)
2. Small-mode allocation (per_mode.jsonl, the 64 training conditions' mode masses under q and p): q/p mass ratio
   summed over modes with p < 1% and p < 5%, pooled over conditions and evals; and the mean deficit on each
   condition's top mode, p_top - q_top. Only for unequal-weight targets (equal-weight targets have no small modes).
3. Mean train KL(p||q) (median over conditions) over TB steps 1000-2500 (LR held) and over the last 4 TB evals.
4. Energy calls to a bar: TB steps x conds_per_step x fwd_per_cond (stored rows are free here) to the first eval
   after which train KL stays below the bar to the end of the run. Bars per dimension: KL/N 0.25 and 0.125.
"""
import argparse
import glob
import json
import math
import os
import sys
from collections import OrderedDict

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from target import MixtureTarget  # noqa: E402

ROOT = 'D:/crystal_datasets/local_runs/toy_ladder'
BATTERIES = [f'dx{i}' for i in range(1, 10)]
BARS = (0.25, 0.125)                       # KL/N bars
HOLD = (1000, 2500)                        # TB steps, LR held
WMID = (1500, 2000)                        # TB steps, width read mid-hold
NEND = 4                                   # end window: last 4 TB evals


def jl(path):
    return [json.loads(l) for l in open(path) if l.strip()] if os.path.exists(path) else []


_EXACT = {}


def exact_ref(cfg, n_draw=4096):
    """(peak, median log p of exact draws, analytic median, peak with box truncation) on the run's training conditions."""
    key = tuple(cfg[k] for k in ('N', 'kinds', 'd_c', 'M', 'sigma', 'smooth', 'mode_amp', 'weight_spread', 'level_amp',
                                 'n_feat', 'target_seed', 'n_cond'))
    if key in _EXACT:
        return _EXACT[key]
    t = MixtureTarget(N=cfg['N'], kinds=cfg['kinds'], d_c=cfg['d_c'], M=cfg['M'], sigma=cfg['sigma'],
                      smooth=cfg['smooth'], mode_amp=cfg['mode_amp'], weight_spread=cfg['weight_spread'],
                      level_amp=cfg['level_amp'], n_feat=cfg['n_feat'], seed=cfg['target_seed'])
    C = t.sample_conditions(cfg['n_cond'], seed=1000 + cfg['target_seed'])
    rep = C.repeat_interleave(n_draw, 0)
    x, _ = t.sample(rep, gen=torch.Generator().manual_seed(12345))
    lp = (t.log_r(x, rep) - t.log_z(C).repeat_interleave(n_draw)).numpy()
    N, M, s = cfg['N'], cfg['M'], cfg['sigma']
    peak = math.log(1.0 / M) - 0.5 * N * math.log(2 * math.pi * s * s)
    chi2_med = float(np.median(np.random.default_rng(0).chisquare(N, 2_000_000)))
    # peak relative to log Z with the box truncation kept: log p(mu_m) = log w_m + log n(mu_m) - log Z
    mu = t.mu(C)
    lp_peak = (t.log_r(mu.reshape(-1, N), C.repeat_interleave(M, 0)) - t.log_z(C).repeat_interleave(M)).numpy()
    _EXACT[key] = dict(peak=peak, med_exact=float(np.median(lp)), med_analytic=peak - chi2_med / 2, chi2_med=chi2_med,
                       peak_box_max_dev=float(np.abs(lp_peak - peak).max()), peak_box_med=float(np.median(lp_peak)))
    return _EXACT[key]


def width_ratio(q_logp_p50, ref):
    dq, de = ref['peak'] - q_logp_p50, ref['peak'] - ref['med_exact']
    return math.sqrt(dq / de) if dq > 0 else 0.0


def vol_ratio(par_rows, ref, N, pm_by_step):
    """Each draw's log q is first corrected for q's mode weights on its condition (per_mode.jsonl at the same eval):
    minus sum_m wq_m log(M wq_m), q's weight concentration, which would otherwise read as a smaller volume."""
    lqs = []
    for r in par_rows:
        lq = np.asarray(r['q_logq'], dtype=float)
        pm = pm_by_step.get(r['step'])
        if pm is not None:
            w = np.clip(np.asarray(pm['q'], dtype=float), 1e-12, None)
            w = w / w.sum(1, keepdims=True)
            conc = (w * np.log(w * w.shape[1])).sum(1)                  # >= 0, 0 for equal weights
            lq = lq - conc[np.asarray(r['q_cond'])]
        lqs.append(lq)
    lq = np.concatenate(lqs)
    lq = lq[np.isfinite(lq)]
    if lq.size < 50:
        return None
    return math.exp((ref['peak'] - float(np.median(lq)) - ref['chi2_med'] / 2) / N)


def small_modes(pm_rows):
    q = np.concatenate([np.asarray(r['q']) for r in pm_rows])
    p = np.concatenate([np.asarray(r['p']) for r in pm_rows])
    out = {}
    for thr in (0.01, 0.05):
        m = p < thr
        out[thr] = (q[m].sum() / p[m].sum() if m.any() else None, int(m.sum()) // len(pm_rows))
    top = p.argmax(1)
    i = np.arange(len(p))
    out['top_def'] = float((p[i, top] - q[i, top]).mean())
    return out


def calls_to(evals, bar, per_step):
    """evals: [(tb_step, kl)], MLE end first. Calls at the first eval after which kl stays < bar; None = never."""
    above = [i for i, (_, k) in enumerate(evals) if not k < bar]
    if not above:
        return 0
    i = above[-1] + 1
    return evals[i][0] * per_step if i < len(evals) else None


def read_arm(d):
    cfg = json.load(open(os.path.join(d, 'config.json')))
    R = jl(os.path.join(d, 'metrics.jsonl'))
    me = [r for r in R if str(r.get('event', '')).startswith('mle_end')][0]
    t0 = me['step']
    tb = [r for r in R if r['phase'] == 'tb']
    st = lambda r: r['step'] - t0
    eq = float(cfg['weight_spread']) == 0.0
    a = dict(cfg=cfg, tb_steps=st(tb[-1]), eq=eq, start=os.path.basename(cfg.get('init_from', '')).replace('.pt', ''))
    end = tb[-NEND:]
    hold = [r for r in tb if HOLD[0] <= st(r) <= HOLD[1]]
    mid = [r for r in tb if WMID[0] <= st(r) <= WMID[1]]
    mean = lambda rs, k: float(np.mean([r['train'][k] for r in rs])) if rs else None
    a['kl_mle'], a['kl_hold'], a['kl_end'] = me['train']['kl_med'], mean(hold, 'kl_med'), mean(end, 'kl_med')
    a['n_hold'], a['n_mid'] = len(hold), len(mid)
    per_step = cfg['conds_per_step'] * cfg['fwd_per_cond']
    ev = [(0, me['train']['kl_med'])] + [(st(r), r['train']['kl_med']) for r in tb]
    a['calls'] = {b: calls_to(ev, b * cfg['N'], per_step) for b in BARS}
    if eq:
        ref = exact_ref(cfg)
        a['ref'] = ref
        a['w_mle'] = width_ratio(me['train']['q_logp_p50'], ref)
        a['w_mid'] = float(np.mean([width_ratio(r['train']['q_logp_p50'], ref) for r in mid])) if mid else None
        a['w_end'] = float(np.mean([width_ratio(r['train']['q_logp_p50'], ref) for r in end]))
        par = jl(os.path.join(d, 'parity.jsonl'))
        par_mle = [r for r in par if r['phase'] == 'mle'][-1:]
        par_mid = [r for r in par if r['phase'] == 'tb' and WMID[0] <= r['step'] - t0 <= WMID[1]]
        par_end = [r for r in par if r['phase'] == 'tb'][-NEND:]
        N = cfg['N']
        pmd = {r['step']: r for r in jl(os.path.join(d, 'per_mode.jsonl'))}
        a['v_mle'] = vol_ratio(par_mle, ref, N, pmd) if par_mle else None
        a['v_mid'] = vol_ratio(par_mid, ref, N, pmd) if par_mid else None
        a['v_end'] = vol_ratio(par_end, ref, N, pmd) if par_end else None
        a['lost_end'] = float(np.mean([r['train']['lost_modes'] for r in end]))
    else:
        pm = jl(os.path.join(d, 'per_mode.jsonl'))
        pm_mle = [r for r in pm if r['phase'] == 'mle'][-1:]
        pm_end = [r for r in pm if r['phase'] == 'tb'][-NEND:]
        a['sm_mle'] = small_modes(pm_mle) if pm_mle else None
        a['sm_end'] = small_modes(pm_end) if pm_end else None
    return a


def f(v, d=2):
    if v is None:
        return 'n/a'
    return f'{v:.{d}f}'


def fc(v):
    if v is None:
        return 'never'
    return f'{v / 1000:.0f}'


def arm_label(name):
    base, _, seed = name.rpartition('_s')
    return base, seed


def table(battery, start, arms, out):
    a0 = arms[0][1]
    cfg = a0['cfg']
    N = cfg['N']
    bars = ' / '.join(f'KL < {b * N:g} (KL/N {b:g})' for b in BARS)
    if a0['eq']:
        ref = a0['ref']
        head = ['arm', 'TB seed', 'TB LR', 's/sigma MLE end', 's/sigma hold', 's/sigma end', 's/sigma vol MLE end',
                's/sigma vol hold', 's/sigma vol end', 'lost modes end (of 256)',
                'KL hold (nats)', 'KL end (nats)'] + [f'k calls to KL<{b * N:g}' for b in BARS]
        cap = (f"**{battery}, start {start}** (N {N}, M {cfg['M']}, sigma {cfg['sigma']}, equal mode weights). "
               f"s/sigma = q's mode width over p's (1 = exact), from the median log p of q's draws (64 training "
               f"conditions x 1024 draws per eval) against exact draws' median depth "
               f"{ref['peak'] - ref['med_exact']:.2f} nats below the peak {ref['peak']:.2f} (analytic chi2 median "
               f"{ref['peak'] - ref['med_analytic']:.2f}); 'hold' = mean over TB steps {WMID[0]}-{WMID[1]}, 'end' = "
               f"last {NEND} TB evals; 'vol' = independent read of q's own mode volume from the median log q of its draws "
               f"(parity sample, 8 conditions x 128 per eval; blind to where q's modes sit, so 's/sigma' above 'vol' "
               f"= q's modes off p's centres or misshapen; both routes assume q's draws sit in isotropic modes and are "
               f"meaningless where KL is large or modes are lost). 'lost modes' = mean over the end window of modes "
               f"with p > 5% where q holds < 10% of p's mass, of 256. KL = train KL(p||q), median over 64 conditions, 'hold' = mean "
               f"over TB steps {HOLD[0]}-{HOLD[1]} (LR held), 'end' = last {NEND} evals. Calls = q draws scored "
               f"(TB steps x conds/step x draws/cond, thousands) until KL stays below {bars} to step "
               f"{a0['tb_steps']}; 0 = MLE end already below. Seeds differ by ~0.05 nats end KL.")
        rows = [[*arm_label(n), f"{a['cfg']['tb_lr']:g}", f(a['w_mle']), f(a['w_mid']), f(a['w_end']), f(a['v_mle']), f(a['v_mid']), f(a['v_end']), f(a['lost_end'], 0),
                 f(a['kl_hold']), f(a['kl_end'])] + [fc(a['calls'][b]) for b in BARS] for n, a in arms]
    else:
        sm = a0['sm_mle']
        head = ['arm', 'TB seed', 'TB LR', 'q/p p<1% MLE end', 'q/p p<1% end', 'q/p p<5% MLE end', 'q/p p<5% end',
                'top-mode deficit MLE end', 'top-mode deficit end', 'KL hold (nats)', 'KL end (nats)'] + \
               [f'k calls to KL<{b * N:g}' for b in BARS]
        cap = (f"**{battery}, start {start}** (N {N}, M {cfg['M']}, sigma {cfg['sigma']}, weight_spread "
               f"{cfg['weight_spread']}, anchors {cfg['anchor_mode']}). q/p = q's mass over p's, summed over modes with "
               f"p < 1% ({sm[0.01][1]} of {64 * cfg['M']} condition-modes) and p < 5% ({sm[0.05][1]}), pooled over the "
               f"64 training conditions (q mass from 1024 draws by responsibility; 1 = exact; MLE end = one eval, end = "
               f"last {NEND} TB evals). Top-mode deficit = mean over conditions of p_top - q_top (mass fraction; 0 = "
               f"exact, > 0 = q short on the dominant mode). s/sigma is n/a on unequal weights. KL and calls as in the "
               f"equal-weight tables (bars {bars}).")
        g = lambda s, k, i=0: (s[k][i] if isinstance(s[k], tuple) else s[k]) if s else None
        rows = [[*arm_label(n), f"{a['cfg']['tb_lr']:g}", f(g(a['sm_mle'], 0.01)), f(g(a['sm_end'], 0.01)),
                 f(g(a['sm_mle'], 0.05)), f(g(a['sm_end'], 0.05)), f(g(a['sm_mle'], 'top_def'), 3),
                 f(g(a['sm_end'], 'top_def'), 3), f(a['kl_hold']), f(a['kl_end'])] +
                [fc(a['calls'][b]) for b in BARS] for n, a in arms]
    out.append(cap + '\n')
    out.append('| ' + ' | '.join(head) + ' |')
    out.append('|' + '---|' * len(head))
    out += ['| ' + ' | '.join(r) + ' |' for r in rows]
    out.append('')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=ROOT)
    ap.add_argument('--out', default=f'{ROOT}/stepA/existing_readouts.md')
    args = ap.parse_args()
    out = ['# Toy ladder dx1-dx9: existing-log readouts (push 2, step A)', '',
           'Generated by `analysis/toy_ladder/existing_readouts.py` from the battery logs; observations, not policy. '
           'One row per TB arm-seed; KL in nats; widths dimensionless (1 = p).', '']
    refs = OrderedDict()
    for b in BATTERIES:
        groups = OrderedDict()
        for d in sorted(glob.glob(f'{args.root}/{b}/*/')):
            d = d.rstrip('/\\')
            if not os.path.exists(os.path.join(d, 'metrics.jsonl')):
                continue
            a = read_arm(d)
            groups.setdefault(a['start'], []).append((os.path.basename(d), a))
            if a['eq']:
                refs[a['start']] = a['ref']
        if not groups:
            continue
        out.append(f'## {b}\n')
        for start, arms in groups.items():
            table(b, start, arms, out)
    out.append('## Exact-draw reference (equal-weight starts)\n')
    out.append('Peak log p of a mode relative to log Z (analytic, equal weights) against the exact peak with box '
               'truncation kept (max |difference| over conditions and modes), and the median log p of 4096 exact draws '
               'per training condition against the analytic peak - median(chi2_N)/2. Nats.\n')
    out.append('| start | peak, analytic | max abs(peak with box - analytic) | median exact log p, sampled | '
               'median exact log p, analytic |')
    out.append('|---|---|---|---|---|')
    for s, r in refs.items():
        out.append(f"| {s} | {r['peak']:.3f} | {r['peak_box_max_dev']:.2e} | {r['med_exact']:.3f} | "
                   f"{r['med_analytic']:.3f} |")
    out.append('')
    text = '\n'.join(out)
    print(text)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as fh:
        fh.write(text + '\n')
    print(f'\nwritten: {args.out}')


if __name__ == '__main__':
    main()
