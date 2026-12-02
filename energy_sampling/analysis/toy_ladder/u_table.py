"""Results table for the unconditional (d_c 0) stages: one row per arm family (seeds pooled), best first.

    python analysis/toy_ladder/u_table.py <battery> [<battery> ...] --floor <KL nats> [--bar <nats above floor>]
                                          [--sort calls|kl|klh]

Columns. KL = KL(p||q) in nats (one condition, 16384 draws per eval). end = mean of the last 4 TB evals (inside the
cosine LR decay); hold = mean of the evals at the held TB LR, 500+ steps past the ramp. gap = KL end minus --floor (the
fresh-draw MLE KL of the same flow on the same target; one floor per command: pass one target's batteries at a time).
Mcalls>bar = q draws scored (millions) until KL stays at or below floor + --bar (default 0.1) for good, judged on a
3-eval running median over the evals before the LR decay starts ('never' = not by then); head-prefit draws are not
in it. lost = basins over 5% of p's mass with q under 10% of it; T = (q width / p width)^2 within basins; massE = mean
|q - p| basin mass; haze = % of q's draws with log q - log p > 20; lvl = level minus log Z (hold); pos = where the level
sits between J_f (0, mean log w of fresh draws) and J_b (1, of stored rows); satf = share of fresh rows past their knee;
strat = worst |ln q_m/p_m| over basins and the last 4 evals (defensive-mixture estimate, finite variance; needs
strat_samples; '*' = old-estimator arm with ESS < 0.1); out = most basins outside 1.2x beyond 2 SE in one eval; min = wall minutes.
endmed = median of the TB evals in the last 500 TB steps (LR <= ~0.3x; one spike cannot set it) and spread = their
max - min: call two routes tied when their endmed gap is below max(0.02, the larger spread). KL end (window4 mean)
is kept but can carry a mid-decay spike. At a held TB LR of 3e-4 KL swings 0.2-0.6 nats eval to eval on minima rows.
PASS RULE for 'conquered' (written before reading the stages; owner's bar): on minima-built stored rows, endmed <=
floor + 0.1 on every seed, Mcalls>bar not 'never' (the held-LR evals stay at the bar), lost 0, and every basin within
1.2x beyond 2 SE (strat column: out = basins outside; needs strat_samples). Haze, T, lvl are diagnostics.
AMENDED 2026-12-02 ~01:30 (review round 3, readout lens): the plain per-basin readout counts haze -- q's draws far from
every basin -- in whichever basin owns that region, so one draw reads ln(1/(K p_m)) on a tiny basin (U-Many basin 6,
p_m 3e-5: +4.2). The basin clause is judged on the CORE readout where an arm has it: core = max |ln q_m/p_m| over
basins with p_m >= 0.1%, each basin's mass counted within 5 of its own widths of its centre; cout = basins outside
1.2x beyond 2 SE; chz% = q's draws in no core (haze, reported, not scored). first = calls at the first eval whose
3-eval running median is under the bar (Mcalls>bar needs it to stay there: hold-phase spikes at a hot LR set it).
--whole: both calls columns judged over the whole TB phase, decay included (to compare LR schedules by cost).
AMENDED 2026-12-02 ~04:30 (review round 4): the held window needs at least 3 evals past the ramp before the decay, else
the calls columns read 'n/a' (a 4000-step decay after a 2000-step ramp left only the ramp: its 'never' was an artifact);
endmax / core / cout are the WORST seed of the family (the pass rule is per seed; endmed stays the seed mean); pullb =
mean stored-row pull (level minus stored log w, clamped at the stored knee; nats) over the last 4 TB evals, in place of
pos, which carries no information once J_f sits many nats below log Z. Calls count only q's fresh draws (stored rows
are not scored; at 256 + 64 per step that is 256 per step). Pass the judging mode and floor on every table."""
import json
import math
import os
import statistics
import sys
from collections import defaultdict

R = 'D:/crystal_datasets/local_runs/toy_ladder'


def jl(f):
    return [json.loads(x) for x in open(f)] if os.path.exists(f) else []


def calls_to_bar(d, s, bar, first=False, whole=False):
    """Calls at the first eval after which the 3-eval running median of KL stays <= bar, over the evals before the
    LR decay; None = never within them. first=True: calls at the first eval whose running median is <= bar (whether
    or not it stays)."""
    c = s['config']
    R_ = jl(f'{d}/metrics.jsonl')
    me = [r for r in R_ if str(r.get('event', '')).startswith('mle_end')]
    if not me:
        return None
    t0 = me[0]['step']
    stop = c['tb_steps'] if whole else c['tb_steps'] - c.get('tb_decay_steps', 0)
    if not whole and stop - c.get('tb_ramp', 0) < 3 * c.get('eval_every', 250):
        return float('nan')   # no held window past the ramp
    ev = [(0, me[0]['train']['kl_med'])] + [(r['step'] - t0, r['train']['kl_med']) for r in R_
                                           if r['phase'] == 'tb' and 'train' in r and r['step'] - t0 <= stop]
    if len(ev) < 3:
        return None
    med = [(ev[i][0], statistics.median(k for _, k in ev[max(0, i - 2):i + 1])) for i in range(len(ev))]
    if first:
        hit = [i for i, (_, k) in enumerate(med) if k <= bar]
        return med[hit[0]][0] * c['conds_per_step'] * c['fwd_per_cond'] / 1e6 if hit else float('inf')
    above = [i for i, (_, k) in enumerate(med) if k > bar]
    if not above:
        return 0.0
    i = above[-1] + 1
    return med[i][0] * c['conds_per_step'] * c['fwd_per_cond'] / 1e6 if i < len(med) else float('inf')


def rows(bat, bar, whole=False):
    out = []
    d = f'{R}/{bat}'
    if not os.path.isdir(d):
        return out
    for n in sorted(os.listdir(d)):
        f = f'{d}/{n}/summary.json'
        if not os.path.exists(f):
            continue
        s = json.load(open(f))
        if s.get('stopped') != 'done':
            continue
        w, h = s.get('window4', {}), s.get('hold', {})
        tb = [r for r in jl(f'{d}/{n}/metrics.jsonl') if r['phase'] == 'tb'][-4:]
        m = lambda k: (sum(r[k] for r in tb if r.get(k) is not None) / max(1, sum(r.get(k) is not None for r in tb))
                       if any(r.get(k) is not None for r in tb) else None)
        st = [r['train'].get('strat_max_lr') for r in tb if r['train'].get('strat_max_lr') is not None]
        ess = [r['train'].get('strat_ess_min') for r in tb if r['train'].get('strat_ess_min') is not None]
        sout = [r['train'].get('strat_out12') for r in tb if r['train'].get('strat_out12') is not None]
        cmx = [r['train'].get('strat_core_max_lr') for r in tb if r['train'].get('strat_core_max_lr') is not None]
        cout = [r['train'].get('strat_core_out12') for r in tb if r['train'].get('strat_core_out12') is not None]
        chz = [r['train'].get('strat_core_haze') for r in tb if r['train'].get('strat_core_haze') is not None]
        alltb = [r for r in jl(f'{d}/{n}/metrics.jsonl') if r['phase'] == 'tb' and 'train' in r]
        last = alltb[-1]['step'] if alltb else 0
        tail = [r['train']['kl_med'] for r in alltb if r['step'] >= last - 500]
        out.append(dict(fam=f'{bat}:{n.rsplit("_s", 1)[0]}', kl=w.get('train_kl_med'), klh=h.get('train_kl_med'),
                        calls=None if bar is None else calls_to_bar(f'{d}/{n}', s, bar, whole=whole),
                        first=None if bar is None else calls_to_bar(f'{d}/{n}', s, bar, first=True, whole=whole),
                        cmax=max(cmx) if cmx else None, cout=max(cout) if cout else None,
                        chaze=sum(chz) / len(chz) if chz else None,
                        lost=w.get('train_lost_modes'), T=(w.get('train_width_t_med') or float('nan')) ** 2,
                        massE=w.get('train_mass_err_cov'), haze=w.get('train_ghost_frac'),
                        lvl=h.get('lvl_err', w.get('lvl_err')), pos=m('lvl_pos'), pullb=m('pull_b'), satf=w.get('sat_f'),
                        strat=max(st) if st else None, ess=min(ess) if ess else None,
                        sout=max(sout) if sout else None,
                        endmed=statistics.median(tail) if tail else None, endmax=statistics.median(tail) if tail else None,
                        spread=(max(tail) - min(tail)) if tail else None,
                        mins=s.get('wall_s', 0) / 60))
    return out


def main(argv):
    opt = lambda k, d: argv[argv.index(k) + 1] if k in argv else d
    floor = float(opt('--floor', 'nan'))
    bar = None if math.isnan(floor) else floor + float(opt('--bar', 0.1))
    key = opt('--sort', 'endmed')
    bats = [a for i, a in enumerate(argv) if not a.startswith('--') and (i == 0 or not argv[i - 1].startswith('--'))]
    fams = defaultdict(list)
    for b in bats:
        for r in rows(b, bar, whole='--whole' in argv):
            fams[r['fam']].append(r)
    cols = ['endmed', 'endmax', 'spread', 'kl', 'klh', 'calls', 'first', 'lost', 'T', 'massE', 'haze', 'lvl', 'pos', 'pullb',
            'satf', 'strat', 'ess', 'sout', 'cmax', 'cout', 'chaze', 'mins']
    worst = ('endmax', 'cmax', 'cout')

    def mean(rs, k):
        v = [r[k] for r in rs if r[k] is not None and not (isinstance(r[k], float) and math.isnan(r[k]))]
        if k in ('calls', 'first') and any(isinstance(r[k], float) and math.isnan(r[k]) for r in rs):
            return float('nan')
        if k in ('calls', 'first') and len(v) < len(rs):
            return None
        if k in worst:
            return max(v) if v else None
        return sum(v) / len(v) if v else None

    table = [(f, len(rs), {k: mean(rs, k) for k in cols}, [r['kl'] for r in rs]) for f, rs in fams.items()]
    sk = lambda t: (t[2][key] is None, t[2][key] if t[2][key] is not None else 0, t[2]['kl'] or 0)
    table.sort(key=sk)
    print(f"bar = floor {floor:.3f} + {float(opt('--bar', 0.1)):.2f} = {bar if bar is None else round(bar, 3)} nats; "
          f"calls judged {'over the WHOLE TB phase' if '--whole' in argv else 'over the HELD window (before the decay)'}; "
          f"KL = KL(p||q) nats, 16384 draws per eval; n = runs in the family (TB seeds / starts)")
    print(f"{'arm family':40s} n {'endmed':>6s} {'max':>5s} {'sprd':>5s} {'KL end':>6s} {'(seeds)':>11s} {'gap':>6s} {'KLhold':>6s} {'Mcalls>bar':>10s} "
          f"{'first':>5s} {'lost':>4s} {'T':>4s} {'massE':>5s} {'haze%':>5s} {'lvl':>5s} {'pullb':>5s} {'satf':>4s} {'strat':>6s} {'out':>3s} "
          f"{'core':>5s} {'cout':>4s} {'chz%':>5s} {'min':>4s}")
    f2 = lambda v, fmt: (fmt.format(v) if v is not None and not (isinstance(v, float) and math.isnan(v)) else '-')
    for f, n, m, kls in table:
        gap = m['endmed'] - floor if (m['endmed'] is not None and not math.isnan(floor)) else None
        nan = lambda v: isinstance(v, float) and math.isnan(v)
        calls = 'n/a' if nan(m['calls']) else 'never' if m['calls'] == float('inf') else f2(m['calls'], '{:10.2f}')
        first = 'n/a' if nan(m['first']) else 'never' if m['first'] == float('inf') else f2(m['first'], '{:5.2f}')
        strat = f2(m['strat'], '{:5.2f}') + ('*' if (m['ess'] is not None and m['ess'] < 0.1) else ' ')
        print(f"{f:40s} {n} {f2(m['endmed'], '{:6.3f}')} {f2(m['endmax'], '{:5.3f}')} {f2(m['spread'], '{:5.2f}')} {f2(m['kl'], '{:6.3f}')} {('/'.join(f'{k:.2f}' for k in kls if k is not None)):>11s} "
              f"{f2(gap, '{:+6.3f}')} {f2(m['klh'], '{:6.3f}')} {calls:>10s} {first:>5s} {f2(m['lost'], '{:4.1f}')} {f2(m['T'], '{:4.2f}')} "
              f"{f2(m['massE'], '{:5.3f}')} {f2(None if m['haze'] is None else 100 * m['haze'], '{:5.2f}')} "
              f"{f2(m['lvl'], '{:5.1f}')} {f2(m['pullb'], '{:5.2f}')} {f2(m['satf'], '{:4.2f}')} {strat:>6s} {f2(m['sout'], '{:3.0f}')} "
              f"{f2(m['cmax'], '{:5.2f}')} {f2(m['cout'], '{:4.0f}')} {f2(None if m['chaze'] is None else 100 * m['chaze'], '{:5.2f}')} "
              f"{f2(m['mins'], '{:4.1f}')}")


if __name__ == '__main__':
    main(sys.argv[1:])
