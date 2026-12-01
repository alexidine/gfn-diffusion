"""The ladder's rungs as named arms of run.py, a launcher, and the result table.

    python analysis/toy_ladder/ladder.py run rung2 [--jobs 3]     (from energy_sampling/; logs beside the outputs)
    python analysis/toy_ladder/ladder.py table rung2
    ... run rung2 --as rung2_v2     (the same arms into another output folder, e.g. after a protocol change)

Each rung's arms are run.py overrides on top of CONTROL (the rung-0 settings that converged); a rung varies one knob
against its own control. Outputs: D:/crystal_datasets/local_runs/toy_ladder/<rung>/<arm>/ (metrics.jsonl,
summary.json) and <arm>.log beside them."""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = 'D:/crystal_datasets/local_runs/toy_ladder'
PY = sys.executable

CONTROL = dict(tb_steps=4000, tb_decay_steps=1500)
RUNGS = {
    'rung0': {'r0_b': dict(kinds='b'), 'r0_c': dict(kinds='c')},
    'rung1': {f'r1_M{m}': dict(kinds='b', M=m) for m in (2, 4, 8)},
    # sharper modes (sigma 0.15 = control), at N = 2 and 4 mixed rows, M = 4; anchor noise stays 0.05
    'rung2': {f'r2_N{n}_s{round(s * 100):02d}': dict(N=n, kinds='bc' * (n // 2), M=4, sigma=s)
              for n in (2, 4) for s in (0.15, 0.05, 0.02)},
}
# rung 2's middle arm (N 4, sigma 0.05) with one knob each: anchor noise scaled to sigma (noise / sigma = 1/3, the
# control's ratio at sigma 0.15), TB LR down 3x and 10x, a 4x wider and 2x deeper flow
_R2 = dict(N=4, kinds='bcbc', M=4, sigma=0.05)
RUNGS['rung2b'] = {'r2b_noise17': dict(_R2, noise=0.0167), 'r2b_lr1e-4': dict(_R2, tb_lr=1e-4),
                   'r2b_lr3e-5': dict(_R2, tb_lr=3e-5), 'r2b_big': dict(_R2, hidden=256, blocks=4)}
# MLE -> TB switch: fresh (new Adam, TB LR from 0.01 x tb_lr; what rung 2 ran) vs tween (loss blended over 500 steps,
# LR continuous from MLE's), on rung 2's three unstable arms; the fresh arms are reruns that also write trace.jsonl
_SH = {'N2_s02': dict(N=2, kinds='bc', M=4, sigma=0.02), 'N4_s05': dict(_R2), 'N4_s02': dict(_R2, sigma=0.02)}
RUNGS['rung2t'] = {f'r2t_{k}_{m}': dict(v, switch=m) for k, v in _SH.items() for m in ('fresh', 'tween')}
# parity readouts (parity.jsonl) on the three telling arms: wide modes (converges), sharpest at TB LR 3e-4 (fails),
# sharpest at 3e-5 (works)
RUNGS['parity'] = {'pa_N2_s15': dict(N=2, kinds='bc', M=4, sigma=0.15), 'pa_N4_s02': dict(_R2, sigma=0.02),
                   'pa_N4_s02_lr3e-5': dict(_R2, sigma=0.02, tb_lr=3e-5)}
# the sharpest arm (N 4, sigma 0.02; reference r2t_N4_s02_fresh) with one knob each: 4x the draws per condition per
# step, a 4x wider huber knee, TB LR 10x lower
RUNGS['rung2c'] = {'r2c_draws64': dict(_SH['N4_s02'], fwd_per_cond=64), 'r2c_beta40': dict(_SH['N4_s02'], beta=40.0),
                   'r2c_lr3e-5': dict(_SH['N4_s02'], tb_lr=3e-5)}

# ---------------------------------------------------------------- diagnosis battery (2026-11-30 overnight)
# Why TB loses modes / forward KL on sharp targets. Every TB arm starts from a saved MLE start (init_from) and runs
# 2 TB seeds; the battery's questions are in docs/results once it closes. Starts: tb_steps=0 save_mle.
STARTS = 'D:/crystal_datasets/local_runs/toy_ladder/starts'
_B = dict(N=4, kinds='bcbc', M=4, sigma=0.02)                       # the sharp reference target
_START = {'S_B': _B, 'S_B_t1': dict(_B, target_seed=1), 'S_s05': dict(_B, sigma=0.05),
          'S_s05_n17': dict(_B, sigma=0.05, noise=0.0167), 'S_big': dict(_B, hidden=256, blocks=4)}
RUNGS['dx_starts'] = {k: dict(v, tb_steps=0, save_mle=f'{STARTS}/{k}.pt') for k, v in _START.items()}


def _from(start, arms, seeds=(0, 1)):
    """TB arms from a saved start, one per (arm, TB seed)."""
    return {f'{start}_{a}_s{t}': dict(_START[start], init_from=f'{STARTS}/{start}.pt', tb_seed=t, **ov)
            for a, ov in arms.items() for t in seeds}


# 1. At TB LR 3e-4: what restores mode mass, what drains it (stored rows' kick, count vs share, the excess tail, the
#    loss form, the crystal's own setting, Adam's normalisation)
RUNGS['dx1'] = _from('S_B', {
    'ref': {}, 'vargrad': dict(loss='vargrad'), 'exact': dict(tb_noise=0.0), 'nb16': dict(bwd_per_cond=16),
    'exact_nb16': dict(tb_noise=0.0, bwd_per_cond=16), 'tail20': dict(tail_drop=20.0),
    'tail20_exact': dict(tail_drop=20.0, tb_noise=0.0), 'tb': dict(loss='tb', head_prefit=300),
    'nf64_nb16': dict(fwd_per_cond=64, bwd_per_cond=16), 'crystal': dict(beta=40.0, bwd_per_cond=16),
    'fwdknee2': dict(center='fwd_mean', beta_fwd=2.0), 'eps1e-4': dict(adam_eps=1e-4)})
# 2. Does a fix let the TB LR rise? (3e-5 and 1e-4)
RUNGS['dx2'] = _from('S_B', {f'{a}_lr{lr}': dict(ov, tb_lr=float(lr)) for lr in ('3e-5', '1e-4') for a, ov in {
    'ref': {}, 'exact': dict(tb_noise=0.0), 'exact_tail20': dict(tb_noise=0.0, tail_drop=20.0),
    'exact_mix05': dict(tb_noise=0.0, mle_mix=0.05)}.items()})
# 3. Conditioner capacity (256 wide, 4 blocks) on the sharp target
RUNGS['dx3'] = {**_from('S_big', {'ref': {}}), **_from('S_big', {'lr3e-5': dict(tb_lr=3e-5),
                                                                 'exact': dict(tb_noise=0.0)}, seeds=(0,))}
# 4. The low-anchor-noise failure (sigma 0.05): the start or TB's stored rows?
RUNGS['dx4'] = {**_from('S_s05_n17', {'ref': {}}),
                **_from('S_s05_n17', {'vargrad': dict(loss='vargrad'), 'tbn05': dict(tb_noise=0.05),
                                      'lr3e-5': dict(tb_lr=3e-5)}, seeds=(0,)),
                **_from('S_s05', {'ref': {}, 'tbn017': dict(tb_noise=0.0167)}, seeds=(0,))}
# 6. Anchors that carry support but not p's weights (owner, 2026-11-30: crystal anchors come from searches, so MLE gives
#    support only and TB must set the weights; and per condition the anchors may not cover the full support, which must
#    be patched together across conditions). Unequal target weights (weight_spread 2). S_w: anchors drawn from p
#    (the control); S_eq: equal counts per mode; S_sub: each condition's anchors cover 2 of its 4 modes.
_W = dict(_B, weight_spread=2.0)
_START.update({'S_w': _W, 'S_eq': dict(_W, anchor_mode='equal'), 'S_sub': dict(_W, anchor_mode='subset', anchor_modes=2)})
RUNGS['dx6_starts'] = {k: dict(_START[k], tb_steps=0, save_mle=f'{STARTS}/{k}.pt') for k in ('S_w', 'S_eq', 'S_sub')}
_ARMS6 = {'ref': {}, 'exact': dict(tb_noise=0.0), 'exact_mix05': dict(tb_noise=0.0, mle_mix=0.05),
          'exact_lr1e-4': dict(tb_noise=0.0, tb_lr=1e-4)}
RUNGS['dx6'] = {**_from('S_w', {k: _ARMS6[k] for k in ('ref', 'exact')}, seeds=(0,)),
                **_from('S_eq', _ARMS6, seeds=(0,)), **_from('S_sub', _ARMS6, seeds=(0,))}
# 7. Follow-up on dx1/dx2 (exact stored rows + tail drop, and the pooled loss's own first-side knee, center fwd_mean
#    beta_fwd 2, each removed mode loss at TB LR 3e-4): do they combine, how high can the TB LR go, does the knee
#    rescue the crystal's setting (knee 40, 16 stored rows), knee sensitivity, and on the dx6 weight / patching starts
_FK = dict(center='fwd_mean', beta_fwd=2.0)
RUNGS['dx7'] = {
    **_from('S_B', {'fwdknee2_exact': dict(_FK, tb_noise=0.0), 'fwdknee2_lr1e-4': dict(_FK, tb_lr=1e-4),
                    'fwdknee2_exact_lr1e-4': dict(_FK, tb_noise=0.0, tb_lr=1e-4),
                    'crystal_fwdknee2': dict(_FK, beta=40.0, bwd_per_cond=16)}),
    **_from('S_B', {'fwdknee2_lr1e-3': dict(_FK, tb_lr=1e-3),
                    'tail20_exact_lr1e-3': dict(tail_drop=20.0, tb_noise=0.0, tb_lr=1e-3),
                    'fwdknee1': dict(_FK, beta_fwd=1.0), 'fwdknee5': dict(_FK, beta_fwd=5.0)}, seeds=(0,)),
    **_from('S_eq', {'exact_tail20': dict(tb_noise=0.0, tail_drop=20.0), 'fwdknee2': dict(_FK)}, seeds=(0,)),
    **_from('S_sub', {'exact_tail20': dict(tb_noise=0.0, tail_drop=20.0), 'fwdknee2': dict(_FK)}, seeds=(0,))}
# 8. The recipe (exact TB stored rows + a policy-side bound) replicated: second target, wide flow, the wider sigma 0.05
#    targets (does it hurt where TB already worked?), and the unequal-weight start where the reference lost 116 modes
_RX = {'fwdknee2_exact': dict(_FK, tb_noise=0.0), 'tail20_exact': dict(tail_drop=20.0, tb_noise=0.0)}
RUNGS['dx8'] = {**_from('S_B_t1', _RX, seeds=(0,)), **_from('S_big', _RX, seeds=(0,)),
                **_from('S_s05', {'fwdknee2_exact': _RX['fwdknee2_exact']}, seeds=(0,)),
                **_from('S_s05_n17', {'fwdknee2_exact': _RX['fwdknee2_exact']}, seeds=(0,)),
                **_from('S_w', _RX, seeds=(0,))}
# 9. The three gaps the verification critic named before any crystal arm: (a) the fwd_mean centre alone at the shared
#    knee 10 (dx1 changed centre and knee together); (b) the crystal's group shape (2 policy draws + 1 stored row per
#    condition, all 64 conditions per step); (c) TB stored rows at mode centres, one per mode the anchors found (crystal
#    anchors are search minima, one per basin, not draws spread through the mode)
_G2 = dict(fwd_per_cond=2, bwd_per_cond=1, conds_per_step=64)
_CE = dict(tb_rows='centres')
RUNGS['dx9'] = {
    **_from('S_B', {'fwdmean': dict(center='fwd_mean'), 'fwdknee2_exact_g2': dict(_FK, tb_noise=0.0, **_G2),
                    'centres': _CE, 'centres_fwdknee2': dict(_FK, **_CE)}),
    **_from('S_B', {'ref_g2': _G2}, seeds=(0,)),
    **_from('S_eq', {'centres': _CE, 'centres_fwdknee2': dict(_FK, **_CE)}, seeds=(0,)),
    **_from('S_w', {'centres_fwdknee2': dict(_FK, **_CE)}, seeds=(0,))}
# 5. A second target (target_seed 1)
RUNGS['dx5'] = _from('S_B_t1', {'ref': {}, 'exact': dict(tb_noise=0.0), 'tail20': dict(tail_drop=20.0)}, seeds=(0,))


def launch(rung, jobs, out=None):
    out = out or rung
    os.makedirs(f'{ROOT}/{out}', exist_ok=True)
    arms = list(RUNGS[rung].items())
    running = []
    while arms or running:
        while arms and len(running) < jobs:
            name, ov = arms.pop(0)
            kv = [f'{k}={v}' for k, v in {**CONTROL, **ov}.items()]
            log = open(f'{ROOT}/{out}/{name}.log', 'w')
            p = subprocess.Popen([PY, '-u', os.path.join(HERE, 'run.py'), '--name', name, '--battery', out, *kv],
                                 stdout=log, stderr=subprocess.STDOUT, cwd=os.path.dirname(os.path.dirname(HERE)))
            running.append((name, p, log))
            print(f'started {name} (pid {p.pid})', flush=True)
        name, p, log = running[0]
        p.wait()   # bounded: each arm stops itself at its max_minutes
        log.close()
        running.pop(0)
        print(f'finished {name}: exit {p.returncode}', flush=True)


COLS = [('arm', 14, lambda s: s['config']['name']),
        ('N', 2, lambda s: s['config']['N']),
        ('M', 2, lambda s: s['config']['M']),
        ('sigma', 5, lambda s: s['config']['sigma']),
        ('MLE steps', 9, lambda s: s['mle_steps']),
        ('KL MLE-end tr', 13, lambda s: s['mle_end']['train']['kl_med']),
        ('KL end tr', 9, lambda s: s['end']['train']['kl_med']),
        ('KL end held', 11, lambda s: s['end']['held']['kl_med']),
        ('p90 held', 8, lambda s: s['end']['held']['kl_p90']),
        ('SE held', 7, lambda s: s['end']['held'].get('kl_mean_se')),
        ('dlnZ IS', 7, lambda s: s['end']['held']['logz_is_err']),
        ('dlnZ head', 9, lambda s: s['end']['held']['logz_head_err']),
        ('ESS held', 8, lambda s: s['end']['held']['ess_med']),
        ('lost tr', 7, lambda s: f"{s['end']['train']['lost_modes']}/{s['end']['train']['big_modes']}"),
        ('lost held', 9, lambda s: f"{s['end']['held']['lost_modes']}/{s['end']['held']['big_modes']}"),
        ('t<.01 s', 7, lambda s: s['first_below_kl_bar'].get('held_loose', {}).get('wall_s', '-')),
        ('t<bar s', 7, lambda s: s['first_below_kl_bar'].get('held', {}).get('wall_s', '-')),
        ('wall s', 6, lambda s: s['wall_s']),
        ('stop', 5, lambda s: s['stopped'])]


def _fmt(v, w):
    if isinstance(v, float):
        return f'{v:{w}.4f}' if abs(v) < 10 else f'{v:{w}.0f}'
    return f'{"-" if v is None else v!s:>{w}}'


def table(rung, out=None):
    out = out or rung
    print(' '.join(f'{h:>{w}}' for h, w, _ in COLS))
    for name in RUNGS[rung]:
        f = f'{ROOT}/{out}/{name}/summary.json'
        if not os.path.exists(f):
            print(f'{name:>14} (no summary)')
            continue
        s = json.load(open(f))
        print(' '.join(_fmt(fn(s), w) for _, w, fn in COLS))


if __name__ == '__main__':
    cmd, rung = sys.argv[1], sys.argv[2]
    opt = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    if cmd == 'run':
        launch(rung, int(opt('--jobs', 3)), opt('--as', None))
    else:
        table(rung, opt('--as', None))
