"""The ladder's rungs as named arms of run.py, a launcher, and the result table.

    python analysis/toy_ladder/ladder.py run rung2 [--jobs 3]     (from energy_sampling/; logs beside the outputs)
    python analysis/toy_ladder/ladder.py table rung2
    ... run rung2 --as rung2_v2     (the same arms into another output folder, e.g. after a protocol change)

Each rung's arms are run.py overrides on top of CONTROL (the rung-0 settings that converged); a rung varies one knob
against its own control. Outputs: D:/crystal_datasets/local_runs/toy_ladder/<rung>/<arm>/ (metrics.jsonl,
summary.json) and <arm>.log beside them."""
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get('TOY_ROOT', 'D:/crystal_datasets/local_runs/toy_ladder')   # TOY_ROOT: cluster runs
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
STARTS = f'{ROOT}/starts'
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


# ---------------------------------------------------------------- push 2, block 1 (docs/design/toy_ladder_push2.md)
# E1 starts (too wide vs too narrow), E2 stored-row width x stored knee x stored share, E4 the level. Starts:
#   S_c      crystal-like: MLE rows = 32 copies of each found mode's centre, kicked at log-uniform radii
#            sigma x 10^U(log10 0.05, log10 2.15), 1.625 decades like the crystal's 10^U(-2, -0.375) A, and at the
#            crystal's scale: its kicks are 0.026-1.08 (median 0.17) of a thermal radius (step A: an isotropic 0.39 A
#            step matches a 12-D thermal draw in energy, P-1 eLJ pilot), and the toy's thermal radius is 2 sigma at
#            N 4. Too narrow at the minima, with tails.
#   S_c42    the same law 2x wider (0.1-4.2 sigma; the first S_c, built before the crystal's scale was read)
#   S_k033 / S_k1   S_B with the MLE kick at 1/3 sigma and at sigma (S_B: 2.5 sigma)
#   S_B_m1 / S_c_m1  a second MLE seed of S_B and S_c
_SC = dict(_B, mle_rows='centres', kick_law='loguni', kick_lo=0.05, kick_hi=2.15)
_START.update({'S_c': _SC, 'S_c42': dict(_SC, kick_lo=0.1, kick_hi=4.2), 'S_k033': dict(_B, noise=0.0066),
               'S_k1': dict(_B, noise=0.02), 'S_B_m1': dict(_B, seed=1), 'S_c_m1': dict(_SC, seed=1)})
RUNGS['b1_starts'] = {k: dict(_START[k], tb_steps=0, save_mle=f'{STARTS}/{k}.pt')
                      for k in ('S_c', 'S_c42', 'S_k033', 'S_k1', 'S_B_m1', 'S_c_m1')}
# stored-row types: exact anchors (the oracle's rows), exact re-kicked at sigma, MLE's own rows, found-mode centres
# kicked at stored width w (gauss, w / sigma 0.5-1.5), and the crystal's law (centres at log-uniform radii as S_c)
_ROWS = {'ex': dict(tb_noise=0.0), 'exk1': dict(tb_noise=0.02), 'mle': {},
         **{f'cw{w}': dict(tb_rows='centres_kicked', tb_kick_law='gauss', tb_noise=0.02 * w)
            for w in (0.5, 0.75, 1.0, 1.25, 1.5)},
         'cf': dict(tb_rows='centres_kicked', tb_kick_law='loguni', tb_kick_lo=0.05, tb_kick_hi=2.15)}
# pv_r25's group shape: 2 fresh + 2 stored per condition, knee 40; the stored side subsampled so that ~56% of groups
# hold no stored row, as measured on pv_r25 (step A: 555 of 1000 groups); ratio 0.2 keeps 32 of 128 stored rows,
# (1 - 0.25)^2 = 0.56 of groups empty
_CS = dict(fwd_per_cond=2, bwd_per_cond=2, ratio=0.2, beta=40.0, conds_per_step=64)


def _b1():
    """Ordered by priority (the launcher runs them in order): E1, then E4, then E2."""
    e1, e2, e4 = {}, {}, {}
    # E1: every start x {oracle, MLE rows, centres at w = sigma, crystal-law rows} (recipe shape) + the crystal-shape
    # pair (centre mean, knee 40; and its twin with fwd_mean + knee 2) on crystal-law rows; on S_c also TB LR 1e-4 and
    # 4e-5 (0.1x and 0.04x the MLE LR; the crystal runs best at <= 0.04x, step A)
    for st in ('S_c', 'S_B', 'S_c_m1', 'S_B_m1', 'S_c42', 'S_k033', 'S_k1'):
        for r in ('ex', 'cf', 'mle', 'cw1.0'):
            e1.update(_from(st, {f'{r}_k10_b4_fk': dict(_FK, **_ROWS[r])}))
        e1.update(_from(st, {'cf_cs_mean': dict(_CS, center='mean', **_ROWS['cf']),
                             'cf_cs_fk': dict(_CS, center='fwd_mean', beta_fwd=2.0, **_ROWS['cf'])}))
    for lr in ('1e-4', '4e-5'):
        e1.update(_from('S_c', {f'ex_k10_b4_fk_lr{lr}': dict(_FK, tb_lr=float(lr), **_ROWS['ex']),
                                f'cf_k10_b4_fk_lr{lr}': dict(_FK, tb_lr=float(lr), **_ROWS['cf']),
                                f'cf_cs_fk_lr{lr}': dict(_CS, center='fwd_mean', beta_fwd=2.0, tb_lr=float(lr),
                                                         **_ROWS['cf'])}))
    # E4: the level, on exact and crystal-law rows, knee 10 / first-side knee 2, 4 stored rows per condition
    lv = {'nolift': dict(center='exact_nolift'), 'z0': dict(center='exact', level_kappa=0.0),
          'zm1': dict(center='exact', level_kappa=-1.0), 'zm5': dict(center='exact', level_kappa=-5.0),
          'med': dict(center='fwd_median'), 'lme': dict(center='fwd_lme'),
          'head2': dict(center='head', head_nf=2, head_prefit=300)}
    for st in ('S_c', 'S_B'):
        for r in ('cf', 'ex'):
            e4.update(_from(st, {f'{r}_k10_b4_{k}': dict(beta_fwd=2.0, **v, **_ROWS[r]) for k, v in lv.items()}))
    # the harness's own loss path against the pooled loss on GPU at block-1 shapes: must match ex_k10_b4_fk
    e4.update(_from('S_B', {'ex_k10_b4_fmh': dict(_FK, center='fwd_mean_h', **_ROWS['ex'])}))
    # E2: rows x (stored knee, stored rows per condition: 4 = share 0.2, 16 = share 0.5), first-side knee 2, fwd_mean
    for st in ('S_c', 'S_B'):
        for r, rv in _ROWS.items():
            for kb in (10.0, 40.0):
                for nb in (4, 16):
                    e2.update(_from(st, {f'{r}_k{int(kb)}_b{nb}_fk': dict(_FK, beta=kb, bwd_per_cond=nb, **rv)}))
    arms = {**e1, **e4, **{k: v for k, v in e2.items() if k not in e1}}
    return {k: dict(v, max_minutes=120.0) for k, v in arms.items()}   # 8 arms share the GPU: a generous wall bound


RUNGS['b1'] = _b1()

# ---------------------------------------------------------------- unconditional problems (owner, 2026-12-02)
# U-Base: Base's target with no condition variable (d_c 0): one fixed 4-basin target (box, circle, box, circle rows,
# sigma 0.02, equal weights). The step budget matches the conditional recipe's draws per step (16 x 16 fresh,
# 16 x 4 stored) in one group; 2048 exact draws = 64 conditions x 32; "held-out" is a second draw set of the same p
# (a validation set, not generalisation).
_U = dict(N=4, kinds='bcbc', M=4, sigma=0.02, d_c=0, n_cond=1, n_held=1, m_s=2048, conds_per_step=1, fwd_per_cond=256,
          bwd_per_cond=64, eval_conds=1, eval_samples=16384)
# u0: what the flow can express. MLE only (tb_steps 0) for 20000 steps (LR 1e-3, cosine to 0.1x over the last 5000),
# on FRESH exact draws every step (mle_fresh, noise 0: unlimited data), default flow (2 blocks, MADE 64 x 2) and a
# bigger one (4 blocks x 256); against MLE on the fixed 2048 exact draws (memorisation); and the conditional Base
# (64 conditions) with fresh draws, for the cost of the condition. 2 MLE seeds each.
_MLE = dict(tb_steps=0, mle_max=20000, mle_decay_steps=5000, eval_every=1000, kicks=1, noise=0.0, max_minutes=60.0)
_BIG = dict(hidden=256, blocks=4)
RUNGS['u0'] = {f'{k}_s{s}': dict(v, seed=s) for s in (0, 1) for k, v in {
    'u0_fresh_small': dict(_U, **_MLE, mle_fresh=1),
    'u0_fresh_big': dict(_U, **_MLE, **_BIG, mle_fresh=1),
    'u0_fixed_small': dict(_U, **_MLE),
    'c0_fresh_small': dict(_B, **_MLE, mle_fresh=1),
    'c0_fresh_big': dict(_B, **_MLE, **_BIG, mle_fresh=1)}.items()}

# u1: TB loss route x TB LR on U-Base (PROPOSED, needs the owner's go; 58 runs). Start S_U: MLE on the 2048 exact draws
# kicked 4 times at 2.5 sigma (hot, mode-covering; the S_B recipe without a condition). TB stores the exact draws
# (the ceiling's rows), 256 fresh + 64 stored per step, 6000 TB steps: geometric ramp from 0.01x over 2000, hold,
# cosine to 0.1x over the last 1500 (read the hold and the end). Routes:
#   livepool  the live pooled VarGrad: centre = mean of all rows in the graph, one knee 40 on every row
#   meandet   the same level detached (row-count-weighted between J_f and J_b), fresh knee 2, stored knee 10:
#             live-available today (pooled_center mean_detached + pooled_beta_fwd)
#   mest      the level as the Huber M-estimate over fresh (knee 2) and stored (knee 10) rows: where their clipped
#             pulls cancel, so a stranded draw moves it by at most the fresh knee
#   mestmad   the same with each side's knee = 1.345 x its residual scale (1.4826 MAD) this step
#   fk2       detached mean of the fresh draws as the level, fresh knee 2, stored knee 10 (the toy recipe)
#   head2     detached log Z head (regressed on the fresh draws' log-mean-exp) as the level, fresh knee 2, stored 10
#   zc / zc80 the live Z(c) route: per-row TB on stored rows only against the detached head, which is fitted on the
#             fresh draws' plain mean (live emp_z); stored knee 10 / 80 (live children's knee)
#   exactz    the exact log Z as the level, fresh knee 2, stored 10 (reference)
# Each at TB LR 1e-4, 3e-4, 1e-3; and livepool / fk2 at 3e-4 with the old 500-step ramp. 2 TB seeds.
_START['S_U'] = dict(_U, noise=0.05)
RUNGS['u1_start'] = {'S_U': dict(_START['S_U'], tb_steps=0, save_mle=f'{STARTS}/S_U.pt')}
_UTB = dict(tb_steps=6000, tb_ramp=2000, tb_decay_steps=1500, tb_noise=0.0, max_minutes=60.0)
_ROUTES = {'livepool': dict(center='mean', beta=40.0),
           'meandet': dict(center='mean_detached', beta_fwd=2.0),
           'mest': dict(center='mest', beta_fwd=2.0), 'mestmad': dict(center='mest', knee_mad=1.345),
           'fk2': dict(center='fwd_mean', beta_fwd=2.0), 'head2': dict(center='head', beta_fwd=2.0, head_prefit=300),
           'zc': dict(loss='zc', head_target='mean', head_prefit=300),
           'zc80': dict(loss='zc', beta=80.0, head_target='mean', head_prefit=300),
           'exactz': dict(center='exact', beta_fwd=2.0)}
RUNGS['u1'] = {**{k: dict(v, **_UTB) for k, v in _from('S_U', {
    f'{r}_lr{lr}': dict(rv, tb_lr=float(lr)) for r, rv in _ROUTES.items() for lr in ('1e-4', '3e-4', '1e-3')}).items()},
    **{k: dict(v, **dict(_UTB, tb_ramp=500)) for k, v in _from('S_U', {
        f'{r}_lr3e-4_ramp500': dict(_ROUTES[r], tb_lr=3e-4) for r in ('livepool', 'fk2')}).items()}}


def launch(rung, jobs, out=None, adopt=''):
    """Runs a rung's arms, `jobs` at a time (a new one starts as soon as any finishes); an arm whose summary.json
    says it finished ('stopped': 'done') is skipped, so a stopped launch can be resumed by re-running it; an arm that
    stopped on its wall-time bound is run again.

    adopt 'name=pid,...': arms still running under an earlier launcher (stopped without its children, e.g. to change
    `jobs`). They are not started again, and they count against `jobs` until their process exits (each arm stops itself
    at max_minutes, so the wait is bounded). The pid must be that arm's run.py process; a mismatch stops the launch;
    a pid that has already exited is not adopted."""
    import psutil
    out = out or rung
    adopted = []
    for item in filter(None, adopt.split(',')):
        name, pid = item.split('=')
        try:
            pr = psutil.Process(int(pid))
        except psutil.NoSuchProcess:   # exited already: a finished arm is skipped below, an unfinished one runs again
            print(f'adopt: {name} (pid {pid}) has already exited', flush=True)
            continue
        if f'--name {name} ' not in ' '.join(pr.cmdline()) + ' ':
            raise SystemExit(f'adopt: pid {pid} is not run.py --name {name}')
        adopted.append((name, pr))
    adopted_names = {n for n, _ in adopted}
    os.makedirs(f'{ROOT}/{out}', exist_ok=True)

    def done(n):
        f = f'{ROOT}/{out}/{n}/summary.json'
        return os.path.exists(f) and json.load(open(f)).get('stopped') == 'done'

    arms = [(n, ov) for n, ov in RUNGS[rung].items() if not done(n) and n not in adopted_names]
    print(f'{len(arms)} arms to run ({len(RUNGS[rung]) - len(arms)} already done)', flush=True)
    env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    running = []
    while arms or running or adopted:
        def alive(pr):
            try:
                return pr.is_running() and pr.status() != psutil.STATUS_ZOMBIE
            except psutil.NoSuchProcess:
                return False
        for name, pr in [a for a in adopted if not alive(a[1])]:
            adopted.remove((name, pr))
            print(f'finished {name} (adopted)' if done(name) else   # (an arm of another rung reads as unfinished here)
                  f'adopted {name} exited without a finished summary in {out}/: not rerun by this launch', flush=True)
        while arms and len(running) + len(adopted) < jobs:
            name, ov = arms.pop(0)
            kv = [f'{k}={v}' for k, v in {**CONTROL, **ov}.items()]
            log = open(f'{ROOT}/{out}/{name}.log', 'w')
            p = subprocess.Popen([PY, '-u', os.path.join(HERE, 'run.py'), '--name', name, '--battery', out, *kv],
                                 stdout=log, stderr=subprocess.STDOUT, cwd=os.path.dirname(os.path.dirname(HERE)),
                                 env=env)
            running.append((name, p, log))
            print(f'started {name} (pid {p.pid})', flush=True)
        ended = [r for r in running if r[1].poll() is not None]   # bounded: each arm stops itself at max_minutes
        for name, p, log in ended:
            log.close()
            running.remove((name, p, log))
            print(f'finished {name}: exit {p.returncode}', flush=True)
        if not ended:
            time.sleep(2.0)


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


# u1a: the u1 screen, TB seed 0 only (29 runs); winners get more seeds in later stages
RUNGS['u1a'] = {k: v for k, v in RUNGS['u1'].items() if k.endswith('_s0')}

# ---------------------------------------------------------------- harder unconditional problems (overnight 2026-12-02)
# One axis at a time from U-Base: U-Many (16 basins, weight_spread 2.5: top 47%, 7 under 1%, smallest 3e-5; lowest
# barrier 25 kT), U-Dim8 (N 8; 262 kT), U-Dim12 (N 12; 981 kT). For each: the fresh-draw MLE floor (default flow,
# 20000 steps) and the hot MLE start (2048 exact draws x 4 kicks at 2.5 sigma, like S_U).
_UP = {'UM': dict(_U, M=16, weight_spread=2.5), 'U8': dict(_U, N=8, kinds='bc' * 4),
       'U12': dict(_U, N=12, kinds='bc' * 6)}
for _k, _v in _UP.items():
    _START[f'S_{_k}'] = dict(_v, noise=0.05)
RUNGS['u2_prep'] = {**{f'S_{k}': dict(_START[f'S_{k}'], tb_steps=0, save_mle=f'{STARTS}/S_{k}.pt') for k in _UP},
                    **{f'floor_{k}': dict(v, **_MLE, mle_fresh=1, seed=0) for k, v in _UP.items()}}

# ---------------------------------------------------------------- overnight review round 1 (2026-12-01 ~22:20) redesign
# The u1a screen stored EXACT draws, where block 1 showed level routes cannot be told apart (S_B exact rows: every level
# 0.18-0.30; crystal-law rows: 0.25-0.54); it is stopped after 2 arms. u1b screens the routes on crystal-producible
# stored rows from a minima-producible hot start. S_Uw: MLE on the 4 found basin centres, 512 copies each kicked by
# Gaussian noise 0.05 (2.5 sigma, hot and mode-covering, like S_U but from minima). Stored rows: the centres kicked
# (512 copies each = 2048 rows) at one basin width (cw, thermal) or by the crystal's log-uniform law 0.05-2.15 sigma (cf).
# head2 / zc without head prefit (it scored uncounted draws and fitted the wrong target; the head settles within ~50 steps).
_START['S_Uw'] = dict(_U, mle_rows='centres', mle_copies=512, kick_law='gauss', noise=0.05)
RUNGS['u1b_start'] = {'S_Uw': dict(_START['S_Uw'], tb_steps=0, save_mle=f'{STARTS}/S_Uw.pt')}
_UROWS = {'cw': dict(tb_rows='centres_kicked', tb_kick_law='gauss', tb_noise=0.02, tb_copies=512),
          'cf': dict(tb_rows='centres_kicked', tb_kick_law='loguni', tb_kick_lo=0.05, tb_kick_hi=2.15, tb_copies=512),
          # 'ch': thermal rows shaped by each basin's own widths (Hessian at the minimum); = 'cw' on round basins.
          # On stretched basins 'cw' is isotropic: ~10 nats above the minimum instead of the thermal N/2 = 2.
          'ch': dict(tb_rows='centres_kicked', tb_kick_law='hess', tb_noise=0.02, tb_copies=512)}
_UTB2 = dict(tb_steps=6000, tb_ramp=2000, tb_decay_steps=1500, max_minutes=60.0)
_ROUTES2 = {'livepool': dict(center='mean', beta=40.0), 'fk2': dict(center='fwd_mean', beta_fwd=2.0),
            'meandet': dict(center='mean_detached', beta_fwd=2.0), 'mest': dict(center='mest', beta_fwd=2.0),
            'mestmadf': dict(center='mest', knee_mad=1.345, knee_side='fresh'),
            'head2': dict(center='head', beta_fwd=2.0), 'zc': dict(loss='zc', head_target='mean'),
            'exactz': dict(center='exact', beta_fwd=2.0)}
RUNGS['u1b'] = {k: dict(v, **_UTB2) for k, v in _from('S_Uw', {
    f'{rw}_{r}_lr3e-4': dict(rv, **_UROWS[rw], tb_lr=3e-4) for rw in ('cf', 'cw') for r, rv in _ROUTES2.items()},
    seeds=(0,)).items()}

# u2_prep (supersedes the exact-draw u2_prep above): minima-producible hot starts (found centres, equal copies, Gaussian
# kicks of 2.5 sigma; Hessian-shaped on stretched basins) and fresh-draw MLE floors for the harder problems, one axis
# at a time from U-Base: U-Many (M 16, weight_spread 2.5; anchors 'equal' so all 16 basins are found and MLE sees FLAT
# weights, as minima carry no weights: TB must move the mass), U-Str (stretched: aniso 10), U-Dim8 (N 8). A
# heat-matched U-Dim8 start (noise 0.0372: start KL like S_Uw's, review round 2) separates start heat from dimension.
_UP2 = {'UM': dict(_U, M=16, weight_spread=2.5, anchor_mode='equal'), 'US': dict(_U, aniso=10.0),
        'U8': dict(_U, N=8, kinds='bc' * 4)}
_MINW = dict(mle_rows='centres', kick_law='gauss', noise=0.05)
for _k, _v in _UP2.items():
    _START[f'S_{_k}w'] = {**_v, **_MINW, 'mle_copies': 2048 // _v['M'], **({'kick_law': 'hess'} if _k == 'US' else {})}
_START['S_U8wk'] = dict(_START['S_U8w'], noise=0.0372)   # centres + kick: per-row KL 0.5(1/T - 1 + ln T), T = (noise/sigma)^2; 0.0372 matches S_Uw's measured start KL 2.12 at N 8
RUNGS['u2_prep'] = {**{f'S_{k}w': dict(_START[f'S_{k}w'], tb_steps=0, save_mle=f'{STARTS}/S_{k}w.pt') for k in _UP2},
                    'S_U8wk': dict(_START['S_U8wk'], tb_steps=0, save_mle=f'{STARTS}/S_U8wk.pt'),
                    **{f'floor_{k}': dict(v, **_MLE, mle_fresh=1, seed=0) for k, v in _UP2.items()}}


def ustage(start, routes, rows, lrs=('3e-4',), seeds=(0,), extra=None):
    """Arms for one unconditional stage: TB from saved start `start` for each route (name in _ROUTES2 or a dict), each
    stored-row recipe (name -> overrides; _UROWS names allowed), TB LR and TB seed; 6000 TB steps, 2000-step ramp,
    1500-step cosine decay; per-basin readout on (strat_samples 512)."""
    arms = {}
    for rn in routes:
        rv = _ROUTES2[rn] if isinstance(rn, str) else rn[1]
        rn = rn if isinstance(rn, str) else rn[0]
        for wn in rows:
            wv = _UROWS[wn] if isinstance(wn, str) else wn[1]
            wn = wn if isinstance(wn, str) else wn[0]
            for lr in lrs:
                arms[f'{wn}_{rn}_lr{lr}'] = dict(rv, **wv, tb_lr=float(lr), **(extra or {}))
    return {k: {**v, **_UTB2, 'strat_samples': 512, **(extra or {})} for k, v in _from(start, arms, seeds=seeds).items()}


# ---------------------------------------------------------------- stages after the u1b read (2026-12-01 ~23:20)
# u1b (cf rows, LR 3e-4, seed 0): levels at log Z win -- mest 0.018 and head2 0.018 (end median; floor 0.03), both hold
# within the bar from 0.33M calls; mean levels 0.115-0.159 and too cold (T 0.74-0.81). u1c confirms on U-Base: seeds 1-2
# at 3e-4, LR 1e-3 (calls), and a half-length run (3000 TB steps, 1000 ramp, 750 decay: half the calls).
_HALF = dict(tb_steps=3000, tb_ramp=1000, tb_decay_steps=750)
RUNGS['u1c'] = {**ustage('S_Uw', ['mest', 'head2'], ['cf'], seeds=(1, 2)),
                **ustage('S_Uw', ['mest', 'head2'], ['cf'], lrs=('1e-3',), seeds=(0, 1)),
                **{k.replace('_lr3e-4', '_lr3e-4_half'): dict(v, **_HALF)
                   for k, v in ustage('S_Uw', ['mest', 'head2'], ['cf'], seeds=(0, 1)).items()}}
# harder problems: the two winners, the exact-log Z reference and the live pooled loss as the baseline; 2048 stored
# rows on every problem (16 basins x 128 on U-Many). U-Many: equal copies (minima carry no weights) and mass copies
# (harmonic estimate). U-Str: Hessian-shaped thermal rows 'ch' and the crystal law 'cf'. U-Dim8: from the hot start and
# the heat-matched one.
_R4 = ['mest', 'head2', 'exactz', 'livepool']
_cf128 = dict(_UROWS['cf'], tb_copies=128)
RUNGS['u2m'] = ustage('S_UMw', _R4, [('cf', _cf128), ('cfm', dict(_cf128, tb_copies_by='mass'))])
RUNGS['u2s'] = ustage('S_USw', _R4, ['ch', 'cf'])
RUNGS['u2d'] = {**ustage('S_U8w', _R4, ['cf']), **ustage('S_U8wk', ['mest', 'head2'], ['cf'])}

# u3 (U-Base, protocol knobs around the winners): MLE start heat -- S_Uc, the crystal-like narrow start (centres kicked
# log-uniformly 0.05-2.15 sigma; T ~0.5 at hand-over) vs the hot S_Uw; and draws per step -- 64 fresh + 16 stored per
# step (a quarter of the calls per step, same 6000 steps) vs 256 + 64.
_START['S_Uc'] = dict(_U, mle_rows='centres', mle_copies=512, kick_law='loguni', kick_lo=0.05, kick_hi=2.15)
RUNGS['u3_start'] = {'S_Uc': dict(_START['S_Uc'], tb_steps=0, save_mle=f'{STARTS}/S_Uc.pt')}
RUNGS['u3'] = {**ustage('S_Uc', ['mest', 'head2', 'livepool'], ['cf'], seeds=(0, 1)),
               **{k.replace('_lr3e-4', '_lr3e-4_b64'): dict(v, fwd_per_cond=64, bwd_per_cond=16)
                  for k, v in ustage('S_Uw', ['mest', 'head2'], ['cf'], seeds=(0, 1)).items()}}

# queues for the full machine: the U-Base screen + confirm in one launcher; the harder problems (after u2_prep's
# starts exist) in another
RUNGS['u1bc'] = {**RUNGS['u1b'], **RUNGS['u1c']}
RUNGS['u2'] = {**RUNGS['u2m'], **RUNGS['u2s'], **RUNGS['u2d']}

# u4 (after the u2m / u2s read, 2026-12-02 ~01:00). U-Many, equal copies, level at log Z: end median 0.110-0.118 (floor
# 0.064, bar 0.164) but the held-LR evals never stay under the bar (0.18-0.25 at 3e-4), and basin 4 (4.3% of p, 14 sigma
# from basin 9) reads 0.70-0.75x in every route incl. exact log Z; mass copies starve the 0.2-0.5% basins (0.1-0.6x).
# U-Str, Hessian-shaped rows: mest / head2 / exactz pass on seed 0. u4: the U-Many floor again with the per-basin
# readout (is basin 4's deficit the flow's, before any TB?), U-Many equal copies on seed 1 and at a held LR of 1e-4,
# and U-Str 'ch' seeds 1-2.
RUNGS['u4'] = {'floor_UMs': dict(RUNGS['u2_prep']['floor_UM'], strat_samples=512),
               **ustage('S_UMw', ['mest', 'head2'], [('cf', _cf128)], seeds=(1,)),
               **ustage('S_UMw', ['mest', 'head2'], [('cf', _cf128)], lrs=('1e-4',), seeds=(0, 1)),
               **ustage('S_USw', ['mest', 'head2'], ['ch'], seeds=(1, 2))}

# u5 U-Sub (review round 3, goals lens: every rung so far hands TB every basin; a crystal search finds only part of the
# support). U-Base with the search finding 3 of the 4 basins (S_Us3w) or 2 (S_Us2w): MLE and TB stored rows hold only the
# found basins, so the missing ones can come only from q's fresh draws. Measurement first, no exploration knob: does
# any level route recover an unfound basin, and what does missing one do to the found ones?
_START['S_Us3w'] = dict(_START['S_Uw'], anchor_mode='subset', anchor_modes=3)
_START['S_Us2w'] = dict(_START['S_Uw'], anchor_mode='subset', anchor_modes=2)
RUNGS['u5_start'] = {k: dict(_START[k], tb_steps=0, save_mle=f'{STARTS}/{k}.pt') for k in ('S_Us3w', 'S_Us2w')}
RUNGS['u5'] = {**ustage('S_Us3w', _R4, ['cf']), **ustage('S_Us2w', ['mest', 'head2'], ['cf'])}

# u6: settling arms from review round 3 (protocol lens), all with the core per-basin readout.
#  - U-Base: is a level 1.8 nats below log Z enough on its own to fail like the mean levels (exact log Z - 1.8)?
#  - U-Base: mest / head2 cf TB seed 0 again (u1b's seed 0 had no per-basin readout), and from a second MLE start
#    (S_Uw1: MLE seed 1; every earlier seed shared one start).
#  - U-Many: mass copies on TB seed 1 (pairs u4's equal-copy seed 1).
#  - U-Str: crystal-law rows on TB seed 1 (pairs u4's ch seeds), and Hessian-shaped rows with the widths mis-scaled
#    (kick 1.5x and 0.67x the thermal width): on these Gaussian basins ch at the thermal width is p itself, so only a
#    mis-scaled ch says whether the shape, not the oracle, carries the result.
_START['S_Uw1'] = dict(_START['S_Uw'], seed=1)
RUNGS['u6_start'] = {'S_Uw1': dict(_START['S_Uw1'], tb_steps=0, save_mle=f'{STARTS}/S_Uw1.pt')}
RUNGS['u6'] = {**ustage('S_Uw', [('exactk18', dict(_ROUTES2['exactz'], level_kappa=-1.8))], ['cf']),
               **ustage('S_Uw', ['mest', 'head2'], ['cf']),
               **ustage('S_Uw1', ['mest', 'head2'], ['cf']),
               **ustage('S_UMw', ['mest'], [('cfm', dict(_cf128, tb_copies_by='mass'))], seeds=(1,)),
               **ustage('S_USw', ['mest'], ['cf'], seeds=(1,)),
               **ustage('S_USw', ['mest'], [('ch15', dict(_UROWS['ch'], tb_noise=0.03)),
                                           ('ch067', dict(_UROWS['ch'], tb_noise=0.0133))])}

# u7 (after reading the u2 KL curves): on U-Many, U-Str and U-Dim8 the held 3e-4 LR parks KL at 0.2-0.3 nats with
# spikes to 1.0, and the 1500-step cosine decay alone brings it to floor + 0.03: the end is set by the LR schedule.
# Schedules on the two problems still short of the bar during the hold, mest route: decay over the whole post-ramp
# (ramp 2000, cosine over 4000), and a held 1e-4 (U-Dim8; U-Many's 1e-4 is in u4). Read with u_table --whole.
_DEC4 = dict(tb_decay_steps=4000)
RUNGS['u7'] = {**ustage('S_U8w', ['mest'], ['cf'], extra=_DEC4), **ustage('S_U8w', ['mest'], ['cf'], lrs=('1e-4',)),
               **ustage('S_UMw', ['mest'], [('cf', _cf128)], extra=_DEC4)}
RUNGS['u7'] = {k.replace('_lr3e-4_s', '_lr3e-4_dec4_s') if v.get('tb_decay_steps') == 4000 else k: v
               for k, v in RUNGS['u7'].items()}

# u8 (after the u3 / u5 / u6 read, 2026-12-02 02:05). (a) The crystal-like narrow start S_Uc hands TB a cold q (T 0.67)
# and mest / head2 end at 0.15-0.22 nats (hot start 0.018), still falling at 6000 steps, with ~98% of fresh rows past
# their knee of 2: is the fresh-side knee capping how fast q heats? mest at fresh knees 5 and 10, and the MAD knee on
# the fresh side. CORRECTION (review round 4): 0.98 was the level position (lvl_pos), not the knee share; sat_f was
# 0.39 at TB entry falling to 0.03-0.08. Under mest a wider fresh knee also lowers the level, so these arms confound
# knee and level. (b) Draws per step: 64 + 16 per step reached the bar at 0.09M calls (first crossing) vs 0.27-0.33M at
# 256 + 64; push to 32 + 8 and 16 + 4 on U-Base (2 TB seeds), and try 64 + 16 on U-Many and U-Dim8.
def _b(arms, f, b):
    return {k.replace('_lr', f'_b{f}_lr'): dict(v, fwd_per_cond=f, bwd_per_cond=b) for k, v in arms.items()}
RUNGS['u8'] = {**ustage('S_Uc', [('mestk5', dict(_ROUTES2['mest'], beta_fwd=5.0)),
                                 ('mestk10', dict(_ROUTES2['mest'], beta_fwd=10.0)), 'mestmadf'], ['cf']),
               **_b(ustage('S_Uw', ['mest'], ['cf'], seeds=(0, 1)), 32, 8),
               **_b(ustage('S_Uw', ['mest'], ['cf'], seeds=(0, 1)), 16, 4),
               **_b(ustage('S_U8w', ['mest'], ['cf']), 64, 16),
               **_b(ustage('S_UMw', ['mest'], [('cf', _cf128)]), 64, 16)}

# u9 (after the u8 / u7 / u6 / u4 read, 2026-12-02 03:45). (a) Rows narrower than the basin cool q: on U-Str 'ch' at
# 0.67x the thermal width ends 0.197 (1.0x: 0.077-0.084, 1.5x: 0.088); on the narrow start S_Uc wider fresh knees made
# it colder (knee 5: 0.37, knee 10: 0.52; level 0.7-1.1 below log Z), so the knee is not what caps its heating. The
# crystal law 'cf' has radius <= 2.15 sigma, below the thermal radius sigma sqrt(N) at N 8 and in its tail at N 4.
# 'cfw': the same law out to 1.75 sigma sqrt(N) (~97th percentile of the thermal radius). On S_Uc: exact log Z (is the
# level the cap?), cfw and thermal 'cw' rows (is row reach the cap?), and cf at twice the TB steps (just slow?); cfw on
# the hot start and the harder problems (does reach help or cost?). (b) 64 + 16 per step at EQUAL calls (4x the steps,
# ramp and decay) on U-Dim8 and U-Many, where 6000 steps of 64 + 16 ended 0.165 and 0.234.
def _cfw(N, copies=512):
    return dict(_UROWS['cf'], tb_kick_hi=round(1.75 * math.sqrt(N), 2), tb_copies=copies)
_X4 = dict(tb_steps=24000, tb_ramp=8000, tb_decay_steps=6000, max_minutes=90.0)
RUNGS['u9'] = {**_b({k.replace('_lr3e-4', '_lr3e-4_x4'): v for k, v in ustage('S_U8w', ['mest'], ['cf'], extra=_X4).items()}, 64, 16),
               **ustage('S_Uc', ['exactz'], ['cf']),
               **ustage('S_Uc', ['mest'], [('cfw', _cfw(4)), 'cw']),
               **_b({k.replace('_lr3e-4', '_lr3e-4_x4'): v for k, v in ustage('S_UMw', ['mest'], [('cf', _cf128)], extra=_X4).items()}, 64, 16),
               **{k.replace('_lr3e-4', '_lr3e-4_long'): v for k, v in ustage('S_Uc', ['mest'], ['cf'], extra=dict(tb_steps=12000)).items()},
               **ustage('S_Uw', ['mest'], [('cfw', _cfw(4))]),
               **ustage('S_UMw', ['mest'], [('cfw', _cfw(4, 128)), ('cw', dict(_UROWS['cw'], tb_copies=128))]),
               **ustage('S_U8w', ['mest'], [('cfw', _cfw(8))])}

# u10 (review round 4, ~04:30): (a) delete the stored-row lift: at L = log Z the fixed point q = p does not depend on the
# stored rows, but a mean stored pull (pull_b < 0, sustained by haze) turns the stored term into an MLE onto the row
# law, and the crystal law's density ~ r^-N is a spike at the minima. center exact_nolift (L = log Z + the stored rows'
# mean offset, so the mean pull is ~0) on the narrow start (2 TB seeds) and on U-Str's narrow thermal rows (ch067).
# (b) live-faithful level routes: the live unconditional_tb trains q by per-row TB on stored rows only at knee 80
# against a head fitted to the MEAN of fresh log w (toy 'zc'); the same with the head on the log-mean-exp (one key).
# (c) floor seeds (U-Many 1-2, U-Dim8 1; readout on): the U-Many floor's two streams read 0.0635 and 0.102.
# (d) start heat at no energy cost: the narrow start's MLE with its kick range out to 1.75 sigma sqrt(N) (S_Ucw).
# (e) is the small-batch call advantage the step-counted ramp? 256 + 64 with a 500-step ramp, 2 seeds.
# (f) ch067 on a second TB seed (its fail was one excursion in the decay).
_START['S_Ucw'] = dict(_START['S_Uc'], kick_hi=3.5)
_ZC = {'zcm80': dict(loss='zc', head_target='mean', beta=80.0), 'zcl80': dict(loss='zc', head_target='lme', beta=80.0)}
_NL = ('nolift', dict(center='exact_nolift', beta_fwd=2.0))
RUNGS['u10'] = {'S_Ucw_start': dict(_START['S_Ucw'], tb_steps=0, save_mle=f'{STARTS}/S_Ucw.pt'),
                **ustage('S_Uc', [_NL], ['cf'], seeds=(0, 1)),
                **ustage('S_Uc', [(k, v) for k, v in _ZC.items()], ['cf']),
                'floor_UMs1': dict(RUNGS['u2_prep']['floor_UM'], strat_samples=512, seed=1),
                'floor_U8s1': dict(RUNGS['u2_prep']['floor_U8'], strat_samples=512, seed=1),
                **ustage('S_USw', [_NL], [('ch067', dict(_UROWS['ch'], tb_noise=0.0133))]),
                **ustage('S_Uw', [(k, v) for k, v in _ZC.items()], ['cf']),
                **{k.replace('_lr3e-4', '_lr3e-4_r500'): v
                   for k, v in ustage('S_Uw', ['mest'], ['cf'], seeds=(0, 1), extra=dict(tb_ramp=500)).items()},
                'floor_UMs2': dict(RUNGS['u2_prep']['floor_UM'], strat_samples=512, seed=2),
                **ustage('S_USw', ['mest'], [('ch067', dict(_UROWS['ch'], tb_noise=0.0133))], seeds=(1,)),
                **ustage('S_Ucw', ['mest', 'head2'], ['cf'])}   # last: they load S_Ucw_start's output
# (g) live reach (CPU read 2026-12-02 ~05:00, MIPCAS prior mipcas_elj_oct05a_k10_v2.pt vs the Hessian sidecar
# anchor_shapes_e01bd1.pt): the live MLE children and TB stored rows are log-uniform kicks of radius 0.0032-0.075
# latent against a thermal rms radius ~0.23 (0.014-0.33x; kept-row median 0.04x), 11% of stored rows the minima
# themselves. Toy analogue at N 4 (thermal radius 2 sigma): radius 0.028-0.66 sigma, for the MLE start (S_Ul) and the
# stored rows ('cl'). TB from it with live-reach rows, with crystal-law cf rows, and with the lift deleted.
_START['S_Ul'] = dict(_START['S_Uc'], kick_lo=0.028, kick_hi=0.66)
_cl = dict(_UROWS['cf'], tb_kick_lo=0.028, tb_kick_hi=0.66)
RUNGS['u10'] = {**{k: v for k, v in RUNGS['u10'].items() if k == 'S_Ucw_start'},
                'S_Ul_start': dict(_START['S_Ul'], tb_steps=0, save_mle=f'{STARTS}/S_Ul.pt'),
                **{k: v for k, v in RUNGS['u10'].items() if k != 'S_Ucw_start'},
                **ustage('S_Ul', ['mest', _NL], [('cl', _cl)]), **ustage('S_Ul', ['mest'], ['cf'])}

# u11 (after the u10 read, 2026-12-02 ~05:45): the hot start S_Uw (MLE on the minima with Gaussian kicks of 2.5 basin
# widths per coordinate) reaches the bar at 0.2-0.33M calls; every log-uniform start (S_Uc 0.05-2.15, S_Ucw out to 3.5,
# S_Ul at live reach 0.028-0.66 widths) ends 0.13-0.19 at 6000 TB steps whatever the stored rows or level. MLE costs no
# energy calls on the crystal, so the start's kick law is a free knob: Gaussian MLE kicks at 1.0 and 1.5 basin widths
# (S_Ug10, S_Ug15) against 2.5 (S_Uw), then mest on cf rows.
_START['S_Ug10'] = dict(_START['S_Uw'], noise=0.02)
_START['S_Ug15'] = dict(_START['S_Uw'], noise=0.03)
RUNGS['u11'] = {**{f'{k}_start': dict(_START[k], tb_steps=0, save_mle=f'{STARTS}/{k}.pt') for k in ('S_Ug10', 'S_Ug15')},
                **ustage('S_Ug10', ['mest'], ['cf']), **ustage('S_Ug15', ['mest'], ['cf'])}

# m1 (owner, 2026-12-02 ~16:30): learning to train. MLE only, on FRESH exact draws of the target every step (no
# stored rows, no level, no TB), so only the model and the optimizer move the KL curve. The flow is the crystal NF's
# (configs/mk_dev.yaml flow.nf: 1 block, causal-transformer conditioner 256 x 4 layers x 8 heads, 32 bins, bin floor
# 1e-7, tied derivatives 2.0, context 128 / 512); one knob changed per arm from that baseline (M1B, LR 3e-4, batch 512,
# Adam betas (0.9, 0.999), 20000 steps, cosine decay to 0.1x over the last 5000). U-Base, seed 0 (+ a baseline seed 1
# for the run-to-run spread). Question: which settings make KL(p||q) fall faster per step and per second, and which
# change the slope rather than shift the curve. Readout: the KL curve (metrics.jsonl every 1000 steps; trace.jsonl
# loss every 10), steps to KL 0.1 / 0.05, converged or still falling. Not in this round: weight averaging (EMA) and
# reduce-on-plateau (not built).
_XNF = dict(conditioner='transformer', tf_width=256, tf_layers=4, tf_heads=8, tf_norm='layer', tf_mlp_ratio=4,
            tf_fp32=0, blocks=1, bins=32, min_bin_height=1e-7, tied=2.0, context_dim=128, context_hidden=512,
            hidden=512, depth=2)
_M1B = dict(_U, **dict(_MLE, max_minutes=240.0), mle_fresh=1, **_XNF, mle_lr=3e-4)
_M1 = {'B': {}, 'B_s1': dict(seed=1),
       'lr1e-4': dict(mle_lr=1e-4), 'lr1e-3': dict(mle_lr=1e-3),
       'cosall': dict(mle_decay_steps=19800),
       'bat128': dict(mle_batch=128), 'bat2048': dict(mle_batch=2048),
       'b2_099': dict(adam_b2=0.99), 'wd1e-4': dict(weight_decay=1e-4), 'clip1': dict(grad_clip=1.0),
       'L2': dict(tf_layers=2), 'L8': dict(tf_layers=8), 'W128': dict(tf_width=128), 'W512': dict(tf_width=512, mem_frac=0.2),
       'bins16': dict(bins=16), 'bins64': dict(bins=64),
       'made_ref': dict(conditioner='made', blocks=2, bins=8, hidden=64, depth=2, context_dim=32, context_hidden=64,
                        min_bin_height=0.0, tied=0.0, mle_lr=1e-3),
       'B_long': dict(mle_max=80000)}
RUNGS['m1'] = {f'M1{k}': dict(_M1B, **v) for k, v in _M1.items()}
RUNGS['m1_smoke'] = {'M1B_smoke': dict(_M1B, mle_max=600, mle_decay_steps=200, eval_every=200)}

if __name__ == '__main__':
    cmd, rung = sys.argv[1], sys.argv[2]
    opt = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    if cmd == 'run':
        launch(rung, int(opt('--jobs', 3)), opt('--as', None), opt('--adopt', ''))
    else:
        table(rung, opt('--as', None))
