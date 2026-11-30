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
