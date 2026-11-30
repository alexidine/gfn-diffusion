"""The ladder's rungs as named arms of run.py, a launcher, and the result table.

    python analysis/toy_ladder/ladder.py run rung1 [--jobs 3]     (from energy_sampling/; logs beside the outputs)
    python analysis/toy_ladder/ladder.py table rung1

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
}


def launch(rung, jobs):
    os.makedirs(f'{ROOT}/{rung}', exist_ok=True)
    arms = list(RUNGS[rung].items())
    running = []
    while arms or running:
        while arms and len(running) < jobs:
            name, ov = arms.pop(0)
            kv = [f'{k}={v}' for k, v in {**CONTROL, **ov}.items()]
            log = open(f'{ROOT}/{rung}/{name}.log', 'w')
            p = subprocess.Popen([PY, '-u', os.path.join(HERE, 'run.py'), '--name', name, '--battery', rung, *kv],
                                 stdout=log, stderr=subprocess.STDOUT, cwd=os.path.dirname(os.path.dirname(HERE)))
            running.append((name, p, log))
            print(f'started {name} (pid {p.pid})', flush=True)
        name, p, log = running[0]
        p.wait()   # bounded: each arm stops itself at its max_minutes
        log.close()
        running.pop(0)
        print(f'finished {name}: exit {p.returncode}', flush=True)


def table(rung):
    rows = []
    for name in RUNGS[rung]:
        f = f'{ROOT}/{rung}/{name}/summary.json'
        if not os.path.exists(f):
            rows.append(f'{name:10s} (no summary)')
            continue
        s = json.load(open(f))
        c, me, e = s['config'], s['mle_end'], s['end']
        bar = s['first_below_kl_bar']
        tb = {k: (f"{bar[k]['wall_s']:.0f}" if k in bar else '-') for k in ('train', 'held')}
        rows.append(f"{name:10s} {c['M']:2d} {c['kinds']:5s} {s['mle_steps']:6d} {me['train']['kl_med']:8.4f} "
                    f"{e['train']['kl_med']:8.4f} {e['held']['kl_med']:8.4f} {e['held']['kl_p90']:8.4f} "
                    f"{e['held']['kl_mean_se'] if 'kl_mean_se' in e['held'] else float('nan'):7.4f} "
                    f"{e['held']['logz_is_err']:7.3f} {e['held']['logz_head_err']:7.3f} "
                    f"{e['train']['lost_modes']:3d}/{e['train']['big_modes']:<3d} "
                    f"{e['held']['lost_modes']:3d}/{e['held']['big_modes']:<3d} "
                    f"{e['train']['p_mass_unc']:6.3f} {e['train']['q_mass_unc']:6.3f} "
                    f"{tb['train']:>6s} {tb['held']:>6s} {s['wall_s']:6.0f}")
    print(f"{'arm':10s} {'M':>2s} {'rows':5s} {'MLE st':>6s} {'KLmle tr':>8s} {'KL tr':>8s} {'KL held':>8s} "
          f"{'p90 held':>8s} {'SE held':>7s} {'dlnZ IS':>7s} {'dlnZ hd':>7s} {'lost tr':>7s} {'lost he':>7s} "
          f"{'pUnc':>6s} {'qUnc':>6s} {'t<bar':>6s} {'t<barH':>6s} {'wall':>6s}")
    print('\n'.join(rows))


if __name__ == '__main__':
    cmd, rung = sys.argv[1], sys.argv[2]
    if cmd == 'run':
        jobs = int(sys.argv[sys.argv.index('--jobs') + 1]) if '--jobs' in sys.argv else 3
        launch(rung, jobs)
    else:
        table(rung)
