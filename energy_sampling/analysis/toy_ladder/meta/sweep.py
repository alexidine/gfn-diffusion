"""Sweep designs for the TB-convergence meta-model: Latin-hypercube points over the dials, run as run.py arms.

    python analysis/toy_ladder/meta/sweep.py design <sweep> [--n 12 --batch A --seed 0 --replicates 2]
    python analysis/toy_ladder/meta/sweep.py run <sweep> --batch A [--jobs 3]
    (from energy_sampling/; outputs D:/crystal_datasets/local_runs/toy_ladder/<sweep>/, sweep names start with meta_)

`design` appends n points of a scrambled Latin hypercube (scipy.stats.qmc) over DIALS to <sweep>/design.json under a
batch label; with --replicates r, the batch's first point is repeated with seeds 1..r (the seed-noise estimate the
fit's resolution is judged against). `run` launches a batch's arms, at most --jobs at once, each with BASE + its point;
before each launch it writes <arm>/meta.json with run.py's file hash, so a harness change mid-sweep is visible in the
table (table.py `harness_sha`). Each arm stops itself at max_minutes, so `run` terminates."""
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LADDER = os.path.dirname(HERE)
ES = os.path.dirname(os.path.dirname(LADDER))
ROOT = 'D:/crystal_datasets/local_runs/toy_ladder'
PY = sys.executable
sys.path.insert(0, HERE)
from table import file_sha  # noqa: E402

# protocol held fixed across the pilot: the owner's default switch, a short TB at a held LR (no decay, so instability
# stays visible), evals every 200 steps
BASE = dict(M=4, switch='fresh', tb_steps=2000, tb_ramp=500, tb_decay_steps=0, eval_every=200, max_minutes=6.0)
# dial: (kind, range). 'log' = log-uniform on [lo, hi]; 'choice' = equal-width bins of the unit interval.
DIALS = {
    'sigma': ('log', (0.02, 0.15)),
    'N': ('choice', (1, 2, 3, 4)),
    'noise_over_sigma': ('log', (0.1, 2.0)),
    'tb_lr': ('log', (1e-5, 1e-3)),
    'hidden': ('choice', (32, 64, 128, 256)),
    'fwd_per_cond': ('choice', (4, 8, 16, 32)),
}


def point(u):
    """Unit-cube row -> run.py overrides."""
    p = {}
    for (k, (kind, rng)), x in zip(DIALS.items(), u):
        if kind == 'log':
            p[k] = float(math.exp(math.log(rng[0]) + x * (math.log(rng[1]) - math.log(rng[0]))))
        else:
            p[k] = rng[min(int(x * len(rng)), len(rng) - 1)]
    ov = {k: v for k, v in p.items() if k != 'noise_over_sigma'}
    ov['noise'] = round(p['noise_over_sigma'] * p['sigma'], 5)
    ov['sigma'] = round(p['sigma'], 5)
    ov['tb_lr'] = float(f"{p['tb_lr']:.3g}")
    ov['kinds'] = ('bc' * 4)[:p['N']]
    return ov


def design(sweep, n, batch, seed, replicates):
    from scipy.stats import qmc
    d = os.path.join(ROOT, sweep)
    os.makedirs(d, exist_ok=True)
    f = os.path.join(d, 'design.json')
    des = json.load(open(f)) if os.path.exists(f) else {'base': BASE, 'dials': DIALS, 'arms': {}}
    if any(a['batch'] == batch for a in des['arms'].values()):
        raise SystemExit(f'batch {batch} already in {f}')
    U = qmc.LatinHypercube(d=len(DIALS), seed=seed).random(n)
    for i, u in enumerate(U):
        des['arms'][f'{batch}{i:02d}'] = {'batch': batch, 'u': [round(float(x), 4) for x in u], 'ov': point(u)}
    for r in range(1, replicates + 1):
        des['arms'][f'{batch}00_s{r}'] = {'batch': batch, 'u': des['arms'][f'{batch}00']['u'],
                                          'ov': dict(des['arms'][f'{batch}00']['ov'], seed=r)}
    json.dump(des, open(f, 'w'), indent=1)
    for name, a in des['arms'].items():
        if a['batch'] == batch:
            print(name, a['ov'])
    return des


def run(sweep, batch, jobs):
    d = os.path.join(ROOT, sweep)
    des = json.load(open(os.path.join(d, 'design.json')))
    arms = [(k, a) for k, a in des['arms'].items() if a['batch'] == batch
            and not os.path.exists(os.path.join(d, k, 'summary.json'))]
    running = []
    while arms or running:
        while arms and len(running) < jobs:
            name, a = arms.pop(0)
            ov = {**des['base'], **a['ov']}
            os.makedirs(os.path.join(d, name), exist_ok=True)
            json.dump({'run_sha': file_sha(os.path.join(LADDER, 'run.py')), 'launched': time.strftime('%Y-%m-%d %H:%M:%S'),
                       'batch': batch, 'design_u': a['u'], 'concurrent_own': len(running) + 1},
                      open(os.path.join(d, name, 'meta.json'), 'w'), indent=1)
            log = open(os.path.join(d, f'{name}.log'), 'w')
            p = subprocess.Popen([PY, '-u', os.path.join(LADDER, 'run.py'), '--name', name, '--battery', sweep,
                                  *[f'{k}={v}' for k, v in ov.items()]], stdout=log, stderr=subprocess.STDOUT, cwd=ES)
            running.append((name, p, log))
            print(f'{time.strftime("%H:%M:%S")} started {name} (pid {p.pid})', flush=True)
        # wait on whichever finishes first (bounded: each arm stops at its max_minutes)
        while True:
            done = [x for x in running if x[1].poll() is not None]
            if done:
                break
            time.sleep(5)
        for name, p, log in done:
            log.close()
            running.remove((name, p, log))
            print(f'{time.strftime("%H:%M:%S")} finished {name}: exit {p.returncode}', flush=True)


if __name__ == '__main__':
    cmd, sweep = sys.argv[1], sys.argv[2]
    if not sweep.startswith('meta_'):
        raise SystemExit('sweep folders are named meta_<sweep>')
    opt = lambda k, dflt: type(dflt)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else dflt
    if cmd == 'design':
        design(sweep, opt('--n', 12), opt('--batch', 'A'), opt('--seed', 0), opt('--replicates', 0))
    elif cmd == 'run':
        run(sweep, opt('--batch', 'A'), opt('--jobs', 3))
    else:
        raise SystemExit('design or run')
