"""The benchmark protocol for one molecule, end to end and resumable: Day's reference, each sampler's raw samples, the
shared optimisation, scoring against the reference, an optional COMPACK calibration of the identity tolerance, and the
report. Each step is one of the protocol modules run as a subprocess, its output kept under OUT_DIR and its log under
OUT_DIR/logs; a step whose output exists is skipped (``--redo STEP`` reruns it and everything after it).

Samplers (repeatable, any mix):
  --random N                          random search, ``protocol_random csd:N`` over --groups (or Day's 26)
  --model NAME=CHECKPOINT,CONFIG,N[,WEIGHTS]   one of our checkpoints (``protocol_model``; WEIGHTS uniform|csd|level,
                                      default csd; level also takes --panel)
  --samples NAME=DIR                  raw samples made elsewhere (DIR/cifs/*.cif or *.extxyz, e.g. MolCrystalFlow)

The energy, force tolerance, step cap (largest of --depths) and window are arguments, so the owner's settings go in
without code changes. Identity: --tolerance T, or --calibrate (protocol_compack on this molecule's score file, then the
report reads it at --level).

usage (licensed CSD Python API; GPU for refine and score):
    python -m eval.day_bench.run_bench OUT_DIR REFCODE [--random N] [--model ...] [--samples ...]
        [--groups 2,14,19,61] [--window 10] [--depths 0,10,30,100,300,500] [--energy exp6] [--f_tol 0.01]
        [--tolerance T | --calibrate] [--level 15/20] [--seed 0] [--device cuda] [--redo STEP] [--dry_run]
"""
import argparse
import os
import subprocess
import sys

D = 'D:/crystal_datasets'
LANDSCAPES = f'{D}/day1000_fitdma/FIT-DMA_Landscapes'
CORRECTED = 'C:/Users/mikem/Downloads/Delta-ML_Corr_Landscapes.zip'
STEPS = ('reference', 'reference_refine', 'samples', 'refine', 'score', 'calibrate', 'report')
THREAD_VARS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')


def samplers(a):
    """[(name, kind, spec)] from the command line, names unique."""
    out = [('random', 'random', str(n)) for n in a.random[-1:]]
    for s in a.model:
        name, rest = s.split('=', 1)
        out.append((name, 'model', rest))
    for s in a.samples:
        name, rest = s.split('=', 1)
        out.append((name, 'samples', rest))
    names = [n for n, _, _ in out]
    if len(set(names)) != len(names) or not names:
        raise ValueError(f'samplers need unique names, at least one: {names}')
    return out


def plan(a, conformer='<conformer>'):
    """[(step, sampler or None, done marker, argv)] in order."""
    o, ref = a.out_dir, os.path.join(a.out_dir, 'ref')
    m = [sys.executable, '-m']
    depths = sorted(int(k) for k in a.depths.split(','))
    groups = [] if a.groups is None else ['--groups', a.groups]
    refine = ['--depths', ','.join(map(str, depths)), '--energy', a.energy, '--f_tol', str(a.f_tol), '--device', a.device]
    steps = [('reference', None, os.path.join(ref, 'reference.csv'),
              m + ['eval.day_bench.day_landscape', ref, a.refcode, os.path.join(a.landscapes, a.refcode.lower()),
                   '--window', str(a.window)] + (['--corrected', a.corrected] if a.corrected else []) + groups),
             ('reference_refine', None, os.path.join(ref, f'refine_{a.energy}.csv'),
              m + ['eval.day_bench.protocol_refine', ref, ref, a.refcode, conformer, '--depths', f'0,{max(depths)}',
                   '--energy', a.energy, '--f_tol', str(a.f_tol), '--device', a.device])]
    sources = []
    for name, kind, spec in samplers(a):
        raw = spec if kind == 'samples' else os.path.join(o, name)
        if kind == 'random':
            steps.append(('samples', name, os.path.join(raw, 'cifs'),
                          m + ['eval.day_bench.protocol_random', raw, a.refcode, conformer, f'csd:{spec}', str(a.seed)]
                          + groups))
        elif kind == 'model':
            parts = spec.split(',')
            ck, cfg, n = parts[:3]
            weights = parts[3] if len(parts) > 3 else 'csd'
            panel = ['--panel', a.panel] if weights == 'level' and a.panel is not None else []
            steps.append(('samples', name, os.path.join(raw, 'allocation.json'),
                          m + ['eval.day_bench.protocol_model', raw, a.refcode, conformer, ck, cfg, n, str(a.seed),
                               '--weights', weights, '--device', a.device] + panel))
        refined = os.path.join(o, f'{name}_refined')
        steps.append(('refine', name, os.path.join(refined, f'refine_{a.energy}.csv'),
                      m + ['eval.day_bench.protocol_refine', raw, refined, a.refcode, conformer] + refine))
        sources.append(f'{name}={refined}')
    npz = os.path.join(o, 'score.npz')
    steps.append(('score', None, npz, m + ['eval.day_bench.protocol_score', npz, a.refcode, ref] + sources
                  + ['--energy', a.energy, '--device', a.device]))
    identity = ['--tolerance', str(a.tolerance)] if a.tolerance is not None else []
    if a.calibrate:
        cal = os.path.join(o, 'calibration')
        steps.append(('calibrate', None, os.path.join(cal, 'compack_calibration.csv'),
                      m + ['eval.day_bench.protocol_compack', npz, cal, '--workers', str(getattr(a, 'threads', 3))]))
        identity = ['--calibration', os.path.join(cal, 'compack_calibration.csv'), '--level', a.level]
    if not identity:
        raise ValueError('identity: pass --tolerance or --calibrate')
    steps.append(('report', None, None, m + ['eval.day_bench.protocol_report', npz, os.path.join(o, 'report')]
                  + sources + identity + ['--window', str(a.report_window), '--energy', a.energy]))
    return steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out_dir')
    ap.add_argument('refcode')
    ap.add_argument('--random', type=int, action='append', default=[])
    ap.add_argument('--model', action='append', default=[])
    ap.add_argument('--samples', action='append', default=[])
    ap.add_argument('--groups', default=None, help="restrict the reference and random search to these space groups")
    ap.add_argument('--landscapes', default=LANDSCAPES)
    ap.add_argument('--corrected', default=CORRECTED if os.path.exists(CORRECTED) else None)
    ap.add_argument('--window', type=float, default=10.0, help='reference structures kept, kJ/mol')
    ap.add_argument('--report_window', type=float, default=8.0, help='modes counted in the report, kJ/mol')
    ap.add_argument('--depths', default='0,10,30,100,300,500')
    ap.add_argument('--energy', default='exp6')
    ap.add_argument('--f_tol', type=float, default=0.01)
    ap.add_argument('--tolerance', type=float, default=None)
    ap.add_argument('--calibrate', action='store_true')
    ap.add_argument('--level', default='15/20')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--panel', default=None,
                    help='level-weighted models: the panel file of their checkpoint (eval/day_bench/level_panel.py)')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--threads', type=int, default=3,
                    help='CPU threads per step (and COMPACK workers): the shared machine allows 3 processes x 3 threads')
    ap.add_argument('--redo', default=None, choices=STEPS)
    ap.add_argument('--dry_run', action='store_true')
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out_dir, 'logs'), exist_ok=True)
    conf_file = os.path.join(a.out_dir, 'ref', 'conformer.txt')
    redo_from = None if a.redo is None else STEPS.index(a.redo)
    for k, (step, who, done, argv) in enumerate(plan(a)):
        if os.path.exists(conf_file):   # the conformer exists once the reference does
            with open(conf_file) as fh:
                argv = [fh.read().strip() if v == '<conformer>' else v for v in argv]
        label = step if who is None else f'{step}:{who}'
        forced = redo_from is not None and STEPS.index(step) >= redo_from
        if done is not None and os.path.exists(done) and not forced:
            print(f'[skip] {label} ({done} exists)', flush=True)
            continue
        print(f'[run ] {label}: {" ".join(argv[2:])}', flush=True)
        if a.dry_run:
            continue
        log = os.path.join(a.out_dir, 'logs', label.replace(':', '_') + '.log')
        env = dict(os.environ, **{v: str(a.threads) for v in THREAD_VARS})
        if a.device == 'cpu':
            env['CUDA_VISIBLE_DEVICES'] = '-1'
        with open(log, 'w', encoding='utf-8') as fh:
            r = subprocess.run(argv, stdout=fh, stderr=subprocess.STDOUT, env=env)
        with open(log, encoding='utf-8', errors='replace') as fh:
            tail = [ln.rstrip() for ln in fh if ln.strip() and 'Warning' not in ln and 'warnings.warn' not in ln][-3:]
        print('       ' + '\n       '.join(tail), flush=True)
        if r.returncode:
            raise SystemExit(f'{label} failed (exit {r.returncode}); log {log}')


if __name__ == '__main__':
    main()
