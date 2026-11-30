"""overfit_cap_nov30: is the policy flow big enough for many conditions? overfit_nov30's test (a fresh policy flow fitted to
stored children by condition-grouped backward VarGrad alone; analysis/overfit_fit/run_fit.py) on overfit_nov30's best
recipe: batch 400 (b400) with the LR held at 0.25 x base to step STEPS - 5,000 and then decayed geometrically to 0.025
x base (wsd). Two axes, each arm's condition count and children per condition in its <arm>.overfit.json:
  fixed rows, more conditions (about 7,500 children each): does fitting get harder as one flow serves more conditions?
    c50          50 conditions, every child (about 150 per condition)    the control
    c500_r15     500 conditions, 15 children each
    c2000_r4     2,000 conditions, 4 children each
  more conditions with all their rows (fewer passes over each row at the same steps):
    c500         500 conditions, every child
    c2000        2,000 conditions, every child
    c5000        5,000 conditions, every child
Read the training-row loss as a share of the flat model's on the same rows (fit.jsonl train_store loss / loss_flat;
diag.json loss / loss_flat): a share that rises with the condition count at fixed rows means the flow is short of
capacity for many conditions. Conditions are picked at random (seed 0) among those with >= 40 training rows; children
within a condition at random (seed 1). smoke: c50, SMOKE_STEPS steps. --local DIR writes every arm on the local
pool4_test prior at LOCAL_STEPS steps for the preflight."""
import argparse
import importlib.util
import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('o30', HERE.parent / 'overfit_nov30' / 'make.py')
o30 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(o30)
uni = o30.uni

TAG = 'overfit_cap_nov30'
STEPS, SMOKE_STEPS, LOCAL_STEPS = 20000, 300, 30
BATCH = 400
FIT_EVERY = 1000
TIME = '03:00:00'

#: arm -> (conditions, children per condition; 0 = every child)
ARMS = {'smoke': (50, 0), 'c50': (50, 0), 'c500_r15': (500, 15), 'c2000_r4': (2000, 4),
        'c500': (500, 0), 'c2000': (2000, 0), 'c5000': (5000, 0)}


def build(name, steps, **kw):
    n = min(steps, SMOKE_STEPS) if name == 'smoke' else steps
    sched = o30.schedule(n, hold_to=max(n - 5000, 1001))
    c = o30.base(name, n, batch=BATCH, sched=sched, **kw)
    c['tag'] = TAG if 'local' not in kw or not kw['local'] else f'{TAG}_local'
    return c


def sidecar(name):
    ncond, rows = ARMS[name]
    return {'ncond': ncond, 'rows_per_cond': rows, 'fit_every': FIT_EVERY}


def sbatch(names):
    text = o30.sbatch(names).replace(o30.TAG, TAG).replace(f'--time={o30.TIME}', f'--time={TIME}')
    env = ' NCOND=50 FIT_EVERY=1000'
    assert text.count(env) == 1, 'overfit_nov30 sbatch env line changed'
    text = text.replace(env, '')
    cp = 'cp ${ARMS}/${ARM}.yaml ${OUT}/${ARM}.yaml\n'
    assert text.count(cp) == 1
    text = text.replace(cp, cp + 'cp ${ARMS}/${ARM}.overfit.json ${OUT}/${ARM}.overfit.json\n')
    return text


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--local', default=None, help='write every arm for the local pool4_test prior into this directory')
    a = p.parse_args()
    names = list(ARMS)
    for name in names:
        if a.local:
            d = Path(a.local) / name
            (d / 'ck').mkdir(parents=True, exist_ok=True)
            c = build(name, LOCAL_STEPS, files=uni.LOCAL_FILES, local=str(d / 'ck'))
        else:
            d = HERE
            c = build(name, STEPS)
            assert c['run_name'] == name and c['tag'] == TAG
        (d / f'{name}.yaml').write_text(yaml.safe_dump(c, sort_keys=False), encoding='utf-8', newline='\n')
        (d / f'{name}.overfit.json').write_text(json.dumps(sidecar(name)) + '\n', encoding='utf-8', newline='\n')
    if not a.local:
        (HERE / f'submit_{TAG}.sbatch').write_text(sbatch(names), encoding='utf-8', newline='\n')
    print(' '.join(names))


if __name__ == '__main__':
    main()
