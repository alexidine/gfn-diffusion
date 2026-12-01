"""overfit_cap2_dec01: one arm to split overfit_cap_nov30's reading. There, the training-row loss as a share of untrained
rose with the condition count (50: 6.5%, 500: 13%, 2,000: 32-37% at 20k steps) and barely with rows per condition, and
every curve was still falling. Either one flow cannot serve 2,000 conditions (capacity), or each condition simply got
~1/N of the updates (budget). c2000_long is overfit_cap_nov30's c2000 (2,000 conditions, every child, batch 400) with
STEPS steps, its LR held at 0.25 x base to STEPS - 5,000 and then decayed as there. Reaching c50's share (~6.5%) means
budget; levelling off well above it means capacity. smoke: the same arm at SMOKE_STEPS steps."""
import importlib.util
import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('cap', HERE.parent / 'overfit_cap_nov30' / 'make.py')
cap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cap)

TAG = 'overfit_cap2_dec01'
STEPS, SMOKE_STEPS = 80000, 300
TIME = '12:00:00'
ARMS = {'smoke': SMOKE_STEPS, 'c2000_long': STEPS}


def main():
    names = list(ARMS)
    for name, steps in ARMS.items():
        sched = cap.o30.schedule(steps, hold_to=max(steps - 5000, 1001))
        c = cap.o30.base(name, steps, batch=cap.BATCH, sched=sched)
        c['tag'], c['smoke'] = TAG, name == 'smoke'
        (HERE / f'{name}.yaml').write_text(yaml.safe_dump(c, sort_keys=False), encoding='utf-8', newline='\n')
        (HERE / f'{name}.overfit.json').write_text(json.dumps({'ncond': 2000, 'rows_per_cond': 0,
                                                               'fit_every': 2000}) + '\n', encoding='utf-8', newline='\n')
    text = cap.sbatch(names).replace(cap.TAG, TAG).replace(f'--time={cap.TIME}', f'--time={TIME}')
    (HERE / f'submit_{TAG}.sbatch').write_text(text, encoding='utf-8', newline='\n')
    print(' '.join(names))


if __name__ == '__main__':
    main()
