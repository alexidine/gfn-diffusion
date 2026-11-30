"""One item of the exp-6 calibration, for array jobs (docs/design/exp6_calibration_plan.md).

Items (each resumable: a finished search, relaxation, label file or result is reused):
    molecule NAME   the molecule's exp-6 search, the MLIP relaxation of its low exp-6 minima, its frames and their
                    labels (collect.py's steps for one molecule), into OUT/mol_parts/NAME/frames.pt
    merge           the molecules' frame files into OUT/frames.pt (role fit) and OUT/frames_panel.pt (role panel);
                    a molecule without a finished frame file is listed and left out
    roundtrip NAME  evaluate.roundtrip_one for a held-out molecule (needs OUT/settings.json's tuned file)
    known NAME      evaluate.known_one for a known crystal of KNOWN_DIR (seeds pre-built locally: known_prepare)
Run settings (search starts, relaxation window, frame budget, slots, the tuned file, the known-crystal folder) are read
from OUT/settings.json, written once when the run is set up, so every task and site reads the same values.

usage: python -m eval.exp6_calibration.task OUT ITEM [NAME]
       python -m eval.exp6_calibration.task OUT --manifest FILE --worker W --workers N   (items W, W+N, ... of FILE)
"""
import argparse
import json
import os
import time
import traceback

import torch

from eval.exp6_calibration import collect as K
from eval.exp6_calibration import common as C


def settings(out):
    return json.load(open(os.path.join(out, 'settings.json')))


def molecule(out, name):
    s = settings(out)
    K.searches(out, [name], s['exp6_starts'])
    K.relaxations(out, [name], s['relax_window'], s['slots'])
    d = os.path.join(out, 'mol_parts', name)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, 'frames.pt')
    if not os.path.exists(path.replace('.pt', '_unlabelled.pt')):
        K.frames(out, [name], (s['budget_all'], s['budget_low']), path)
    if not os.path.exists(path):
        K.label(out, path)


def merge(out):
    panel = json.load(open(os.path.join(out, 'panel.json')))
    for role, fname in (('fit', 'frames.pt'), ('panel', 'frames_panel.pt')):
        names = [k for k, v in panel.items() if v['role'] == role]
        frames, templates, missing = None, {}, []
        for name in names:
            p = os.path.join(out, 'mol_parts', name, 'frames.pt')
            if not os.path.exists(p):
                missing.append(name)
                continue
            d = torch.load(p, weights_only=False)
            templates.update(d['templates'])
            fr = d['frames']
            if frames is None:
                frames = {k: (list(v) if isinstance(v, list) else [v]) for k, v in fr.items()}
            else:
                for k, v in fr.items():
                    frames[k] = frames[k] + (list(v) if isinstance(v, list) else [v])
        if frames is None:
            print(f'{role}: no finished molecules', flush=True)
            continue
        frames = {k: (torch.cat(v) if torch.is_tensor(v[0]) else v) for k, v in frames.items()}
        torch.save(dict(frames=frames, templates=templates), os.path.join(out, fname))
        n_ok = int(torch.isfinite(frames['e_mlip']).sum())
        print(f'{fname}: {len(names) - len(missing)} of {len(names)} molecules, {len(frames["name"])} frames, '
              f'{n_ok} with MLIP labels; missing: {missing}', flush=True)


def run_item(out, item, name):
    from eval.exp6_calibration import evaluate as V
    t = time.time()
    if item == 'molecule':
        molecule(out, name)
    elif item == 'merge':
        merge(out)
    elif item == 'roundtrip':
        s = settings(out)
        V.roundtrip_one(out, name, os.path.join(out, s['tuned']), s['relax_window'], s['slots'])
    elif item == 'known':
        s = settings(out)
        V.known_one(os.path.join(out, s['known_dir']), name, os.path.join(out, s['tuned']), s['slots'])
    else:
        raise SystemExit(f'unknown item {item}')
    print(f'{item} {name or ""}: done in {time.time() - t:.0f} s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('item', nargs='?')
    ap.add_argument('name', nargs='?')
    ap.add_argument('--manifest', default=None, help='one "ITEM NAME" per line')
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--workers', type=int, default=1)
    a = ap.parse_args()
    if a.manifest is None:
        run_item(a.out, a.item, a.name)
        return
    lines = [ln.split() for ln in open(a.manifest) if ln.strip() and not ln.startswith('#')]
    failed = []
    for item, *rest in lines[a.worker::a.workers]:
        name = rest[0] if rest else None
        try:  # one failed item must not stop the worker's others; it is reported and left for a rerun
            run_item(a.out, item, name)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            failed.append(f'{item} {name}')
    print(f'worker {a.worker}/{a.workers}: {len(lines[a.worker::a.workers])} items, failed: {failed}', flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
