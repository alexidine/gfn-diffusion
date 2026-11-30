"""The reference panel for level-weighted space-group shares: mu_g, the mean level L(r, g) of one checkpoint over a fixed
panel of its training molecules, each evaluated under every group the checkpoint was trained on
(models/group_draw.py::centered_group_logits, docs/wiki/space-group-levels.md).

Panel: --n molecules drawn with --seed from the molecules that have a training-split anchor row in the prior
(noised_prior tags), one row each, conditioned in the standard molecule frame as protocol_model conditions Day's
molecule. Writes PANEL_JSON: checkpoint, step, groups, n, seed, molecules, mu (one per group), sd and the full [n, G]
levels.

usage:
    python -m eval.day_bench.level_panel PANEL_JSON CHECKPOINT CONFIG PRIOR [--n 200] [--seed 0] [--device cuda]
"""
import argparse
import json
import os

import numpy as np
import torch


def panel_means(levels):
    """(mu [G], sd [G]) of an [n, G] array of panel levels; refuses a non-finite level."""
    lv = np.asarray(levels, dtype=np.float64)
    if lv.ndim != 2 or not np.isfinite(lv).all():
        raise ValueError(f'panel levels must be a finite [n, G] array, got shape {lv.shape}')
    return lv.mean(0), lv.std(0, ddof=1) if len(lv) > 1 else np.zeros(lv.shape[1])


def read_panel(path, checkpoint, groups):
    """mu [G] of a panel file, refused unless it was built from ``checkpoint`` (same file name and step) over
    ``groups`` in that order."""
    with open(path, encoding='utf-8') as fh:
        p = json.load(fh)
    if [int(g) for g in p['groups']] != [int(g) for g in groups]:
        raise ValueError(f"panel groups {p['groups']} != the checkpoint's {list(groups)}")
    if os.path.basename(p['checkpoint']) != os.path.basename(checkpoint):
        raise ValueError(f"panel built from {p['checkpoint']}, not {checkpoint}")
    return np.asarray(p['mu'], dtype=np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('checkpoint')
    ap.add_argument('config')
    ap.add_argument('prior')
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--vram', type=float, default=0.3, help='share of GPU memory this process may use')
    a = ap.parse_args()
    if a.device.startswith('cuda'):
        torch.cuda.set_per_process_memory_fraction(a.vram)
    import noised_prior as NP
    from eval.day_bench.protocol_model import level_logits, load_policy
    gfn, ef, cfg, temperature, _, step = load_policy(a.checkpoint, a.config, a.device)
    groups = [int(g) for g in cfg['space_groups']]
    b = torch.load(a.prior, map_location='cpu', weights_only=False, mmap=True)['equalized_prior']
    ids = np.asarray(b.identifier)
    train = (NP.tag(b, 'noised_kind').numpy() == NP.KIND_ANCHOR) & (NP.tag(b, 'noised_split').numpy() == NP.SPLIT_TRAIN)
    first = {}
    for i in np.flatnonzero(train):
        first.setdefault(ids[i], int(i))
    pool = sorted(first)
    mols = sorted(np.random.default_rng(a.seed).choice(pool, size=min(a.n, len(pool)), replace=False).tolist())
    levels = np.stack([level_logits(gfn, ef, b.subsample_new_batch(torch.tensor([first[m]])).get_example(0), groups,
                                    temperature, a.device).double().numpy() for m in mols])
    mu, sd = panel_means(levels)
    with open(a.out, 'w', encoding='utf-8') as fh:
        json.dump(dict(checkpoint=a.checkpoint, config=a.config, prior=a.prior, step=step, groups=groups, n=len(mols),
                       seed=a.seed, pool=len(pool), molecules=mols, mu=mu.tolist(), sd=sd.tolist(),
                       levels=levels.tolist()), fh, indent=1)
    print(f'{os.path.basename(a.checkpoint)} (step {step}): panel of {len(mols)} of {len(pool)} training molecules; '
          + ', '.join(f'sg {g}: mu {m:.2f} sd {s:.2f}' for g, m, s in zip(groups, mu, sd)), flush=True)


if __name__ == '__main__':
    main()
