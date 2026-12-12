"""The crystal trainer's published wandb names.

The trainer's writers keep their own key names (the tracker, protocol terms and
every in-memory reader use those). `publish` turns one metrics dict into what
`Modeller._log_metrics` sends to wandb: each key is renamed, dropped, published
only under `log_cost_detail`, or summed into a merged key, by the first rule in
`RULES` whose pattern matches the whole key. A key no rule matches is published
unchanged.

The same table is the old -> new lookup for reading runs logged before a rename
(`published_name`, used by analysis/pull.py and analysis/keys.resolve).

Applied to the crystal trainer only (`Modeller._log_metrics` checks the class):
the INN and conformer trainers share the publish code and keep their own names.

Level 1 of the key review (owner, 2026-12-12): timing, throughput, batch, GPU,
energy-call cost, learning rate, stage weights and settings echoes.
"""

from __future__ import annotations

import re
from typing import Optional

DROP = 'drop'
RENAME = 'rename'
DETAIL = 'detail'    # renamed, published only when log_cost_detail is true
MERGE = 'merge'      # summed into the named key with every other key naming it

#: (pattern, action, target). Patterns match the whole key; targets may use the
#: pattern's groups (\1).
RULES = (
    # ---- time and throughput
    (r'initialization_time', RENAME, 'cost/time/init_s'),
    (r'inter_eval_time', RENAME, 'cost/time/between_evals_s'),
    (r'eval_step_time', RENAME, 'cost/time/eval_s'),
    (r'eval_(sampling|figs|wrapup)_time', RENAME, r'cost/time/eval_\1_s'),
    (r'train_step_time', RENAME, 'cost/time/step_s'),
    (r'train_step_time_rollout', RENAME, 'cost/time/step_rollout_s'),
    (r'train_step_time_replay', RENAME, 'cost/time/step_other_s'),
    (r'samples_per_sec', RENAME, 'cost/samples_per_s'),
    (r'updates_per_sec', RENAME, 'cost/updates_per_s'),
    # ---- batch
    (r'Batch Size', RENAME, 'opt/batch_size'),
    (r'batch/oom_events', RENAME, 'opt/oom_events'),
    (r'batch/accum_target', DROP, None),
    (r'batch/(eval_draw|oom_ceiling|oom_min|ceiling_expiries|sizer_retests|sizer_phase|sizer_reason|sizer_rungs'
     r'|med_step_s|sps_rung)', DETAIL, r'cost/batch/\1'),
    # ---- GPU and VRAM
    (r'gpu/(util_recent|util_policy)', RENAME, r'cost/gpu/\1'),
    (r'vram/(live_mb|peak_train_phase_mb)', DROP, None),
    (r'vram/(reserved_mb|cached_mb|peak_train_mb|peak_reserved_mb)', DETAIL, r'cost/vram/\1'),
    # ---- energy calls
    (r'energy/seconds_in_step', DROP, None),
    (r'energy/lambda_mix', RENAME, 'stage/lambda_mix'),
    (r'energy/(calls|seconds|ms_per_sample|frac_of_step|frac_outside_step)', RENAME, r'cost/energy/\1'),
    (r'energy/(implausible_rows|mlip_guarded_rows|mlip_contact_rows)', MERGE, 'cost/energy/screened_rows'),
    (r'energy/(?:mace|uma)_crash_(rows|calls)', MERGE, r'cost/energy/crash_\1'),
    (r'energy/(.+)', DETAIL, r'cost/energy/\1'),
    # ---- learning rate (opt/lr is written at source by ten_step_reporting)
    (r'lr_(fwd|bwd|replay|fused|flow|fused_flow)', DROP, None),
    (r'lr_ctrl/divergences', RENAME, 'opt/divergences'),
    (r'lr_ctrl/(cut|scale|segment|moderate_fires|lr_floored_groups|lr_capped_groups)', DROP, None),
    (r'hot/drawdown', RENAME, 'opt/hot_drawdown'),
    (r'hot/fires_total', RENAME, 'opt/hot_fires'),
    (r'hot/fired', DROP, None),
    # ---- stage
    (r'phase', RENAME, 'stage/index'),
    (r'Fwd Frac', RENAME, 'stage/w_fwd'),
    (r'Bwd Frac', RENAME, 'stage/w_bwd'),
    (r'Replay Frac', RENAME, 'stage/w_replay'),
    (r'protocol/max_steps_frac', DROP, None),
    (r'gates/progress_done|progress/.+|heldout_gate/.+', DROP, None),
    (r'rollout/(.+)', RENAME, r'cost/rollout/\1'),
    # ---- settings: the run config / run summary carry them (Modeller.log_metrics)
    (r'loss_coeffs/.+', DROP, None),
    (r'energy_func/.+', DROP, None),
    (r'dead_rows/probe_verified', DROP, None),
)

_COMPILED = tuple((re.compile(p + r'\Z'), action, target) for p, action, target in RULES)

#: Published only while every source key of the pair is present: one alone means
#: every step in the window was of one kind, and it then equals cost/time/step_s.
_STEP_SPLIT = ('train_step_time_rollout', 'train_step_time_replay')


def _rule(key: str):
    for rx, action, target in _COMPILED:
        m = rx.match(key)
        if m:
            return action, (m.expand(target) if target else None)
    return None, key


def published_name(key: str) -> Optional[str]:
    """The name a writer key is published under, ignoring the detail switch and
    the gates in `publish`; None for a dropped or merged key. The old -> new
    lookup for runs logged before a rename."""
    action, target = _rule(key)
    if action in (DROP, MERGE):
        return None
    return target if action in (RENAME, DETAIL) else key


def publish(metrics: dict, *, detail: bool = False, z_cal_on: bool = True) -> dict:
    """The dict to send to wandb for one report. `detail` = config `log_cost_detail`.
    `z_cal_on` = the current stage runs z calibration; without it `z_cal/*` is not
    published."""
    out = {}
    split_on = all(k in metrics for k in _STEP_SPLIT)
    rollouts_on = 'rollout/rate' in metrics   # present from the stage's first rollout on
    for key, value in metrics.items():
        if key in _STEP_SPLIT and not split_on:
            continue
        if key.startswith('rollout/') and not rollouts_on:
            continue
        if key.startswith('z_cal/') and not z_cal_on:
            continue
        action, target = _rule(key)
        if action == DROP or (action == DETAIL and not detail):
            continue
        if action == MERGE:
            out[target] = out.get(target, 0.0) + float(value)
            continue
        out[target if action in (RENAME, DETAIL) else key] = value
    return out
