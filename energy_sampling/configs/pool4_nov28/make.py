"""pool4_nov28: pooled VarGrad at T 2.5 from mle4 (configs/pool4_nov27 tb_ctrl's base; owner go 2026-11-28).

Every arm: tb_ctrl (mle4's final weights, the MLE stage skipped, the TB stage's LR ramped) with the policy trained ONLY by
the pooled VarGrad (fwd_loss_coeffs.pooled_vg, gflownet_losses.py::pooled_condition_vargrad): per condition, the
within-group variance of log q - log R over fresh rollout rows and stored children together, centred on the group mean
(no level is fitted or read). Fresh rollouts every step (fwd_rollout_every 0, the policy not frozen), FWD_REPEATS rows
per condition; the bwd draw takes BWD_BLOCK stored children in each of the rollout's conditions (CrystalStore.draw_in).
pooled_ratio = the stored rows' share of each group (row subsampling). No replay: rollout rows are not kept
(buffers.store.keep_rollouts false). Growth: each rollout row owes one kick of an anchor, scored and stored as a child
(drawable by later bwd draws). The Z(c) head is fitted on the fresh rows (emp_z) for the evals only.
  pv_r50          pooled_ratio 0.5
  pv_r25          pooled_ratio 0.25 (fresh-heavy)
  pv_r75          pooled_ratio 0.75 (stored-heavy)
  pv_r50_nogrow   pv_r50 with no growth kicks (stored children = the prior's only)
  pv_r50_bvg      pv_r50 plus the bwd branch's own condition-grouped VarGrad (vg_lb BWD_VG): extra shape on stored rows
Compare each with pool4_nov27 tb_ctrl (same start, same LR ramp, TB on stored rows at the detached head).
smoke_*: `smoke: true`, SMOKE_TB_STEPS TB steps (past the LR ramp)."""
import copy
import importlib.util
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('n27', HERE.parent / 'pool4_nov27' / 'make.py')
n27 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(n27)
p4 = n27.p4

TAG = 'pool4_nov28'
TB_STEPS = 40000
SMOKE_TB_STEPS = n27.SMOKE_TB_STEPS
FWD_REPEATS, BWD_BLOCK, BWD_VG = 2, 2, 0.5
NO_GROWTH = 10 ** 9            # buffers.store.growth_every: one kick-owing rollout in this many


def pooled(name, steps, ratio, growth=True, bwd_vg=0.0):
    changes = [
        ('tb.fracs', {'fwd': 0.5, 'bwd': 0.5, 'replay': 0.0}),
        ('tb.fwd_rollout_every', 0),
        ('tb.fwd_z_sidecar', False),
        ('tb.loss_coeffs.fwd.tb', 0.0), ('tb.loss_coeffs.fwd.freeze_policy', 0.0),
        ('tb.loss_coeffs.fwd.repeats', float(FWD_REPEATS)),
        ('tb.loss_coeffs.fwd.pooled_vg', 1.0), ('tb.loss_coeffs.fwd.pooled_source', 'fwd'),
        ('tb.loss_coeffs.fwd.pooled_center', 'mean'), ('tb.loss_coeffs.fwd.pooled_ratio', float(ratio)),
        ('tb.loss_coeffs.bwd.tb', 0.0), ('tb.loss_coeffs.bwd.vg_lb', float(bwd_vg)),
        ('tb.loss_coeffs.bwd.vg_by_condition', 1.0), ('tb.loss_coeffs.bwd.condition_block_m', BWD_BLOCK),
        ('tb.loss_coeffs.bwd.tb_z_source', 'persistent'), ('tb.loss_coeffs.replay.tb', 0.0),
    ]
    cfg = n27.tb(name, steps, changes)
    store = cfg['buffers']['store']
    store['keep_rollouts'] = False
    store['growth_every'] = 1 if growth else NO_GROWTH
    cfg['tag'] = TAG
    return cfg


ARMS = {
    'pv_r50': lambda s: pooled('pv_r50', s, 0.5),
    'pv_r25': lambda s: pooled('pv_r25', s, 0.25),
    'pv_r75': lambda s: pooled('pv_r75', s, 0.75),
    'pv_r50_nogrow': lambda s: pooled('pv_r50_nogrow', s, 0.5, growth=False),
    'pv_r50_bvg': lambda s: pooled('pv_r50_bvg', s, 0.5, bwd_vg=BWD_VG),
}


def configs():
    out = {}
    for name, build in ARMS.items():               # smokes first: they take the first array indices
        sm = build(SMOKE_TB_STEPS)
        sm.update(run_name=f'smoke_{name}', smoke=True, eval_period=100, archive_period=10 ** 6)
        out[sm['run_name']] = sm
    for name, build in ARMS.items():
        out[name] = build(TB_STEPS)
        out[name]['run_name'] = name
    return out


def _write(cfgs):
    for name, cfg in cfgs.items():
        assert cfg['run_name'] == name and cfg['tag'] == TAG, (name, cfg['run_name'], cfg['tag'])
        (HERE / f'{name}.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8', newline='\n')
    (HERE / f'submit_{TAG}.sbatch').write_text(p4.sbatch(list(cfgs)).replace(p4.TAG, TAG), encoding='utf-8',
                                               newline='\n')
    full = [n for n in cfgs if not n.startswith('smoke_')]
    for name in full:
        cfg = copy.deepcopy(cfgs[name])
        cfg.update(continue_from_checkpoint=True, checkpoint_name=None, load_weights_only=False)
        (HERE / f'{name}_resume.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8', newline='\n')
    (HERE / f'submit_{TAG}_resume.sbatch').write_text(
        p4.sbatch([f'{n}_resume' for n in full]).replace(p4.TAG, TAG), encoding='utf-8', newline='\n')
    return list(cfgs)


if __name__ == '__main__':
    print(' '.join(_write(configs())))
