"""Run settings a stage action writes (set_lr_flow, set_traj_checkpoint, set_max_batch_size, set_lr_policy) survive a
resume or rewind: the action records them in the modeller's checkpointed `_stage_args`, and set_state_dict re-applies
them to the config, the policy and the Z head's optimizer groups.

Without it a resume rebuilt m.args from the config and did not re-run the stage's on_enter: acr_nov25 (2026-11-27/28)
came back from set_lr_flow:1e-4 to the config's lr_flow 0.1 and three of four resumed TB runs blew up.

    python -m pytest -q tests/protocol/test_stage_args_survive_resume.py
"""
from types import SimpleNamespace

import pytest
import torch

from checkpointing import MODELLER_STATE_DEFAULTS, Checkpointer
from protocol import StageProtocol

pytestmark = pytest.mark.fast


def _modeller():
    w = [torch.nn.Parameter(torch.zeros(2)), torch.nn.Parameter(torch.zeros(1))]
    fused = torch.optim.Adam([{'params': [w[0]], 'lr': 1e-3}, {'params': [w[1]], 'lr': 0.1}])
    m = SimpleNamespace(args=SimpleNamespace(lr_flow=0.1, traj_checkpoint=False, traj_checkpoint_modes=['bwd'],
                                             max_batch_size=1000, lr_policy=1e-3, lr_back=1e-3, lr_replay=1e-3,
                                             lr_fused=1e-3),
                        optimizers={'fused': fused}, gfn_model=SimpleNamespace(traj_checkpoint=False,
                                                                               traj_checkpoint_modes=['bwd']),
                        batch_size=500, batch_sizer=None, _stage_args=None)
    return m


class _OneStage(StageProtocol):
    stage = SimpleNamespace(name='tb')   # the actions read only the stage's name, for their messages


def _protocol(m):
    p = _OneStage.__new__(_OneStage)
    p.m = m
    return p


def test_the_actions_record_what_they_set():
    m = _modeller()
    p = _protocol(m)
    p._run_action('set_lr_flow', '1e-4', None)
    p._run_action('set_traj_checkpoint', 'true', None)
    p._run_action('set_max_batch_size', '400', None)
    assert m._stage_args == {'lr_flow': 1e-4, 'traj_checkpoint': True, 'traj_checkpoint_modes': None,
                             'max_batch_size': 400}
    assert '_stage_args' in MODELLER_STATE_DEFAULTS     # so get_state_dict writes it


def test_a_resume_reapplies_them_over_the_config():
    m = _modeller()
    m._stage_args = {'lr_flow': 1e-4, 'traj_checkpoint': True, 'traj_checkpoint_modes': None, 'max_batch_size': 400}
    ck = Checkpointer.__new__(Checkpointer)
    ck.modeller = m
    ck.apply_stage_args()
    assert m.args.lr_flow == 1e-4 and m.args.max_batch_size == 400 and m.args.traj_checkpoint is True
    assert m.gfn_model.traj_checkpoint is True and m.gfn_model.traj_checkpoint_modes is None
    assert m.optimizers['fused'].param_groups[-1]['lr'] == 1e-4      # the Z head's group
    assert m.optimizers['fused'].param_groups[0]['lr'] == 1e-3       # the policy's, untouched


def test_nothing_recorded_changes_nothing():
    m = _modeller()
    ck = Checkpointer.__new__(Checkpointer)
    ck.modeller = m
    ck.apply_stage_args()
    assert m.args.lr_flow == 0.1 and m.optimizers['fused'].param_groups[-1]['lr'] == 0.1
