"""GFN that hands a P1 policy (models/p1_policy.py::P1SetPolicy) its condition embedding and each row's hands.

GFN calls a raw-state policy as forward_policy(state, t_emb) (GFN.predict_next_state), which carries neither the
condition nor the hands. Every route that evaluates the forward policy, the forward trajectory, the backward
trajectory's P_F term and the replay, goes through GFN._forward_kernel with the condition embedding in hand, so this
subclass keeps that embedding for the duration of the call and predict_next_state passes it on, together with the
hands bound by bind_hands. Nothing in models/gfn.py changes; a GFN of this class with any other policy behaves as GFN.

Hands are per row and per molecule, in the order of the molecules in the state ([B, N], +-1); the caller binds them
before a trajectory call (bind_hands) and clears them after (bind_hands(None)), and a row count that differs from
the states' raises. The compiled step kernels (compile_policy: step) are refused: they capture the step bodies, and
the kept embedding is Python state they would not see.
"""
from typing import Optional

import torch

from models.gfn import GFN
from models.p1_policy import P1SetPolicy


class P1GFN(GFN):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._p1_condition: Optional[torch.Tensor] = None
        self._p1_hands: Optional[torch.Tensor] = None

    def bind_hands(self, hands: Optional[torch.Tensor]):
        """[B, N] +-1 hands of the rows the next trajectory calls evaluate, or None (every hand +1)."""
        self._p1_hands = None if hands is None else torch.as_tensor(hands).to(self.device).float()

    def _forward_kernel(self, state, t, condition_embedding, t_next, dts, force=None):
        self._p1_condition = condition_embedding
        try:
            return super()._forward_kernel(state, t, condition_embedding, t_next, dts, force)
        finally:
            self._p1_condition = None

    def predict_next_state(self, s_emb, t_emb, state=None):
        policy = self.forward_policy
        if not isinstance(policy, P1SetPolicy):
            return super().predict_next_state(s_emb, t_emb, state)
        if state is None:
            raise ValueError('the P1 policy needs the raw state; predict_next_state was called without it')
        if self.dplr_rank > 0:
            raise NotImplementedError(f'dplr_rank {self.dplr_rank}: the P1 policy emits no low-rank factor')
        hands = self._p1_hands
        if hands is not None and hands.shape[0] != state.shape[0]:
            raise ValueError(f'{hands.shape[0]} rows of hands bound for {state.shape[0]} states')
        cond = None
        if policy.cond_dim:
            cond = self._p1_condition
            if cond is None or cond.shape[0] != state.shape[0]:
                raise ValueError('the P1 policy takes a condition, and none matching the states reached it; '
                                 'the call did not come through GFN._forward_kernel with a condition embedding')
        out = policy(state, t_emb, cond=cond, hands=hands)
        if self.clipping:
            out = torch.clip(out, -self.gfn_clip, self.gfn_clip)
        return out

    def compile_step_kernels(self):
        raise NotImplementedError('P1GFN keeps the condition embedding as Python state for each step; the compiled '
                                  'step kernels would not see it. Leave compile_policy off for P1 runs.')
