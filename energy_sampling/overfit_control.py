"""The two overfit controllers of a store-route TB stage, as pure rules (no torch model, no store).

Ported from the toy trainer (analysis/toy_ladder/run.py: _tether_control, _ovf_control, overfit_stats ovf_tb_ho) with
the constants unchanged. The trainer side is train.py::Modeller._rollout_period (the tether's actuator),
Modeller._replay_gap_sensor (its sensor), Modeller._store_refresh (the re-kick), Modeller._overfit_readouts (the
held-out-twin sensor) and Modeller._overfit_controller_updates (both updates, once per evaluation).

  replay-gap tether   the rollout period k_live = round(k_eff), k_eff in [1, K] (K = stage.fwd_rollout_every), moved at
                      each evaluation by the interval's gap g = mean over rollout steps of
                      median |resid| (stored on-policy rows) - median |resid| (this rollout's rows), both scored by one
                      function at one moment. g < 0: the flow fits the rows it trained on better than fresh draws.
  store refresh       n re-kicks per rollout step of the most-drawn kicked children, moved at each evaluation by the
                      held-out-twin reading o = median over the panel pairs whose stored row has been trained on
                      (draws >= 1 since it was written) of [log q(x) - log R(x)] - [log q(x~) - log R(x~)], x~ an
                      independent kick of x's own anchor. A pair whose row was never drawn reads zero-centred noise.

Both thresholds may scale with the interval's fresh misfit m (median |resid| of the rollouts' own rows):
floor_t = -max(|floor|, floor_rel m) and tau = max(target, target_rel m).
"""
import math

#: the tether's factors (toy _tether_control): tighten k_eff / TETHER_TIGHTEN, release k_eff x TETHER_RELEASE
TETHER_TIGHTEN, TETHER_RELEASE = 1.3, 1.1
#: the refresh controller's factors (toy _ovf_control): attack n x REFRESH_ATTACK (at least 1), release n / REFRESH_RELEASE
REFRESH_ATTACK, REFRESH_RELEASE = 1.3, 1.1
#: fewest finite rows on each side of one gap reading (toy: 16)
GAP_MIN_ROWS = 16
#: fewest valid pairs of one held-out-twin reading, and fewest eligible rows to form the panel
PANEL_MIN_ROWS = 64


def _finite(v):
    return v is not None and isinstance(v, (int, float)) and math.isfinite(v)


def tether_floor(floor, floor_rel, m):
    """The floor at this evaluation: -max(|floor|, floor_rel x m) when floor_rel > 0 and m is finite, else floor."""
    if floor_rel > 0 and _finite(m):
        return -max(abs(floor), floor_rel * m)
    return floor


def tether_update(k_eff, g, floor_t, k_max):
    """One update of the tether's k_eff from the interval gap g (nats) against floor_t < 0, k_max = K.

    Tighten (+1): g < floor_t -> max(k_eff / 1.3, 1). Release (-1): g > floor_t / 2 -> min(1.1 k_eff, K). Hold (0)
    otherwise, and when g is None or not finite. Returns (k_eff, action).

    Termination: it is called at evaluations, which come on a fixed step clock and never wait on the reading; a missing
    reading holds. k_eff stays in [1, K]. Tighten reaches 1 from K in ceil(ln K / ln 1.3) readings, release reaches K
    from 1 in ceil(ln K / ln 1.1)."""
    if not _finite(g):
        return k_eff, 0
    if g < floor_t:
        return max(k_eff / TETHER_TIGHTEN, 1.0), 1
    if g > floor_t / 2:
        return min(k_eff * TETHER_RELEASE, float(k_max)), -1
    return k_eff, 0


def k_live(k_eff):
    """The rollout period the cadence test uses: k_eff rounded half up, at least 1."""
    return max(1, int(math.floor(float(k_eff) + 0.5)))


def refresh_target(target, target_rel, m):
    """tau at this evaluation: max(target, target_rel x m) when target_rel > 0 and m is finite, else target."""
    if target_rel > 0 and _finite(m):
        return max(target, target_rel * m)
    return target


def refresh_update(n, o, prev, tau, n_max):
    """One update of the re-kick count n from the held-out-twin reading o (nats), prev = the previous finite reading or
    None.

    Attack (+1): o > tau and (prev None or o >= prev) -> min(max(1.3 n, 1), n_max). Release (-1): o < tau / 2 ->
    n / 1.1. Hold (0) otherwise, and when o is None or not finite. Returns (n, action).

    Termination: called at evaluations on a fixed step clock; a missing reading holds; n stays in [0, n_max]. Attack
    reaches n_max from 0 in 1 + ceil(ln n_max / ln 1.3) readings; release moves n whenever n > 0."""
    if not _finite(o):
        return n, 0
    if o > tau and (prev is None or o >= prev):
        return min(max(REFRESH_ATTACK * n, 1.0), float(n_max)), 1
    if o < tau / 2:
        return n / REFRESH_RELEASE, -1
    return n, 0


def median_abs(values):
    """median |v| over the finite entries of a 1-d torch tensor, or None below GAP_MIN_ROWS of them."""
    import torch
    v = values[torch.isfinite(values)]
    if v.numel() < GAP_MIN_ROWS:
        return None
    return float(v.abs().median())


def median_signed(values):
    """median v over the finite entries of a 1-d torch tensor, or None below GAP_MIN_ROWS of them: where a side's
    residuals are centred against the level, beside median_abs's spread (a centre shift and a spread change both move
    median_abs)."""
    import torch
    v = values[torch.isfinite(values)]
    if v.numel() < GAP_MIN_ROWS:
        return None
    return float(v.median())


def twin_reading(d):
    """(median of the finite pair differences d, their count); the median is None below PANEL_MIN_ROWS pairs."""
    import torch
    d = d[torch.isfinite(d)]
    n = int(d.numel())
    return (float(d.median()) if n >= PANEL_MIN_ROWS else None), n


def interval_mean(values):
    """The mean of a list of floats, or None when it is empty."""
    return (sum(values) / len(values)) if values else None
