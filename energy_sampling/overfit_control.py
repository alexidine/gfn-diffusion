"""The row store's overfit controllers of a store-route TB stage, as pure rules (no torch model, no store).

The tether and the refresh rule are ported from the toy trainer (analysis/toy_ladder/run.py: _tether_control,
_ovf_control) with their constants unchanged. The trainer side is train.py::Modeller._rollout_period (the tether's
actuator), Modeller._replay_gap_sensor (its sensor), Modeller._twin_panel and Modeller._overfit_readouts (the
held-out-twin readout, the refresh's sensor), Modeller._owe_refresh and Modeller._store_refresh (the refresh's actuator)
and Modeller._overfit_controller_updates (both updates, once per evaluation).

  replay-gap tether   the rollout period k_live = round(k_eff), k_eff in [1, K] (K = stage.fwd_rollout_every), moved at
                      each evaluation by the interval's gap g = mean over rollout steps of
                      median |resid| (stored on-policy rows, drawn by the replay branch's row rule)
                      - median |resid| (this rollout's rows), both scored by one function at one moment.
                      g < 0: the flow fits the rows it trained on better than fresh draws.
  twin readout        o = median over the valid panel pairs of
                      [log q(x) - log R(x)] - [log q(x~) - log R(x~)], x and x~ two independent kicks of one anchor
                      drawn at the stage's first step, x stored as an ordinary kicked child and x~ held out.
  store refresh       n re-kicks owed per fused training step, paid on rollout steps, each of a kicked child drawn
                      uniformly over the kicked children, drawable or not, and replaced in its slot by a fresh kick of its own
                      anchor; n moved at each evaluation by the twin readout's o against the target tau (nats).

The tether's floor may scale with the interval's fresh misfit m (median |resid| of the rollouts' own rows):
floor_t = -max(|floor|, floor_rel m), capped in size by ceiling > 0: floor_t = -min(ceiling, max(|floor|, floor_rel m)).
"""
import math

#: the tether's factors (toy _tether_control): tighten k_eff / TETHER_TIGHTEN, release k_eff x TETHER_RELEASE
TETHER_TIGHTEN, TETHER_RELEASE = 1.3, 1.1
#: the refresh controller's factors (toy _ovf_control): attack n x REFRESH_ATTACK (at least 1), release n / REFRESH_RELEASE
REFRESH_ATTACK, REFRESH_RELEASE = 1.3, 1.1
#: fewest finite rows on each side of one gap reading (toy: 16)
GAP_MIN_ROWS = 16
#: fewest valid pairs of one held-out-twin reading (and of its drawn-pairs detail)
PANEL_MIN_ROWS = 64


def _finite(v):
    return v is not None and isinstance(v, (int, float)) and math.isfinite(v)


def tether_floor(floor, floor_rel, m, ceiling=0.0):
    """The floor at this evaluation: -max(|floor|, floor_rel x m) when floor_rel > 0 and m is finite, else floor.
    ceiling > 0 (nats) caps the scaled size: -min(ceiling, max(|floor|, floor_rel x m)); 0 = no cap."""
    if floor_rel > 0 and _finite(m):
        size = max(abs(floor), floor_rel * m)
        return -min(ceiling, size) if ceiling > 0 else -size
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


def refresh_update(n, o, prev, tau, n_max):
    """One update of the re-kick rate n (re-kicks owed per fused training step) from the held-out-twin reading o (nats),
    prev = the previous finite reading or None.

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


def owed_cap(rate, K):
    """The most re-kicks (or growth kicks) a per-step owed count may hold: rate x (2 max(K, 1) - 1) + 1, K = the stage's
    fwd_rollout_every. A gap between rollout steps that spans at most one period change is at most 2 max(K, 1) - 1 steps
    (train.py::Modeller._owe_growth_per_step), so with evaluations at least K steps apart the cap drops nothing."""
    return float(rate) * (2 * max(int(K), 1) - 1) + 1.0


def k_live(k_eff):
    """The rollout period the cadence test uses: k_eff rounded half up, at least 1."""
    return max(1, int(math.floor(float(k_eff) + 0.5)))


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
