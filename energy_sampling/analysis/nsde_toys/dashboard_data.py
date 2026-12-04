"""Export every neural-SDE half-bridge toy battery run (waves w1-w12) as one run-dashboard JSON (schema run_dashboard/1,
the contract in analysis/run_dashboard/render.py), validate it, and optionally render the page.

    python analysis/nsde_toys/dashboard_data.py [--out SCRATCH/nsde_toys/dashboard/data.json]
                                                [--page [SCRATCH/nsde_toys/dashboard/index.html]]   (from energy_sampling/)

Exits non-zero if render.validate reports any problem.  Prints five labelled self-check tables (baseline membership,
config diffs against the battery flags, end KL against the raw run files, run counts and status per wave, repeated
runs: a config whose finished runs all repeat an earlier config's panel, seed and effective args is labelled 'repeat of').

Sources (read-only): battery specs analysis/nsde_toys/batteries/<wave>.json; runs SCRATCH/nsde_toys/out/<wave>/
<arm>_s<seed>.{json,log}; endpoint reweighting SCRATCH/nsde_toys/out/reweight/<wave>.json and w10_readout.json; grids
SCRATCH/nsde_toys/out/gt_*.npz (T and dt only).  A battery whose grids set a potential other than the default
(beta, h, a, eps) = (5, 1, 1, 0.25) of ground_truth.py (the barrier-height ladder, w14) is skipped with a note on
stderr: every panel describes the default double well.  Every definition below is what the trainers compute
(half_bridge_1d.py, half_bridge_2d.py, half_bridge_nd.py; the frozen copies under SCRATCH/nsde_toys/frozen/ are
identical in these parts):
  KL to the exact drift   (beta/4) E sum_k |u_theta - u*|^2 dt on the forward's own paths, u* the grid's exact control
                          at a = 1 (probes at a < 1, in finite-c rounds, compare with the a < 1 control and are dropped)
  bias cost               (beta/4) E sum_k |u_theta|^2 dt = KL(P_F || P_phys); the exact control's is KL(pi || p_T)
  B share                 share of forward paths with x_T (s_T along e in 2D / d-dim) past the barrier top 0.0627;
                          also as 100 (B share / pi(B) - 1), percent, on a symmetric-log axis
  log-w spread            SD of log w = log P_phys - log P_F after removing its mean in 40 quantile bins of the
                          endpoint (2D / d-dim: and a linear term in |y_T|^2)
  helper error            (beta/4) E sum_k |rev_phi - rev*|^2 dt at (x_k+1, t_k+1), k = 1..N-1, on forward paths:
                          round ends 1..R-1 on the n_fit paths the helper was just refit on (w12: fresh per-start
                          paths; exact helper: every round end, no refit), the end on the first 4,096 final paths
  training force calls    one evaluation of b(x) = -U'(x) at one point of one path; every path simulated for training
                          (initial and round-end forward draws, refresh draws, noised data paths) costs N = T/dt,
                          plus 1 with the OU pin; evaluation draws are not counted
"""
import argparse
import ast
import datetime
import glob
import json
import math
import os
import re
import shlex
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
BAT = os.path.join(HERE, "batteries")
OUT = os.path.join(ROOT, "SCRATCH", "nsde_toys", "out")
RW = os.path.join(OUT, "reweight")
DEFAULT_OUT = os.path.join(ROOT, "SCRATCH", "nsde_toys", "dashboard", "data.json")
DEFAULT_PAGE = os.path.join(ROOT, "SCRATCH", "nsde_toys", "dashboard", "index.html")
sys.path.insert(0, os.path.join(ROOT, "analysis", "run_dashboard"))
import render  # noqa: E402

DEEP_A, SHALLOW_A = -1.0298959882870444, 0.9671489346629909
KL_MARK, KL_MARK_FRAC = 0.05, 0.05          # pass mark: max(0.05 nats, 5% of the run's exact cost)
DEFAULT_POTENTIAL = dict(beta=5.0, well_h=1.0, well_a=1.0, tilt=0.25)   # grid npz keys (ground_truth.py)
BLOCK = 200                                  # training-loss block mean (forward steps)
RUNNING_S = 900                              # a log touched this recently, with no error line, is a running run
# args that never define a config difference: run identity, machine, evaluation size, and the panel's own system
IGNORE = {"seed", "out", "device", "threads", "vram_frac", "n_eval", "eval_gts", "dim", "gt", "angle", "kappa",
          "start", "c", "rounds", "force_calls"}   # c, rounds: folded into c_sched; force_calls: derived
FILL = ("pin", "helper_exact", "prefit", "helper_beta2", "helper_var", "start_law", "heldout", "heldout_halfwidth",
        "group", "k_starts", "center", "n_eval_round")   # absent in older run files: the code default applies
ADAM_BETA2 = 0.999                           # torch.optim.Adam's default beta2
# settings an exact helper (helper_exact = 1, never fitted) does not use: left out of its diffs and drawer card
EXACT_INERT = ("helper_steps", "pairs", "helper_lr", "helper_sched", "helper_beta2", "prefit", "helper_width",
               "helper_depth")
PIN_EXACT = ("no effect with the exact helper: pin + helper = the exact reversal; the pin sets only the force "
             "count, +1 per path with the OU pin")

# key -> (role section, line, meaning in words).  Meanings follow the trainers' argparse help and code.
MEANING = {
    "c_sched": ("Forward sampler", "loss", "endpoint exponent schedule c per round"),
    "cert": ("Forward sampler", "loss", "route-penalty weight"),
    "center": ("Forward sampler", "loss", "centring of delta across starts"),
    "fwd_steps": ("Forward sampler", "optimiser", "forward steps per round"),
    "mb_on": ("Forward sampler", "optimiser", "on-policy paths per forward step"),
    "mb_off": ("Forward sampler", "optimiser", "noised data paths per forward step"),
    "lr": ("Forward sampler", "optimiser", "forward learning rate"),
    "lr_min": ("Forward sampler", "optimiser", "forward LR floor of the cosine schedule"),
    "sched": ("Forward sampler", "optimiser", "forward LR schedule"),
    "warmup": ("Forward sampler", "optimiser", "forward LR warm-up steps"),
    "beta2": ("Forward sampler", "optimiser", "forward Adam beta2"),
    "ema": ("Forward sampler", "optimiser", "forward weight-averaging decay"),
    "reset_opt": ("Forward sampler", "optimiser", "fresh forward optimiser every round"),
    "width": ("Forward sampler", "network", "forward network width"),
    "depth": ("Forward sampler", "network", "forward network hidden layers"),
    "tfeat": ("Forward sampler", "network", "time-feature pairs (forward and helper)"),
    "act": ("Forward sampler", "network", "activation (forward and helper)"),
    "helper_exact": ("Helper", "kernel", "exact helper (the grid's physical reversal, never fitted)"),
    "pin": ("Helper", "kernel", "helper default (pin)"),
    "helper_var": ("Helper", "kernel", "helper backward step variance"),
    "helper_steps": ("Helper", "refit", "helper refit steps per round"),
    "pairs": ("Helper", "refit", "helper refit (x_k, x_k+1) pairs per step"),
    "helper_lr": ("Helper", "refit", "helper learning rate"),
    "helper_sched": ("Helper", "refit", "helper LR schedule"),
    "helper_beta2": ("Helper", "refit", "helper Adam beta2"),
    "prefit": ("Helper", "refit", "helper fitted on the initial physics paths before round 1"),
    "helper_width": ("Helper", "network", "helper network width"),
    "helper_depth": ("Helper", "network", "helper network hidden layers"),
    "noise": ("Data and budget", "data paths", "data-path noising (x_T ~ pi back to A)"),
    "data_B_share": ("Data and budget", "data paths", "share of data endpoints drawn in basin B"),
    "n_off": ("Data and budget", "data paths", "noised data paths drawn per round"),
    "max_off": ("Data and budget", "data paths", "data-path pool cap (paths)"),
    "n_fit": ("Data and budget", "on-policy paths", "round-end forward paths (helper fit, next pool)"),
    "n_refresh": ("Data and budget", "on-policy paths", "forward paths per refresh"),
    "refresh_every": ("Data and budget", "on-policy paths", "forward steps per refresh"),
    "start_law": ("Data and budget", "starts", "training starts"),
    "group": ("Data and budget", "starts", "paths per start in every pool and draw"),
    "k_starts": ("Data and budget", "starts", "starts per pool per forward step"),
    "heldout": ("Data and budget", "starts", "held-out starts"),
    "heldout_halfwidth": ("Data and budget", "starts", "held-out window half-width"),
    "force_calls": ("Data and budget", "budget", "training force calls per run"),
    "start": ("System", "problem", "start A"),
    "dim": ("System", "problem", "dimension d"),
    "angle": ("System", "problem", "slow-axis angle in the x1-x2 plane (degrees)"),
    "kappa": ("System", "problem", "curvature of every cross direction"),
    "T": ("System", "problem", "horizon T"),
    "dt": ("System", "problem", "time step dt"),
    "gt": ("System", "problem", "ground-truth grid"),
    "n_eval": ("System", "evaluation", "final evaluation paths"),
    "n_eval_round": ("System", "evaluation", "per-start evaluation paths per round"),
    "floors": ("System", "evaluation", "exact-control floors computed (1 = yes)"),
    "device": ("System", "machine", "device"),
    "threads": ("System", "machine", "CPU threads"),
    "vram_frac": ("System", "machine", "GPU memory cap (share)"),
}
ROLE_ORDER = ["Forward sampler", "Helper", "Data and budget", "System"]


# ---------------------------------------------------------------------------------------------------- utilities
def rel(p):
    try:
        return os.path.relpath(os.path.normpath(p), ROOT).replace("\\", "/")
    except ValueError:
        return p.replace("\\", "/")


def sig(x, n=4):
    """Round floats to n significant figures (ints, None, strings unchanged); recursive."""
    if isinstance(x, bool) or x is None or isinstance(x, (int, str)):
        return x
    if isinstance(x, float):
        if not math.isfinite(x):
            return None
        return float(f"{x:.{n}g}")
    if isinstance(x, dict):
        return {k: sig(v, n) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sig(v, n) for v in x]
    return x


def fin(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else None


def short_wave(name):
    return re.match(r"(w\d+b?)", name).group(1)


def wave_key(name):
    m = re.match(r"w(\d+)(b?)", name)
    return int(m.group(1)), m.group(2)


def trainer_defaults(script):
    """argparse defaults and types of a trainer, read from its source (ap.add_argument calls)."""
    src = open(script, encoding="utf-8").read()
    out, types = {}, {}
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "add_argument" and node.args:
            name = ast.literal_eval(node.args[0]).lstrip("-")
            for kw in node.keywords:
                if kw.arg == "default":
                    try:
                        out[name] = ast.literal_eval(kw.value)
                    except ValueError:
                        out[name] = None     # an expression (the default grid / output path)
                elif kw.arg == "type" and isinstance(kw.value, ast.Name):
                    types[name] = kw.value.id
    out["gt"] = os.path.join(OUT, "gt_adw_b5_T2.npz").replace("\\", "/")
    return out, types


_GRID = {}
_POT = {}


def grid_potential(path):
    """(beta, h, a, eps) of a grid npz; a key missing in a grid made before the potential family has its default."""
    path = path.replace("\\", "/")
    if path not in _POT:
        with np.load(path) as d:
            _POT[path] = {k: float(d[k]) if k in d.files else v for k, v in DEFAULT_POTENTIAL.items()}
    return _POT[path]


def grid_info(path):
    """(T, dt, A) from a grid npz (only those members are read) and the grid json beside it."""
    path = path.replace("\\", "/")
    if path not in _GRID:
        with np.load(path) as d:
            T, dt, A = float(d["T"]), float(d["dt"]), float(d["A"])
        js = json.load(open(path[:-4] + ".json"))
        _GRID[path] = dict(T=T, dt=dt, A=A, piB=js["piB"], KL_pi_pT=js["KL_pi_pT"])
    return _GRID[path]


def compact_csched(cs):
    vals = [("inf" if (isinstance(c, str) and c == "inf") or (isinstance(c, float) and math.isinf(c)) else f"{float(c):g}")
            for c in cs]
    parts, i = [], 0
    while i < len(vals):
        j = i
        while j < len(vals) and vals[j] == vals[i]:
            j += 1
        parts.append(vals[i] + (f" x{j - i}" if j - i > 1 else ""))
        i = j
    return ", ".join(parts)


def effective_csched(a):
    if a.get("c_sched"):
        return [s.strip() for s in a["c_sched"].split(",")]
    return [a["c"]] * (a["rounds"] - 1) + ["inf"]


def fmt_start_law(s):
    if s == "fixed":
        return "one fixed start (the panel's)"
    kind, _, rest = s.partition(":")
    vals = ", ".join(f"{float(v):+.3f}" for v in rest.split(","))
    return f"{kind}: {vals}"


def fmt(key, v):
    """Display value of an effective arg (also the knob value)."""
    if key == "pin":
        return {"ou": "OU", "bb": "Brownian bridge", "oulin": "OU with the force at A"}.get(v, v)
    if key == "noise":
        return {"helper": "current helper", "bb": "Brownian bridge"}.get(v, v)
    if key == "helper_var":
        return {"bb": "Brownian bridge k/(k+1)", "ou": "exact harmonic chain"}.get(v, v)
    if key == "data_B_share":
        return "from pi" if v < 0 else f"{v:g}"
    if key in ("helper_exact", "prefit", "reset_opt"):
        return "yes" if v else "no"
    if key == "ema":
        return "off" if not v else f"{v:g}"
    if key in ("sched", "helper_sched"):
        return {"const": "constant", "warmcos": "warm-up then cosine"}.get(v, v)
    if key == "start_law":
        return fmt_start_law(v)
    if key == "force_calls":
        return f"{v:.3g}"
    if key == "heldout":
        return v or "none"
    return v


def text(key, v):
    f = fmt(key, v)
    if isinstance(f, float):
        f = f"{f:g}"
    return f"{MEANING[key][2]} {f}"


def parse_flags(flagstr, types):
    """'--key value' and '--key=value' (the form a value starting with '-' needs, e.g. w13's --heldout=-0.6,...)."""
    toks = shlex.split(flagstr or "")
    out, i = {}, 0
    while i < len(toks):
        k = toks[i].lstrip("-")
        if "=" in k:
            k, v = k.split("=", 1)
            i += 1
        else:
            v = toks[i + 1]
            i += 2
        t = types.get(k)
        out[k] = int(v) if t == "int" else float(v) if t == "float" else v
    return out


def planned_calls(e):
    """Training force calls of a run with effective args e (the trainers' calls_train arithmetic)."""
    N = int(round(e["T"] / e["dt"]))
    extra = 1 if e["pin"] in ("ou", "oulin") else 0
    R = len(e["_cs"])
    refreshes = sum(1 for s in range(1, e["fwd_steps"]) if s % e["refresh_every"] == 0)
    return (e["n_fit"] + R * (e["n_off"] + refreshes * e["n_refresh"] + e["n_fit"])) * (N + extra)


def kind_of(script):
    b = os.path.basename(script)
    return "nd" if "_nd" in b else "2d" if "_2d" in b else "1d"


def effective(raw, kind, defaults):
    """Effective args: absent keys at the code default, -1 helper settings resolved, c folded into c_sched, the
    grid's T, dt and start, and the planned force calls."""
    a = dict(raw)
    for k in FILL:
        if k not in a:
            a[k] = defaults[k]
    for h, f in (("helper_width", "width"), ("helper_depth", "depth"), ("helper_lr", "lr"),
                 ("helper_beta2", "beta2")):
        if a.get(h, -1) is None or a[h] < 0:
            a[h] = a[f]
    if "helper_beta2" not in raw and a["beta2"] != ADAM_BETA2:
        # the run predates --helper_beta2 (w1, w2): its trainer's helper beta2 is not recorded.  The flag's -1 shares
        # the forward's; the last committed trainer before the flag (82335fee) used Adam's default
        a["helper_beta2"] = (f"not recorded ({a['beta2']:g} if shared with the forward, {ADAM_BETA2:g} if Adam's "
                             f"default)")
    cs = effective_csched(a)
    a["_cs"] = cs
    a["c_sched"] = compact_csched(cs)
    g = grid_info(a["gt"])
    a["T"], a["dt"] = g["T"], g["dt"]
    a["start"] = round(g["A"], 4)
    if kind == "1d":
        a["dim"] = 1
    elif kind == "2d":
        a["dim"] = 2
    a["force_calls"] = planned_calls(a)
    return a


def diffable(e):
    return {k: v for k, v in e.items() if not k.startswith("_") and k not in IGNORE}


def arg_diff(e, ref):
    """Effective args of e that differ from ref, in the MEANING order (roles, then lines)."""
    a, b = diffable(e), diffable(ref)
    keys = sorted(set(a) | set(b), key=lambda k: list(MEANING).index(k) if k in MEANING else len(MEANING))
    return {k: a.get(k) for k in keys if a.get(k) != b.get(k)}


def exact_trim(diff, e):
    """diff without the settings an exact helper never uses (it is never fitted)."""
    return {k: v for k, v in diff.items() if not (e.get("helper_exact") and k in EXACT_INERT)}


def words(k, v):
    """A diff entry in words: a yes/no setting by its meaning alone, otherwise '<meaning> <value>'."""
    if v == "yes":
        return MEANING[k][2]
    if v == "no":
        return f"not: {MEANING[k][2]}"
    return f"{MEANING[k][2]} {v:g}" if isinstance(v, float) else f"{MEANING[k][2]} {v}"


def table(title, caption, header, rows):
    w = [max(len(str(h)), *(len(str(r[i])) for r in rows)) if rows else len(str(h)) for i, h in enumerate(header)]
    print(f"\n{title}\n{caption}")
    print("  " + " | ".join(str(h).ljust(w[i]) for i, h in enumerate(header)))
    print("  " + "-+-".join("-" * x for x in w))
    for r in rows:
        print("  " + " | ".join(str(c).ljust(w[i]) for i, c in enumerate(r)))


# ---------------------------------------------------------------------------------------------------- run reading
def block_means(v, step0=0):
    n = len(v)
    if not n:
        return [], []
    xs, ys = [], []
    for s in range(0, n, BLOCK):
        blk = v[s:s + BLOCK]
        xs.append(step0 + s + len(blk))
        ys.append(float(np.mean(blk)))
    return xs, ys


def loss_line(curves):
    st, fl = block_means(curves["fwd_loss"])
    line = {"step": st, "fwd_loss": fl}
    if curves.get("cert_loss"):
        st2, cl = block_means(curves["cert_loss"])
        if st2 == st:
            line["cert_loss"] = cl
    return line


def points_single(js):
    """Points of a single-start run: probes (every refresh and every round end), round-end spread and helper error."""
    pts = {}
    for p in js["curves"]["probes"]:
        kl = p.get("KL_to_target") if p.get("a") == 1.0 else None
        pts[p["step"]] = dict(step=p["step"], calls=p["calls_train"], round=p["round"], kl=fin(kl),
                              B=fin(p.get("B_frac")), bias=fin(p.get("bias_cost")), a1=p.get("a") == 1.0)
    exact = bool(js["args"].get("helper_exact"))
    F = js["args"]["fwd_steps"]
    for r in js["rounds"]:
        s = r["round"] * F
        q = pts.setdefault(s, dict(step=s, calls=r["calls_train"], round=r["round"], kl=None, B=fin(r.get("B_frac")),
                                   bias=fin(r.get("bias_cost")), a1=r.get("a") == 1.0))
        q["spread"] = fin(r.get("logw_spread"))
        # helper error after the round's refit; an exact helper is never refit, so its error as it stands
        q["herr"] = fin(r.get("helper_err_before")) if exact else fin(r.get("helper_err_after"))
    return [pts[k] for k in sorted(pts)]


def points_rounds(recs, F, getter):
    """Round-end points from round records (start-conditioned runs, failed runs' logs)."""
    out = []
    for r in recs:
        g = getter(r)
        if g is None:
            continue
        kl = g.get("KL_to_target") if r.get("a", 1.0) == 1.0 else None
        out.append(dict(step=r["round"] * F, calls=r.get("calls_train"), round=r["round"], kl=fin(kl),
                        B=fin(g.get("B_frac")), bias=fin(g.get("bias_cost")), spread=fin(g.get("logw_spread")),
                        herr=fin(g.get("helper_err_after")), a1=r.get("a", 1.0) == 1.0))
    return out


METRIC_KEYS = ["kl", "bias", "B", "spread", "herr", "ess", "var_delta", "rw_z", "cross"]


def b_dev(b, piB):
    """B share against pi(B) in percent: 100 (B / pi(B) - 1)."""
    return None if fin(b) is None else 100.0 * (b / piB - 1.0)


def b_dev_2se(n, piB):
    """2 binomial SE of b_dev at B share = pi(B) on n independent paths (percent)."""
    return 200.0 * math.sqrt((1.0 - piB) / (piB * n))


def to_arrays(pts):
    """Point arrays: both x axes, the round, and every point metric (null where not recorded)."""
    return {k: [p.get(k) for p in pts] for k in ["step", "calls", "round"] + METRIC_KEYS}


def log_error(path):
    lines = [ln.rstrip() for ln in open(path, encoding="utf-8", errors="replace") if ln.strip()]
    errs = [ln for ln in lines if re.match(r"^[\w.]*(Error|Exception)\b.*:", ln)]
    return (errs[-1] if errs else lines[-1] if lines else "empty log"), bool(errs)


def log_rounds(path):
    recs = []
    for ln in open(path, encoding="utf-8", errors="replace"):
        if ln.startswith('{"round"'):
            try:
                recs.append(json.loads(ln.replace("NaN", "null").replace("Infinity", "null")))
            except json.JSONDecodeError:
                pass
    return recs


# ---------------------------------------------------------------------------------------------------- main build
def build():
    t0 = time.time()
    bats = sorted((json.load(open(p)) for p in glob.glob(os.path.join(BAT, "*.json"))), key=lambda b: wave_key(b["name"]))
    rw = {}
    for p in glob.glob(os.path.join(RW, "w*_*.json")):
        if os.path.basename(p).startswith("w10_readout"):
            continue
        rw.update(json.load(open(p)))
    w10 = json.load(open(os.path.join(RW, "w10_readout.json")))
    cross_exact = w10["exact_control_base"]["cross_share_t05"]
    dcache = {}

    def defaults_for(script):
        if script not in dcache:
            dcache[script] = trainer_defaults(script)
        return dcache[script]

    # keys a trainer lacks (start law in 2D / d-dim, helper_var in 1D) take the other trainers' defaults
    union = dict(defaults_for(os.path.join(HERE, "half_bridge_1d.py"))[0],
                 **defaults_for(os.path.join(HERE, "half_bridge_nd.py"))[0])
    entries = []      # one per (wave, arm, seed[, start])
    for B in bats:
        w = B["name"]
        script = B.get("script", "half_bridge_1d.py")
        spath = script if os.path.isabs(script) else os.path.join(HERE, script)
        kind = kind_of(spath)
        defs, types = defaults_for(spath)
        defs = dict(union, **defs)
        common = parse_flags(B.get("common", ""), types)
        other = sorted({g for g in ({**defs, **common, **parse_flags(arm.get("flags", ""), types)}["gt"]
                                    for arm in B["arms"]) if grid_potential(g) != DEFAULT_POTENTIAL})
        if other:
            print(f"skipped battery {w}: its grids set another potential ({len(other)} grids, e.g. {other[0]}: "
                  f"{grid_potential(other[0])}); no dashboard panel describes it", file=sys.stderr)
            continue
        for arm in B["arms"]:
            flag_args = {**defs, **parse_flags(B.get("common", ""), types), **parse_flags(arm.get("flags", ""), types)}
            for s in B["seeds"]:
                stem = os.path.join(OUT, w, f"{arm['name']}_s{s}")
                base = dict(wave=w, short=short_wave(w), arm=arm["name"], seed=s, kind=kind, script=spath, battery=B)
                fa = dict(flag_args, seed=s)
                base["flag_eff"] = effective(fa, kind, defs)
                if os.path.exists(stem + ".json"):
                    js = json.load(open(stem + ".json"))
                    e = effective(js["args"], kind, defs)
                    base.update(eff=e, status="done", calls_done=js["calls_train"], wall_s=js.get("wall_s"))
                    line = loss_line(js["curves"])
                    if "final_per_start" in js:      # start-conditioned: one entry per scored start
                        F = js["args"]["fwd_steps"]
                        for key, fp in js["final_per_start"].items():
                            gp = js["grids_per_start"][key]
                            pts = points_rounds(js["rounds"], F, lambda r, key=key: r["per_start"][key])
                            last = pts[-1]
                            z = (fp["rw_B"] - fp["piB"]) / max(fp["rw_B_se"], 1e-12)
                            last.update(ess=fin(fp["ess_frac"]), var_delta=fin(fp["var_delta"]), rw_z=fin(z))
                            end = dict(kl=fp["KL_to_target"], bias=fp["bias_cost"], B=fp["B_frac"],
                                       spread=fp["logw_spread"], herr=fp["helper_err"], ess=fp["ess_frac"],
                                       var_delta=fp["var_delta"], rw_z=z)
                            entries.append(dict(base, start_key=key, A=gp["A"], piB=gp["piB"], cost=gp["KL_pi_pT"],
                                                heldout=gp.get("heldout"), pts=pts, line=line, end=end,
                                                raw_kl=fp["KL_to_target"]))
                        continue
                    pts = points_single(js)
                    f = js["final"]
                    g = js["grid"]
                    gy = js.get("grid_y") or {}
                    cost = g["KL_pi_pT"] + (gy.get("KL_pi_pT_y_total", gy.get("KL_pi_pT_y", 0.0) * (e["dim"] - 1))
                                            if gy else 0.0)
                    end = dict(kl=f.get("KL_to_target"), bias=f.get("bias_cost"), B=f.get("B_frac"),
                               spread=f.get("logw_spread"), herr=f.get("helper_err"))
                    key = f"{w}/{arm['name']}_s{s}"
                    last = pts[-1]
                    src = w10.get(key) if w in ("w10_dec03", "w10b_dec03") else rw.get(key)
                    if src is not None:
                        z = (src["Bw"] - src["piB"]) / max(src["Bw_se"], 1e-12)
                        last.update(ess=fin(src["ess_frac"]), var_delta=fin(src["var_delta"]), rw_z=fin(z))
                        end.update(ess=src["ess_frac"], var_delta=src["var_delta"], rw_z=z)
                    if key in w10 and "cross_share_t05" in w10[key]:
                        last["cross"] = fin(w10[key]["cross_share_t05"])
                        end["cross"] = w10[key]["cross_share_t05"]
                    entries.append(dict(base, A=g["A"], piB=g["piB"], cost=cost, pts=pts, line=line, end=end,
                                        raw_kl=f.get("KL_to_target")))
                else:
                    e = base["flag_eff"]
                    g = grid_info(e["gt"])
                    pts, err = [], None
                    if os.path.exists(stem + ".log"):
                        msg, is_err = log_error(stem + ".log")
                        fresh = time.time() - os.path.getmtime(stem + ".log") < RUNNING_S
                        status = "running" if fresh and not is_err else "failed"
                        err = None if status == "running" else f"{msg} (log: {rel(stem + '.log')})"
                        pts = points_rounds(log_rounds(stem + ".log"), e["fwd_steps"], lambda r: r)
                    else:
                        status = "queued"
                    entries.append(dict(base, eff=e, status=status, error=err, A=g["A"], piB=g["piB"],
                                        cost=g["KL_pi_pT"], pts=pts, line=None, end=None, raw_kl=None))
    print(f"read {len(entries)} run entries from {len(bats)} batteries in {time.time() - t0:.0f} s", file=sys.stderr)
    return bats, entries, cross_exact


def panel_of(en):
    e = en["eff"]
    if en["kind"] == "2d":
        return "2d"
    if en["kind"] == "nd":
        return f"d{e['dim']}"
    A = en["A"]
    if abs(A - DEEP_A) < 1e-3:
        return "deep"
    if abs(A - SHALLOW_A) < 1e-3:
        return "shallow"
    if abs(A - 0.3) < 1e-3:
        return "o2_p030"
    if abs(A + 0.6) < 1e-3:
        return "o2_m060"
    raise ValueError(f"no panel for start {A}")


RECIPE_MEMBERS = {   # panel -> [(wave, arm)] that are the recipe if their effective args agree with w5 R2
    "deep": [("w5_dec02", "R2"), ("w8_dec03", "R2"), ("w3_dec02", "cert_ou")],
    "shallow": [("w10_dec03", "shallow_ou")],
    "2d": [("w7_2d_dec02", "R2d")],
    "d2": [("w9_nd_dec03", "d2_ou")], "d8": [("w9_nd_dec03", "d8_ou")], "d32": [("w9_nd_dec03", "d32_ou")],
}
REF = ("w5_dec02", "R2", 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=DEFAULT_OUT, help="dashboard JSON to write")
    ap.add_argument("--page", nargs="?", const=DEFAULT_PAGE, default=None,
                    help=f"also render the page (default {rel(DEFAULT_PAGE)}) if the template exists")
    args = ap.parse_args()

    bats, entries, cross_exact = build()
    for en in entries:
        en["panel"] = panel_of(en)
    ref = next(en for en in entries if (en["wave"], en["arm"], en["seed"]) == REF)["eff"]

    # ---- (a) baseline membership
    in_base, rows_a = set(), []
    for panel, members in RECIPE_MEMBERS.items():
        for w, arm in members:
            ens = [en for en in entries if en["wave"] == w and en["arm"] == arm and en["status"] == "done"]
            diffs = {}
            for en in ens:
                for k, v in arg_diff(en["eff"], ref).items():
                    diffs.setdefault(k, set()).add(str(fmt(k, v)))
            ok = not diffs
            if ok:
                in_base.add((w, arm))
            seeds = ", ".join(str(en["seed"]) for en in ens)
            d = "; ".join(f"{k}: {'/'.join(sorted(v))} (w5 R2: {fmt(k, diffable(ref).get(k))})"
                          for k, v in diffs.items()) or "none"
            rows_a.append((panel, f"{short_wave(w)} {arm}", seeds, d, "baseline 'recipe'" if ok else "own config"))
    table("(a) Baseline membership",
          "Each candidate arm's effective args (absent keys at the code default, -1 helper settings resolved, c folded "
          "into the c schedule) against w5 R2 seed 2, ignoring seed, out, device, threads, vram_frac, n_eval, eval_gts "
          "and the panel's own system (dim, start, grid path, angle, kappa); T and dt are compared. One row per arm, "
          "every finished seed checked.",
          ["panel", "arm", "seeds checked", "arg differences from w5 R2", "decision"], rows_a)
    # any other arm with no difference at all would also be a replicate of the recipe
    for en in entries:
        en["is_base"] = (en["wave"], en["arm"]) in in_base

    # ---- configs, diffs, knobs
    panel_ref = {}
    for en in entries:
        if en["is_base"] and en["status"] == "done":
            panel_ref.setdefault(en["panel"], en["eff"])
    cfg_order, cfg = [], {}
    for en in entries:
        if en["is_base"]:
            en["cid"] = "recipe"
            continue
        cid = f"{en['short']}/{en['arm']}"
        en["cid"] = cid
        if cid not in cfg:
            cfg_order.append(cid)
            base_eff = panel_ref.get(en["panel"], panel_ref["deep"])
            cfg[cid] = dict(entries=[], diff_raw=exact_trim(arg_diff(en["eff"], base_eff), en["eff"]),
                            wave=en["wave"], arm=en["arm"], battery=en["battery"], script=en["script"], eff=en["eff"],
                            panels=[])
        cfg[cid]["entries"].append(en)
        if en["panel"] not in cfg[cid]["panels"]:
            cfg[cid]["panels"].append(en["panel"])
    # a run whose effective args differ from its config's first run (other than seed) would be mislabelled
    for cid, c in cfg.items():
        for en in c["entries"]:
            if en["status"] == "done" and arg_diff(en["eff"], c["eff"]):
                print(f"WARNING {cid}: run seed {en['seed']} differs from the config's first run: "
                      f"{arg_diff(en['eff'], c['eff'])}", file=sys.stderr)
        # the displayed diff: an exact helper's pin is tagged inert (pin + helper = the exact reversal)
        c["diff"] = {k: fmt(k, v) for k, v in c["diff_raw"].items()}
        if c["eff"].get("helper_exact") and "pin" in c["diff"]:
            c["diff"]["pin"] = f"{c['diff']['pin']} (no effect with the exact helper)"

    # ---- (e) repeats: a finished run with the same panel, start, seed and effective args as an earlier one
    def rkey(en):
        return en["panel"], en.get("start_key"), en["seed"], json.dumps(diffable(en["eff"]), sort_keys=True,
                                                                        default=str)
    first = {}
    for en in entries:
        if en["status"] == "done":
            first.setdefault(rkey(en), en)
    rows_e, repeat_of = [], {}
    for en in entries:
        src = first.get(rkey(en)) if en["status"] == "done" else None
        if src is not None and src is not en:
            rel_dev = abs(en["raw_kl"] - src["raw_kl"]) / abs(src["raw_kl"])
            rows_e.append((f"{en['short']}/{en['arm']}_s{en['seed']}", f"{src['short']}/{src['arm']}_s{src['seed']}",
                           en["panel"], f"{en['raw_kl']:.7g}", f"{src['raw_kl']:.7g}", f"{rel_dev:.1e}"))
    for cid in cfg_order:
        done = [en for en in cfg[cid]["entries"] if en["status"] == "done"]
        srcs = [first[rkey(en)] for en in done]
        owners = {s["cid"] for s in srcs}
        if done and len(owners) == 1 and cid not in owners:
            dev = max(abs(en["raw_kl"] - s["raw_kl"]) / abs(s["raw_kl"]) for en, s in zip(done, srcs))
            of = owners.pop()
            if dev < 1e-4:
                repeat_of[cid] = dict(
                    short=f"repeat of {of} (same args and seeds, identical runs)",
                    long=f"repeat of {of}: the same effective args and seeds, identical runs (final KL to the exact "
                         f"drift equal within {max(dev, 1e-12):.0e} relative); not an independent replicate")
            else:
                repeat_of[cid] = dict(
                    short=f"rerun of {of} (same args and seeds)",
                    long=f"rerun of {of}: the same effective args and seeds, final KL to the exact drift differs by "
                         f"up to {dev:.1%} relative")

    knob_vals = {}
    for c in cfg.values():
        for k, v in c["diff"].items():
            knob_vals.setdefault(k, []).append(v)
    ref_d = diffable(ref)
    knobs = []
    for k in sorted(knob_vals, key=lambda k: (ROLE_ORDER.index(MEANING[k][0]), list(MEANING).index(k))):
        base_v = fmt(k, ref_d.get(k))
        vals = [base_v] + [v for v in dict.fromkeys(knob_vals[k]) if v != base_v]
        knobs.append(dict(name=k, label=MEANING[k][2], base=base_v, values=vals))
    knobs.append(dict(name="wave", label="wave (battery)", base="recipe",
                      values=["recipe"] + list(dict.fromkeys(c["wave"] and short_wave(c["wave"]) for c in cfg.values()))))
    configs = [dict(cid="recipe", label="recipe: c = inf every round, route penalty 1, OU pin, helper noising, "
                                        "2,000 forward steps x 7 rounds (pooled across waves)", diff={})]
    for cid in cfg_order:
        c = cfg[cid]
        diff = dict(c["diff"])
        lab = "; ".join(words(k, v) for k, v in diff.items()
                        if not (k == "pin" and c["eff"].get("helper_exact")))   # an exact helper's pin: inert
        lab = lab or "recipe settings, separate battery (replicate)"
        if cid in repeat_of:
            lab = f"{repeat_of[cid]['short']}: {lab}"
        diff["wave"] = short_wave(c["wave"])
        configs.append(dict(cid=cid, label=lab, diff=diff))

    # ---- (b) config diffs against battery flags
    rows_b = []
    picks = ["w1/steps8k", "w2/cert2k_norefit", "w3/J_ou", "w4/Rstar_T1", "w5/R2_w32", "w6/R2_lr3e-3",
             "w7/J2d_ou", "w9/d8_exact", "w11/d32_ou_hvou", "w12/o2a_minima"]
    recipe_flag_eff = next(en for en in entries if (en["wave"], en["arm"], en["seed"]) == REF)["flag_eff"]
    for cid in picks:
        c = cfg[cid]
        en = c["entries"][0]
        base_flag = recipe_flag_eff if en["panel"] in ("deep", "o2_p030", "o2_m060") else next(
            x for x in entries if x["is_base"] and x["panel"] == en["panel"])["flag_eff"]
        fd = {k: fmt(k, v) for k, v in exact_trim(arg_diff(en["flag_eff"], base_flag), en["flag_eff"]).items()}
        jd = {k: fmt(k, v) for k, v in c["diff_raw"].items()}
        arm_flags = next(a["flags"] for a in c["battery"]["arms"] if a["name"] == c["arm"]) or "(none)"
        rows_b.append((cid, "; ".join(f"{k}={v}" for k, v in jd.items()), arm_flags[:70],
                       "yes" if fd == jd else f"NO: flags give {fd}"))
    table("(b) Config diffs against the battery flags",
          "Ten configs: the diff the dashboard shows (from the run file's recorded args, first seed) against the same "
          "diff rebuilt from the battery spec (trainer defaults read from the script's argparse + common + arm flags) "
          "versus the recipe's spec; 'same' = the two diffs agree key for key. Arm flags truncated at 70 characters.",
          ["config", "dashboard diff (arg=value)", "arm flags in the battery", "same as from flags"], rows_b)

    # ---- runs
    runs = []
    for en in entries:
        mark = max(KL_MARK, KL_MARK_FRAC * en["cost"])
        name = f"{en['short']}/{en['arm']}_s{en['seed']}" + (f" (start {en['start_key']})" if en.get("start_key") else "")
        r = dict(name=name, cid=en["cid"], panel=en["panel"], seed=en["seed"], status=en["status"])
        if en.get("error"):
            r["error"] = en["error"]
        if en["pts"]:
            r["points"] = to_arrays(en["pts"])
            # pi(B) is the target only at a = 1: finite-c points are left out, as the KL probes are
            r["points"]["B_dev"] = [b_dev(p.get("B"), en["piB"]) if p.get("a1") else None for p in en["pts"]]
        if en.get("line"):
            r["line"] = en["line"]
        if en.get("end"):
            r["end"] = {k: v for k, v in en["end"].items() if fin(v) is not None}
            if "B" in r["end"]:
                r["end"]["B_dev"] = b_dev(r["end"]["B"], en["piB"])
        e = en["eff"]
        r["extent"] = dict(step=len(e["_cs"]) * e["fwd_steps"], calls=en.get("calls_done") or e["force_calls"])
        klp = [(p["step"], p["kl"]) for p in en["pts"] if p.get("kl") is not None]
        r["pass_at"] = next((s for s, v in klp if v <= mark), None)
        endkl = fin((en.get("end") or {}).get("kl"))
        r["pass_end"] = (endkl <= mark) if endkl is not None else None
        runs.append(r)
        en["run"] = r
        en["mark"] = mark

    # ---- (c) end KL against raw final values (the run files read again, independently of the export path)
    rows_c = []
    cells = [("recipe", "deep"), ("recipe", "d32"), ("w1/base400", "deep"), ("w2/cert8k", "deep"),
             ("w4/Rstar_T5", "deep"), ("w6/R2_norefit", "deep"), ("w7/R2d_8k", "2d"), ("w10/shallow_bb", "shallow"),
             ("w11/d32_exact_hvou", "d32"), ("w12/o2a_minima", "o2_p030")]
    for cid, panel in cells:
        en = next(x for x in entries if x["cid"] == cid and x["panel"] == panel and x["status"] == "done")
        raw = json.load(open(os.path.join(OUT, en["wave"], f"{en['arm']}_s{en['seed']}.json")))
        rk = raw["final_per_start"][en["start_key"]]["KL_to_target"] if en.get("start_key") else             raw["final"]["KL_to_target"]
        ek = sig(en["run"]["end"]["kl"])          # the value as written (4 significant figures)
        rows_c.append((cid, panel, en["run"]["name"], f"{ek:.4g}", f"{rk:.6g}",
                       "yes" if float(f"{rk:.4g}") == ek else "NO", f"{en['mark']:.4g}", en["run"]["pass_end"]))
    table("(c) End KL per config x panel against the raw run files",
          "Ten config-panel cells, the first finished run of each: the exported end KL to the exact drift (nats, 4 "
          "significant figures) against the run file's final.KL_to_target (or final_per_start[start] for w12), both "
          "on the 20,000-path final evaluation; the pass mark is max(0.05 nats, 5% of the run's exact cost).",
          ["config", "panel", "run", "exported end KL (nats)", "raw final KL (nats)", "match at 4 s.f.",
           "pass mark (nats)", "passes at end"], rows_c)

    # ---- (d) run counts per wave
    rows_d = []
    for B in bats:
        w = B["name"]
        ens = [en for en in entries if en["wave"] == w]
        per = 4 if w.startswith("w12") else 1
        cnt = {s: sum(1 for en in ens if en["status"] == s) for s in render.STATUSES}
        calls_ok = sum(1 for en in ens if en["status"] == "done" and en["calls_done"] == en["eff"]["force_calls"])
        rows_d.append((short_wave(w), len(B["arms"]), len(B["seeds"]), len(B["arms"]) * len(B["seeds"]) * per, len(ens),
                       cnt["done"], cnt["failed"], cnt["running"], cnt["queued"],
                       f"{calls_ok}/{cnt['done']}"))
    table("(d) Run counts and status per wave against the battery definitions",
          "Expected entries = arms x seeds in the battery spec (w12: x 4 scored starts, one dashboard entry each); "
          "status from the run files: done = final json present, failed = json missing and the log ends in an error "
          "(partial round-end points from the log), running = json missing and the log touched within 15 min, queued = "
          "no log. Last column: done entries whose recorded training force calls equal the trainers' calls_train "
          "arithmetic recomputed from the effective args.",
          ["wave", "arms", "seeds", "expected entries", "exported entries", "done", "failed", "running", "queued",
           "force calls recomputed = recorded"], rows_d)

    # ---- (e) repeats (found before the configs were labelled)
    table("(e) Repeated runs",
          "Every finished run whose panel, scored start, seed and effective args (as in table (a)) equal an earlier "
          "run's, with both final KL to the exact drift (nats, 20,000-path final evaluation) and their relative "
          "difference. A config is marked 'repeat of' when all its finished runs repeat one earlier config.",
          ["run", "repeats run", "panel", "final KL (nats)", "earlier final KL (nats)", "relative difference"],
          rows_e or [("none", "", "", "", "", "")])

    # ---- panels
    def pcost(p):
        xs = [en["cost"] for en in entries if en["panel"] == p and en["status"] == "done" and en["eff"]["T"] == 2.0
              and en["eff"]["dt"] == 0.002]
        return xs[0]

    def ppiB(p):
        return next(en["piB"] for en in entries if en["panel"] == p)

    def pmark(p):
        return max(KL_MARK, KL_MARK_FRAC * pcost(p))

    sysd = ("beta = 5 (sigma^2 = 2/beta), horizon T = 2, Euler-Maruyama dt = 2e-3 (1,000 steps per path); "
            "U(x) = (x^2 - 1)^2 + 0.25x; B = {x > 0.0627}, the side of the barrier top away from the deep minimum")
    desc = {
        "deep": f"Asymmetric double well, start at the deeper minimum A = -1.030; {sysd}. Exact cost KL(pi||p_T) = "
                f"{pcost('deep'):.4f} nats, pi(B) = {ppiB('deep'):.4f}, p_T(B|A) = 0.00242. Arms with their own T or "
                f"dt (w4, w5: T = 1, T = 5, dt = 1e-3) are scored on their own grids (exact cost 0.394 nats at T = 1, "
                f"0.143 at T = 5); the lines drawn here are the T = 2 values.",
        "shallow": f"The same well, start at the shallower minimum A = +0.967: B is now the start's own basin, so a "
                   f"B share above pi(B) means too many paths stay. beta = 5, T = 2, dt = 2e-3. Exact cost KL(pi||p_T) "
                   f"= {pcost('shallow'):.3f} nats (13.6x the deep start), pi(B) = {ppiB('shallow'):.4f}, "
                   f"p_T(B|A) = 0.973.",
        "2d": f"2D rotated separable well: the 1D well along e = (cos 30 deg, sin 30 deg) and an OU direction "
              f"(curvature kappa = 4) across; start s = -1.030 on e, y = 0; B = {{s > 0.0627}}. beta = 5, T = 2, "
              f"dt = 2e-3. Exact cost {pcost('2d'):.4f} nats (the cross direction adds about 3e-15), "
              f"pi(B) = {ppiB('2d'):.4f}. Trainer half_bridge_2d.py.",
    }
    for d in (2, 8, 32):
        desc[f"d{d}"] = (f"Rotated well in d = {d} dimensions: the 1D well along e (30 deg in the x1-x2 plane) and "
                         f"{d - 1} independent OU direction{'s' if d > 2 else ''} (kappa = 4) across; start s = -1.030, "
                         f"y = 0; beta = 5, T = 2, dt = 2e-3. Exact cost {pcost(f'd{d}'):.4f} nats, "
                         f"pi(B) = {ppiB(f'd{d}'):.4f}. Trainer half_bridge_nd.py"
                         + (" (at d = 2 the same system and draws as the 2D panel)." if d == 2 else "."))
    o2c = {p: next(en["cost"] for en in entries if en["panel"] == p) for p in ("o2_p030", "o2_m060")}
    desc["o2_p030"] = (f"1D well, start A = +0.30 on the barrier's B side, scored on the start-conditioned run (w12) "
                       f"that trained on the two minima only; beta = 5, T = 2, dt = 2e-3. Exact cost KL(pi||p_T) = "
                       f"{o2c['o2_p030']:.3f} nats, pi(B) = 0.0852, p_T(B|A) = 0.806. No recipe runs here.")
    desc["o2_m060"] = (f"1D well, start A = -0.60 on the deep basin's barrier-side flank, never a training start of "
                       f"w12; beta = 5, T = 2, dt = 2e-3. Exact cost KL(pi||p_T) = {o2c['o2_m060']:.3f} nats, "
                       f"pi(B) = 0.0852, p_T(B|A) = 0.0067. No recipe runs here.")
    names = {"deep": "1D, deep start", "shallow": "1D, shallow start", "2d": "2D rotated well", "d2": "d = 2",
             "d8": "d = 8", "d32": "d = 32", "o2_p030": "1D, start +0.30 (never a training start)",
             "o2_m060": "1D, start -0.60 (never a training start)"}
    panels = []
    for p in ["deep", "shallow", "2d", "d2", "d8", "d32", "o2_p030", "o2_m060"]:
        cost = pcost(p) if p not in o2c else o2c[p]
        lines = {"kl": [dict(y=max(KL_MARK, KL_MARK_FRAC * cost), label="pass mark")],
                 "bias": [dict(y=cost, label="exact cost")],
                 "B": [dict(y=ppiB(p), label="target pi(B)")]}
        if p == "deep":
            lines["cross"] = [dict(y=cross_exact, label="exact drift")]
        panels.append(dict(id=p, name=names[p], desc=desc[p], lines=lines))

    def loss_scale(k):     # log if every recorded value is positive, else symlog
        vals = [v for en in entries if en.get("line") for v in en["line"].get(k, []) if fin(v) is not None]
        return "log" if vals and min(vals) > 0 else "symlog"

    piB_ref = ppiB("deep")
    se_end, se_round, se_refresh = (b_dev_2se(n, piB_ref) for n in (20000, 4096, 512))
    metrics = [
        dict(id="kl", label="KL of the learned drift to the exact drift", short="KL to exact drift", unit="nats",
             scale="log", better="lower", floor=1e-4, ceil=100),
        dict(id="bias", label="bias cost, KL of the learned forward's path law to physics", short="bias cost",
             unit="nats", scale="log", better=None, floor=1e-3, ceil=100, ratio=True),
        dict(id="B", label="share of forward paths ending in B", short="B share", unit="fraction", scale="linear",
             better=None, ratio=False),
        dict(id="B_dev", label="B share against pi(B): 100 (B share / pi(B) - 1)", short="B share vs pi(B)",
             unit="% of pi(B)", menu="B share against pi(B) (% of pi(B))", scale="symlog", better=None, ratio=False,
             lines=[dict(y=0, label="target pi(B)"),
                    dict(y=-se_end, label=f"-2 SE ({se_end:.1f}%), 20,000 paths"),
                    dict(y=se_end, label=f"+2 SE ({se_end:.1f}%), 20,000 paths")]),
        dict(id="spread", label="log-w spread within endpoint bins (round ends)", short="log-w spread", unit="nats",
             scale="log", better="lower"),
        dict(id="herr", label="helper error against the exact reversal (end of every round but the last, after the "
                              "refit, on the paths it was fitted to; w12: fresh per-start paths; exact helper: no "
                              "refit, every round end)",
             short="helper error", menu="helper error against the exact reversal (nats)", unit="nats", scale="log",
             better="lower", floor=1e-4, ceil=100),
        dict(id="ess", label="effective sample size fraction of the endpoint reweighting", short="ESS fraction",
             unit="fraction", scale="linear", better="higher", ratio=False, end_only=True),
        dict(id="var_delta", label="variance of the log-weight residual delta", short="Var delta", unit="nats^2",
             scale="log", better="lower", end_only=True),
        dict(id="rw_z", label="reweighted B against pi(B), in standard errors", short="reweighted B z", unit="SE",
             scale="linear", better=None, ratio=False, floor=-10, ceil=10, end_only=True,
             lines=[dict(y=-2, label="-2 SE"), dict(y=2, label="+2 SE")]),
        dict(id="cross", label="share of B-landing paths on the B side of the barrier at t = 0.5 (w10_readout.py)",
             short="on B side at t = 0.5", menu="share on the B side at t = 0.5 (fraction)", unit="fraction",
             scale="linear", better=None, ratio=False, end_only=True),
        dict(id="fwd_loss", label="forward training loss per step: batch variance of delta + route-penalty weight x "
                                  "penalty term (200-step means)", short="forward loss", menu="forward training loss (nats^2)",
             unit="nats^2", scale=loss_scale("fwd_loss"), better=None, ratio=False, floor=1e-3, ceil=1e3),
        dict(id="cert_loss", label="route-penalty term per step: mean (log w - g(x_T))^2 (200-step means)",
             short="route-penalty term", menu="route-penalty term (nats^2)", unit="nats^2",
             scale=loss_scale("cert_loss"), better=None, ratio=False, floor=1e-3, ceil=1e3),
    ]

    # ---- details
    def settings(e, scored=None):
        """Drawer cards of effective args e; scored = the scored starts of a start-conditioned run."""
        secs = {}
        cond = e.get("start_law") != "fixed"
        for k in MEANING:
            if k not in e or k.startswith("_"):
                continue
            if k in ("group", "k_starts", "center", "heldout", "heldout_halfwidth", "n_eval_round") and not cond:
                continue                       # inert with one fixed start
            if k in ("angle", "kappa") and e.get("dim", 1) == 1:
                continue
            if e.get("helper_exact") and k in EXACT_INERT:
                continue                       # an exact helper is never fitted
            role, ln, _ = MEANING[k]
            v = rel(e[k]) if k == "gt" else e[k]
            t = text(k, v)
            if k == "pin" and e.get("helper_exact"):
                t = f"{t} ({PIN_EXACT})"
            if cond and k == "start":          # the trainer docstring: the --gt grid supplies only pi, T and dt
                t = "scored starts (eval_gts): " + ", ".join(f"{a:+.3f}" for a in scored)
            if cond and k == "gt":
                t = f"source of pi, T and dt (no start's grid) {v}"
            secs.setdefault(role, {}).setdefault(ln, []).append([k, t])
        return [dict(title=role, lines=[dict(label=ln, items=items) for ln, items in secs[role].items()])
                for role in ROLE_ORDER if role in secs]

    details = {}
    mem = {}
    for en in entries:
        if en["is_base"]:
            mem.setdefault(en["panel"], {}).setdefault(f"{en['wave']} {en['arm']}", []).append(str(en["seed"]))
    details["recipe"] = [dict(title="Battery", compare=False, lines=[
        dict(label="waves", items=[[p, f"{p}: " + "; ".join(f"{k} (seeds {', '.join(v)})" for k, v in d.items())]
                                   for p, d in mem.items()]),
        dict(label="question", items=[["note", "the final recipe: c = inf in all 7 rounds, route penalty 1, OU pin, "
                                               "helper noising, 2,000 forward steps per round with a refresh every "
                                               "500, data pool cap 2,048; settings below are w5 R2's (deep start)"]]),
        dict(label="trainer", items=[["script", "half_bridge_1d.py (w3, w5, w8; w10 frozen a6d34ffc), "
                                                "half_bridge_2d.py (w7), half_bridge_nd.py (w9)"]]),
    ])] + settings(ref)
    for cid in cfg_order:
        c = cfg[cid]
        B = c["battery"]
        seeds = ", ".join(str(s) for s in B["seeds"])
        scored = list(dict.fromkeys(en["A"] for en in c["entries"])) if c["eff"].get("start_law") != "fixed" else None
        lines = [dict(label="waves", items=[["wave", f"{B['name']}, arm {c['arm']} (seeds {seeds})"]])]
        if cid in repeat_of:
            lines.append(dict(label="repeat", items=[["repeat_of", repeat_of[cid]["long"]]]))
        lines += [dict(label="question", items=[["note", B.get("note", "")]]),
                  dict(label="trainer", items=[["script", rel(c["script"])]])]
        details[cid] = [dict(title="Battery", compare=False, lines=lines)] + settings(c["eff"], scored)

    # which runs carry the reweighting and the B-side share (stated in the note, read from the export)
    def seeds_txt(ens):
        out = {}
        for en in ens:
            out.setdefault(f"{en['short']} {en['arm']}", []).append(en["seed"])
        return ", ".join(f"{k} s{min(v)}-{max(v)}" if v == list(range(min(v), max(v) + 1)) and len(v) > 1
                         else f"{k} s{', s'.join(map(str, v))}" for k, v in out.items())
    done = [en for en in entries if en["status"] == "done"]
    no_rw = [w for w in dict.fromkeys(en["short"] for en in done)
             if not any(fin(en["end"].get("ess")) is not None for en in done if en["short"] == w)]
    no_rw_txt = ", ".join(f"{w} (panel {', '.join(dict.fromkeys(names[en['panel']] for en in done if en['short'] == w))})"
                          for w in no_rw) or "no wave"
    with_cross = [en for en in done if fin(en["end"].get("cross")) is not None]
    deep_base = [en for en in done if en["is_base"] and en["panel"] == "deep"]
    n_cross_base = sum(1 for en in deep_base if fin(en["end"].get("cross")) is not None)
    note = ("**Dots joined by lines** are evaluations of the current forward on fresh paths (every on-policy "
            "refresh and round end); the **table** holds end values from the final 20,000-path evaluation. **Grey** "
            "is the final recipe, pooled across waves. **Horizontal lines**: the KL pass mark, the exact bias cost "
            "KL(pi||p_T), the target pi(B) and +-2 SE. The recipe trains 7 rounds x 2,000 forward steps.")
    guide = ("**Terms.** Physics: dx = b(x) dt + sigma dW from the start A, with b = -U'. pi = the Boltzmann law of U, "
            "the target law of the endpoint x_T; p_T = physics' law of x_T from A. A run learns a control u_theta "
            "added to b (the forward, path law P_F) so that x_T ~ pi; u* = the exact control, from a grid solution. "
            "A round's endpoint exponent c sets a = c / (1 + c) and the round's target endpoint law pi^a p_T^(1-a); "
            "a = 1 (c = inf) is the final target. The helper is a learned backward kernel (path law P_B) that noises "
            "data paths from x_T ~ pi back to A and enters the loss; its drift is a fixed default, the pin (Brownian "
            "bridge to A, or OU: the exact reversal of the harmonic well at A, with the true force), plus a learned "
            "correction; rev* = the exact physical reversal. log w = log P_phys - log P_F. g(x_T) is a small learned "
            "function of the endpoint; the route penalty, weight x mean (log w - g(x_T))^2, is zero iff the "
            "forward's bridges are physical.\n\n"
            "**Dots joined by lines** are evaluations of the current forward on fresh paths: at every on-policy "
            "refresh (every 500 forward steps in the recipe, on its 512 refresh paths) and at every round end (on "
            "the 4,096 round-end paths); the start-conditioned run (w12) is scored per start at round ends only "
            "(4,096 paths per start), and spread and helper error are round-end values. The **table's end value** is "
            "the final evaluation on 20,000 fresh paths (helper error: on the first 4,096 of them). ESS, Var delta "
            "and reweighted z come from a separate 20,000-path reweighting draw (reweight_endpoints.py; w10 and w10b: "
            "w10_readout.py), except w12, which computes them on its final-evaluation draw; "
            f"{no_rw_txt} {'has' if len(no_rw) == 1 else 'have'} no reweighting. The share on "
            "the B side at t = 0.5 comes from w10_readout.py's own 20,000-path draw and exists only for "
            f"{seeds_txt(with_cross)}; the grey value on the deep panel is the mean of {n_cross_base} of the "
            f"{len(deep_base)} deep-start recipe runs. The two training-loss metrics have no dots: their line is the "
            "200-step mean of the per-step value.\n\n**Grey** is the recipe pooled across waves with its seeds (deep: "
            "w3 cert_ou s0-1, w5 R2 s2-3, w8 R2 s4-11; shallow: w10 shallow_ou s0-1; 2D: w7 R2d s0-1; d = 2, 8, 32: "
            "w9 d*_ou s0-1). **Horizontal lines** are the KL pass mark, the exact bias cost KL(pi||p_T), the target "
            f"pi(B) (on B share vs pi(B): 0, with +-2 SE of a 20,000-path end value, +-{se_end:.1f}%; at round ends, "
            f"4,096 paths, 2 SE is +-{se_round:.0f}%, at refreshes, 512 paths, +-{se_refresh:.0f}%; pi(B) is the "
            "target only at a = 1, so points from finite-c rounds are left out), +-2 SE for the reweighted z and the exact drift's share on the B side at "
            "t = 0.5.\n\n**Budget** of the recipe: 7 rounds x 2,000 forward steps = 14,000 steps and 5.79e7 training force calls, where "
            "one force call is one evaluation of the physical force b(x) at one point of one simulated path (1,000 "
            "per path at dt = 2e-3, 1,001 with the OU pin), counted over every path simulated for training (forward "
            "draws and noised data paths) and never for evaluation.")
    table_note = ("Ratios are to the recipe's mean on the same panel (the grey row); a panel without recipe runs "
                  "(starts +0.30, -0.60) has none. Bias cost, B share, B share vs pi(B), reweighted z and the share "
                  "on the B side at t = 0.5 are not tinted: the exact value is the target from either side. A failed "
                  "run is left out of its cell's mean (marked +failed; a cell whose seeds all failed reads failed); "
                  "its logged round-end values are drawn in the chart. A config labelled 'repeat of' re-ran an "
                  "earlier config's effective args and seeds and gave identical runs: it is not an independent "
                  "replicate. KL = (beta/4) E sum_k |u_theta - u*|^2 dt on the forward's own paths, at a = 1 only (a "
                  "probe in a finite-c round, a < 1, would compare with a different exact control, so it is left "
                  "out); bias cost = (beta/4) E sum_k |u_theta|^2 dt; log-w spread = SD of log w after removing its "
                  "mean in 40 endpoint-quantile bins (2D, d-dim: and a linear term in |y_T|^2, y = the cross "
                  "directions); helper error = (beta/4) E sum_k |rev_phi - rev*|^2 dt, rev_phi = the helper's drift "
                  "(pin + learned correction); delta = log P_F - log pi~(x_T) - log P_B (pi~ = pi unnormalised), the "
                  "loss residual at a = 1; reweighted B = self-normalised B share under weights exp(-delta), "
                  "z = (reweighted B - pi(B)) / its SE.")
    rule = ("a run passes when its KL to the exact drift is at most max(0.05 nats, 5% of its exact cost KL(pi||p_T)): "
            "0.05 nats at the deep start and in 2D / d-dim, 0.167 at the shallow start, 0.063 at start +0.30; the end "
            "judgement uses the 20,000-path final evaluation, the step is the first evaluation at or below the mark.")
    data = {
        "schema": render.SCHEMA,
        "title": "Neural-SDE half-bridge toys: all waves",
        "note": note,
        "guide": guide,
        "updated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "state_key": "nsde-toys-dashboard",
        "x_axes": [dict(id="step", label="forward training step", fmt="count"),
                   dict(id="calls", label="training force calls", fmt="count")],
        "metrics": metrics,
        "panels": panels,
        "baseline": "recipe",
        "knobs": knobs,
        "configs": configs,
        "details": details,
        "terms": {"points": "evaluations", "line": "training loss"},
        "tooltip": [dict(key="round", label="round"), dict(key="B", label="B share"),
                    dict(key="bias", label="bias cost", unit="nats")],
        "pass": dict(label="passes the KL mark: panels, by step", x="step", rule=rule),
        "table_note": table_note,
        "runs": runs,
    }
    data = render.clean(sig(data))
    problems = render.validate(data)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(data, fh, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    print(f"\nwrote {args.out}: {len(runs)} runs, {len(configs)} configs, {len(knobs)} knobs, "
          f"{os.path.getsize(args.out) / 1e6:.2f} MB")
    if problems:
        print("INVALID:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print("valid (render.validate: no problems)")
    if args.page:
        if os.path.exists(render.TEMPLATE):
            render.render(data, args.page)
            print(f"rendered {args.page} ({os.path.getsize(args.page) // 1024} kB)")
        else:
            print(f"no page: {rel(render.TEMPLATE)} does not exist yet")


if __name__ == "__main__":
    main()
