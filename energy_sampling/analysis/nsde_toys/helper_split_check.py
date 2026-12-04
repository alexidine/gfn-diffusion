"""Helper split test (half_bridge_nd.py, no forward training): is the learned helper's error ACROSS e estimation noise
or a copy of the trained forward's spurious drift?

Observation (wave 9, w9_nd_dec03, OU pin, learned helper, helper step width bb): the helper's error on the d - 1
complement directions is 0 under the bare OU pin, appears at the first refit (0.009-0.014 nats at d = 8, ~0.10 at
d = 32) and stays flat over the rounds, while its error along e falls round by round.
  H1 (estimation noise): the learned correction across, whose right value is ~0, picks up noise from a finite fit
     (n_fit paths, helper_steps, pairs).
  H2 (copying): the helper is the maximum-likelihood reversal of the paths it is fit on, so it reproduces the reversal
     of the trained forward's own spurious drift across (RMS 0.04-0.05 per extra component, exact ~3e-8), which is
     not the physical reversal rev*.

Test: fit a fresh learned helper exactly as the trainer's first refit does (Run.fit_helper by import: the Net
architecture and init of the trainer at the same seed, Adam lr 1e-3, betas (0.9, 0.999), constant LR, 2000 steps,
16384 pairs per step, --helper_var bb, --pin ou), but on n_fit paths drawn with the EXACT drift (the grid u*_a1 along
e, zero across; var_floor_check.py's forward), so there is no forward error to copy.  The fit's target across is then
the discrete Euler chain's backward mean, which differs from rev*_y only by discretisation (floor below).

Prediction, written before the runs (2026-12-04):
  H1 -> across error on exact paths about equal to the trained runs' at the same d (d = 8: 0.01-0.02 nats; d = 2:
        0.001-0.003; d = 32: 0.10-0.15) at n_fit 4096, and falling roughly as 1/n_fit (about 1/4 at 16384).
  H2 -> across error on exact paths far below the trained runs' (under 1/5 of it), whatever n_fit.
  Order of magnitude for H2 (estimate, not a measurement): a fully copied drift error of RMS 0.045 per component over
  the whole path costs (beta/4) T 0.045^2 = 0.005 nats per direction, 0.035 at d = 8 and 0.16 at d = 32.

Definitions (half_bridge_nd.py's own, Run.helper_err_sums / Run.helper_err(parts=True)):
  helper error = (beta/4) E sum_{k=1}^{N-1} |rev_phi - rev*|^2 dt at (x_{k+1}, t_{k+1}), rev_phi = pin + r_phi, in
  nats, split into the e component (along) and the d - 1 complement components (across); points where the grid's
  rev*_s is masked are dropped.  With the OU pin, pin_y = rev*_y identically, so the across error is
  (beta/4) E sum_k |r_phi,y|^2 dt: the size of the learned correction across.
  fit paths: the n_fit paths the helper was fit on (the trainer's helper_err_after_* is measured on these).
  fresh paths: n_fresh new exact-drift paths, the same set for every fit at a given d (seed 7777 + d).
  references on the fresh paths: 'pin only' (r_phi = 0: across exactly 0, along = the pin's error) and 'disc floor'
  (r_phi = var_floor_check.DiscHelper: rev*_s along e, the Euler chain's exact backward mean across) = the across
  error of an infinite-data, perfectly flexible fit to exact paths.
  t-profile: the same sums split into bins of t_{k+1} (own code; asserted to sum to the trainer's numbers).
  control (--control_pt): the same fresh-helper fit, on n_fit paths drawn from a trained forward checkpoint (wave 9's
  .pt): reproduces the trainer's setting, so it checks that this script's fit matches the trainer's.

Usage (repo env, CPU only, from energy_sampling/):
  CUDA_VISIBLE_DEVICES=-1 python analysis/nsde_toys/helper_split_check.py --d 8 --n_fit 4096 --seed 0
  CUDA_VISIBLE_DEVICES=-1 python analysis/nsde_toys/helper_split_check.py --d 8 --n_fit 4096 --seed 0 \
      --control_pt SCRATCH/nsde_toys/out/w9_nd_dec03/d8_ou_s0.pt
  python analysis/nsde_toys/helper_split_check.py --table        # reads every fit JSON in --out_dir, prints the table
  --helper_sched warmcos: the trainer's decaying helper LR (to lr / 20 after a 10% warmup) instead of wave 9's
  constant LR; separates the optimiser's stationary noise from the finite-sample part of H1.
One fit per process; outputs SCRATCH/nsde_toys/out/helper_split/{exact|ctrl}_d{d}_n{n_fit}_s{seed}[_warmcos].json.
"""
import argparse
import glob
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import half_bridge_nd as hn  # noqa: E402
from var_floor_check import DiscHelper  # noqa: E402

ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "SCRATCH", "nsde_toys", "out", "helper_split")
W9 = os.path.join(ROOT, "SCRATCH", "nsde_toys", "out", "w9_nd_dec03")
TBINS = (0.0, 0.05, 0.2, 0.5, 1.0, 2.0 + 1e-9)


def exact_step(gt):
    def f(x, k):
        s, _ = hn.to_sy(x)
        return hn.from_sy(gt.interp("ustar_a1", s, torch.tensor(k)), torch.zeros_like(x[..., 1:]))
    return f


def net_step(R, net):
    def f(x, k):
        return net(x, torch.full_like(x[..., 0], k * R.dt))
    return f


@torch.no_grad()
def draw_paths(R, drift, n):
    """(n, N+1, d) forward paths from A (the same draws as Run.sample_forward); b(x) is not kept."""
    xs = torch.empty(n, R.N + 1, R.d)
    for s in range(0, n, R.chunk):
        m = min(R.chunk, n - s)
        R._draw(drift, xs[s:s + m], torch.empty(m, R.N, R.d))
    return xs


@torch.no_grad()
def t_profile(R, helper, xs, chunk=128):
    """Helper error (beta/4) E sum_k |.|^2 dt split along e / across and into the TBINS of t_{k+1} (own code, the
    same points, mask and terms as Run.helper_err_sums)."""
    N, dt = R.N, R.dt
    kk = torch.arange(2, N + 1)
    tt = kk.double() * dt
    se, sy = torch.zeros(N - 1), torch.zeros(N - 1)
    for s in range(0, xs.shape[0], chunk):
        X = xs[s:s + chunk, 2:]
        T2 = tt.expand(X.shape[0], N - 1)
        diff = R.pin(X, T2) + helper(X, T2)
        rs, ry = R.gt.rev(X, kk)
        ok = torch.isfinite(rs) & torch.isfinite(ry).all(-1)
        rev_st = hn.from_sy(torch.where(ok, rs, torch.zeros_like(rs)),
                            torch.where(ok[..., None], ry, torch.zeros_like(ry)))
        de, dy = hn.to_sy(diff - rev_st)
        se += torch.where(ok, de ** 2, torch.zeros_like(rs)).sum(0)
        sy += torch.where(ok, (dy ** 2).sum(-1), torch.zeros_like(rs)).sum(0)
    c = dt * hn.BETA / 4 / xs.shape[0]
    se, sy = se * c, sy * c
    edges = torch.tensor(TBINS, dtype=torch.float64)
    b = torch.bucketize(tt, edges, right=True) - 1
    return dict(t_edges=list(TBINS),
                along=[float(se[b == i].sum()) for i in range(len(TBINS) - 1)],
                across=[float(sy[b == i].sum()) for i in range(len(TBINS) - 1)],
                along_total=float(se.sum()), across_total=float(sy.sum()))


@torch.no_grad()
def err_split(R, helper, xs):
    tot, mf, e, p = R.helper_err(helper, xs, parts=True)
    return dict(total=tot, masked_frac=mf, along=e, across=p)


@torch.no_grad()
def across_out_rms(R, helper, xs, npath=512):
    """RMS of the learned correction across, per complement component, on the first npath paths at k = 1..N-1."""
    N = R.N
    tt = (torch.arange(2, N + 1).double() * R.dt).expand(min(npath, xs.shape[0]), N - 1)
    _, ry = hn.to_sy(helper(xs[:npath, 2:], tt))
    return float((ry ** 2).mean().sqrt())


def fit_one(args):
    hn.set_geometry(30.0, 4.0)
    torch.set_num_threads(args.threads)
    gt = hn.GT(args.gt, torch.device("cpu"))
    d = args.d
    R = hn.Run(gt, SimpleNamespace(dim=d, pin="ou", helper_var="bb"))
    R_ou = hn.Run(gt, SimpleNamespace(dim=d, pin="ou", helper_var="ou"))   # DiscHelper's chain variance only
    t0 = time.time()
    # the trainer's init at this seed: torch.manual_seed(seed), forward Net, then helper Net
    torch.manual_seed(args.seed)
    fwd0 = hn.Net(64, 3, R.T, 0, "silu", dim=d)
    helper = hn.Net(64, 3, R.T, 0, "silu", dim=d)
    opt = torch.optim.Adam(helper.parameters(), lr=args.lr, betas=(0.9, 0.999))
    kind = "ctrl" if args.control_pt else "exact"
    if args.control_pt:
        sd = torch.load(args.control_pt, map_location="cpu")
        fwd0.load_state_dict(sd["fwd"])
        drift = net_step(R, fwd0)
    else:
        drift = exact_step(gt)
    xs = draw_paths(R, drift, args.n_fit)
    t_draw = time.time() - t0
    probes = []

    def probe(it):
        e = err_split(R, helper, xs[:512])
        probes.append(dict(step=it, along=e["along"], across=e["across"]))

    curve = []
    t1 = time.time()
    # the trainer's helper LR: constant ('const', wave 9), or --helper_sched warmcos (make_lr_fn to lr / 20 with a
    # helper_steps / 10 warmup, restarted per refit)
    lr_fn = (hn.make_lr_fn("warmcos", args.lr, args.lr / 20, max(1, args.helper_steps // 10))
             if args.helper_sched == "warmcos" else None)
    loss50 = R.fit_helper(helper, opt, xs, args.helper_steps, args.pairs, lr_fn=lr_fn, curve=curve, probe=probe,
                          probe_every=200)
    t_fit = time.time() - t1
    rec = dict(kind=kind, d=d, n_fit=args.n_fit, seed=args.seed, control_pt=args.control_pt,
               helper_steps=args.helper_steps, pairs=args.pairs, lr=args.lr, helper_sched=args.helper_sched,
               n_fresh=args.n_fresh,
               fit_loss_last50=loss50, loss_every10=curve[::10], probes_fit512=probes)
    rec["fit_paths"] = err_split(R, helper, xs)
    rec["fit_paths_across_out_rms"] = across_out_rms(R, helper, xs)
    if args.control_pt:   # how far the trained forward is off the exact drift across, on its own fit paths
        with torch.no_grad():
            u = fwd0(xs[:512, :R.N], R.tk[:R.N].expand(min(512, xs.shape[0]), R.N))
            _, uy = hn.to_sy(u)
            rec["ctrl_fwd_u_across_rms"] = float((uy ** 2).mean().sqrt())
    del xs
    # fresh exact-drift paths: one set per d (independent of seed and n_fit), streamed in chunks
    torch.manual_seed(7777 + d)
    zero = lambda x, t: torch.zeros_like(x)  # noqa: E731
    disc = DiscHelper(R_ou)
    parts = {k: [] for k in ("fit", "pin", "disc")}
    prof = []
    nf = 0
    for cx, _ in R.forward_chunks(exact_step(gt), args.n_fresh):
        parts["fit"].append(R.helper_err_sums(helper, cx))
        parts["pin"].append(R.helper_err_sums(zero, cx))
        parts["disc"].append(R.helper_err_sums(disc, cx))
        p = t_profile(R, helper, cx)
        prof.append((cx.shape[0], p))
        if nf == 0:
            rec["fresh_paths_across_out_rms"] = across_out_rms(R, helper, cx)
        nf += cx.shape[0]
        del cx
    for k, v in parts.items():
        tot, mf, e, pp = hn._herr_combine(v)
        rec[{"fit": "fresh_paths", "pin": "ref_pin_only_fresh", "disc": "ref_disc_floor_fresh"}[k]] = \
            dict(total=tot, masked_frac=mf, along=e, across=pp)
    w = np.array([m for m, _ in prof], float) / nf
    rec["fresh_t_profile"] = dict(
        t_edges=list(TBINS),
        along=[float(sum(wi * p["along"][i] for wi, (_, p) in zip(w, prof))) for i in range(len(TBINS) - 1)],
        across=[float(sum(wi * p["across"][i] for wi, (_, p) in zip(w, prof))) for i in range(len(TBINS) - 1)])
    chk_e = sum(rec["fresh_t_profile"]["along"])
    chk_y = sum(rec["fresh_t_profile"]["across"])
    assert abs(chk_e - rec["fresh_paths"]["along"]) <= 1e-6 * max(1e-3, chk_e), (chk_e, rec["fresh_paths"])
    assert abs(chk_y - rec["fresh_paths"]["across"]) <= 1e-6 * max(1e-3, chk_y), (chk_y, rec["fresh_paths"])
    rec["wall_s"] = dict(draw=t_draw, fit=t_fit, total=time.time() - t0)
    try:
        import psutil
        rec["rss_gb_end"] = psutil.Process().memory_info().rss / 2 ** 30
        rec["peak_wset_gb"] = getattr(psutil.Process().memory_info(), "peak_wset", float("nan")) / 2 ** 30
    except ImportError:
        pass
    os.makedirs(args.out_dir, exist_ok=True)
    suf = "" if args.helper_sched == "const" else f"_{args.helper_sched}"
    out = os.path.join(args.out_dir, f"{kind}_d{d}_n{args.n_fit}_s{args.seed}{suf}.json")
    with open(out, "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: rec[k] for k in ("kind", "d", "n_fit", "seed", "fit_loss_last50", "fit_paths",
                                          "fresh_paths", "ref_disc_floor_fresh", "wall_s")}), flush=True)
    print(f"wrote {out}")


def trained_refs(d):
    """Wave 9's OU-pin runs at this d (seeds 0, 1): round-1 after-refit across error (fresh helper, the like-for-like
    number), the range of after-refit across errors over rounds 1-6, and the final helper's across error."""
    out = []
    for s in (0, 1):
        p = os.path.join(W9, f"d{d}_ou_s{s}.json")
        if not os.path.exists(p):
            continue
        L = json.load(open(p))
        aft = [r["helper_err_after_perp"] for r in L["rounds"] if "helper_err_after_perp" in r]
        afe = [r["helper_err_after_e"] for r in L["rounds"] if "helper_err_after_e" in r]
        out.append(dict(seed=s, r1_across=aft[0], across_min=min(aft), across_max=max(aft),
                        final_across=L["final"]["helper_err_perp"], final_along=L["final"]["helper_err_e"],
                        r1_along=afe[0], r6_along=afe[-1]))
    return out


def table(out_dir):
    recs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(out_dir, "*_d*_n*_s*.json")))]
    recs.sort(key=lambda r: (r.get("helper_sched", "const") != "const", r["kind"] != "exact", r["d"], r["n_fit"],
                             r["seed"]))
    print("\nHelper error ACROSS e (the d - 1 complement directions; nats, (beta/4) E sum_k |rev_phi - rev*|^2 dt) of a "
          "fresh learned helper fit once by Run.fit_helper (2000 steps x 16384 pairs, OU pin, helper_var bb), on its "
          "n_fit fit paths and on 4096 fresh exact-drift paths (the same set per d), one fit per row.  'fit on' = "
          "the drift that drew the fit paths: 'exact' = grid u*_a1 along e, zero across; 'trained' = the final "
          "forward of the wave-9 OU-pin run at that d and seed (control).  'helper LR' = constant 1e-3 (wave 9) or "
          "the trainer's warmcos decay to 5e-5.  Compare the across columns with the trained wave-9 runs at the same d "
          "(round-1 refit and range over rounds 1-6, seeds 0-1); 'disc floor' = the across error of a perfect "
          "infinite-data fit to exact paths (Euler-chain discretisation only).  Along-e error on fresh paths is given "
          "for comparison (wave-9 final along-e: see the reference rows).")
    hdr = (f"{'fit on':>7} | {'helper LR':>9} | {'d':>3} | {'n_fit (paths)':>13} | {'seed':>4} | {'across, fit paths (nats)':>24} | "
           f"{'across, fresh paths (nats)':>26} | {'along e, fresh paths (nats)':>27} | "
           f"{'disc floor across (nats)':>24} | {'wave-9 across, r1 refit (nats)':>30} | "
           f"{'wave-9 across, rounds 1-6 (nats)':>32}")
    print(hdr)
    print("-" * len(hdr))
    for r in recs:
        ref = trained_refs(r["d"])
        r1 = "/".join(f"{x['r1_across']:.4f}" for x in ref) or "n/a"
        rng = (f"{min(x['across_min'] for x in ref):.4f}-{max(x['across_max'] for x in ref):.4f}" if ref else "n/a")
        print(f"{('exact' if r['kind'] == 'exact' else 'trained'):>7} | {r.get('helper_sched', 'const'):>9} | "
              f"{r['d']:>3} | {r['n_fit']:>13} | "
              f"{r['seed']:>4} | {r['fit_paths']['across']:>24.5f} | {r['fresh_paths']['across']:>26.5f} | "
              f"{r['fresh_paths']['along']:>27.4f} | {r['ref_disc_floor_fresh']['across']:>24.2e} | {r1:>30} | "
              f"{rng:>32}")
    print("\nWave-9 reference (OU pin, learned helper, helper_var bb; per seed 0/1): along-e error after the round-1 "
          "and round-6 refits and of the final helper on the final forward's paths (nats).")
    for d in sorted({r["d"] for r in recs}):
        for x in trained_refs(d):
            print(f"  d = {d:>2}, seed {x['seed']}: along r1 {x['r1_along']:.4f}, r6 {x['r6_along']:.4f}, "
                  f"final {x['final_along']:.4f}; across final {x['final_across']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default=os.path.join(ROOT, "SCRATCH", "nsde_toys", "out", "gt_adw_b5_T2.npz"))
    ap.add_argument("--d", type=int, default=8)
    ap.add_argument("--n_fit", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_fresh", type=int, default=4096)
    ap.add_argument("--helper_steps", type=int, default=2000)
    ap.add_argument("--pairs", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--helper_sched", choices=["const", "warmcos"], default="const",
                    help="helper LR schedule, as the trainer's --helper_sched (wave 9: const)")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--control_pt", default="", help="trained run .pt: fit on paths of its forward instead (control)")
    ap.add_argument("--out_dir", default=OUT)
    ap.add_argument("--table", action="store_true", help="print the table from the JSONs in --out_dir and exit")
    args = ap.parse_args()
    if args.table:
        table(args.out_dir)
    else:
        fit_one(args)


if __name__ == "__main__":
    main()
