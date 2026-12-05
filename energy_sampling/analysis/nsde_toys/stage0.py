"""Segment memo Stage 0b / 0c and the CV readout check, on the exact 2D tables (ground_truth_2d.py).  No training.

All paths are Euler-Maruyama at the trainer's dt with noise sigma (sigma^2 = 2 / beta):
    x_{k+1} = x_k + (s b(x_k) + u(x_k, t_k)) dt + sigma sqrt(dt) xi,
s = 1 except for force-scaled hot paths (s = beta_hot / beta: hot physics re-timed to the model's sigma).

Scores of a path piece over steps k0..k1 under a state d (the exact object, or the collapsed one 'kill_<ch>'):
    D_d   = sum_k [e_k . u_d - |u_d|^2 dt / 2] / sigma^2,   e_k = x_{k+1} - x_k - b(x_k) dt   (log P_F / P_phys)
    r_d   = D_d - [log h_d(x_k1, t_k1) - log h_d(x_k0, t_k0)]     (tied, anchored residual; the route residual when
                                                                      k0 = 0, k1 = N; a segment residual otherwise)
    delta_d = D_d + log P_phys + beta U(x_N) - log P_B,d       (TB residual; P_B,d = the trainer's backward kernel:
              mean x_{k+1} + rev_d(x_{k+1}, t_{k+1}) dt, variance k/(k+1) sigma^2 dt, k = 1..N-1; rev_d = the OU
              pin before t_min = 25 h^2 / sigma^2 and where the grid reversal is masked, the grid reversal after)
At the exact object every residual sits at the EM floor on any same-sigma path [segment memo 3.1-3.4].

Run:
    python stage0.py 0b --toy H            # exact-control references and the CV readout
    python stage0.py 0c --toy H            # signal of each consumer at the collapsed state
"""
import argparse
import json
import math
import os
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ground_truth_2d import Grid2D, refine_min, potential

OUT = "C:/Users/mikem/Projects/mxt_gfn/gfn_diffusion/energy_sampling/SCRATCH/nsde_toys/stage0"

# channel-2 seed discs (radius 0.15) and hot temperatures, per toy (tests.md Tables 3-4)
SEEDS = {
    # R: the upper pass sits on the blocked cut; 'gap': a disc on the upper arc at 120 degrees, about 0.6 along the
    # channel from the cut, on the A side
    "R": dict(pass_=[(0.125, 0.886)], gap=[(-0.5, 0.866)], beta_hot=1.5),
    # H: the two upper saddles (+-0.617, 1.103) are about 0.6 from the blocked cut at x = 0 (which runs through the
    # intermediate minimum (0, 1.537)); 'wall': a disc at that minimum, on the cut
    "H": dict(pass_=[(-0.617, 1.103), (0.617, 1.103)], gap=None, wall=[(0.0, 1.537)], beta_hot=1.67),
}


def rng_for(*keys):
    """Deterministic across processes (Python's str hash is salted per process)."""
    import zlib
    return np.random.default_rng(zlib.crc32(repr(keys).encode()))


class Paths:
    """EM rollouts and their scores on one grid."""

    def __init__(self, G, kill):
        self.G = G
        self.kill = kill
        self.sig = math.sqrt(G.sig2)
        self.t_min = 25 * G.h ** 2 / G.sig2
        self.count = {}

    # ------------------------------------------------------------------------------ rollouts
    def roll(self, x0, k0, L, variant=None, fscale=1.0, rng=None):
        """x0 (n, 2), k0 (n,) start steps; L steps; drift = fscale b + u_variant (variant None: no control)."""
        G, dt = self.G, self.G.dt
        n = x0.shape[0]
        X = np.empty((n, L + 1, 2)); X[:, 0] = x0
        x = x0.copy()
        for j in range(L):
            k = k0 + j
            drift = fscale * G.force(x)
            if variant is not None:
                u = G.lookup("u", variant, k, x, self.count)
                drift = drift + np.nan_to_num(u)
            x = x + drift * dt + self.sig * math.sqrt(dt) * rng.standard_normal((n, 2))
            X[:, j + 1] = x
        return X

    def data_paths(self, n, variant, rng, t_min=None):
        """The trainer's noised data paths: endpoints from the grid pi (node + uniform jitter in the cell; for a
        killed variant, pi restricted to the kept nodes), backward to A with the trainer's kernel (mean
        x_{k+1} + rev_variant dt, the OU pin before t_min and where the reversal is masked, variance
        k/(k+1) sigma^2 dt); x_0 = A."""
        G, dt, N = self.G, self.G.dt, self.G.N
        t_min = self.t_min if t_min is None else t_min
        p = G.pi.copy()
        km = G.kill_mask(variant)
        if km is not None:
            p[km.ravel()] = 0.0
        p /= p.sum()
        idx = rng.choice(p.size, n, p=p)
        x = np.stack([G.X.ravel()[idx], G.Y.ravel()[idx]], 1) + G.h * (rng.uniform(size=(n, 2)) - 0.5)
        X = np.empty((n, N + 1, 2)); X[:, N] = x
        for k in range(N - 1, 0, -1):
            t1 = (k + 1) * dt
            md = G.pin(x, t1)
            if t1 >= t_min:
                r = G.lookup("rev", variant, k + 1, x)
                ok = np.isfinite(r).all(-1)
                md = np.where(ok[:, None], r, md)
            x = x + md * dt + math.sqrt(k / (k + 1) * G.sig2 * dt) * rng.standard_normal((n, 2))
            X[:, k] = x
        X[:, 0] = G.A
        return X

    # ------------------------------------------------------------------------------ scores
    def D_and_G(self, X, k0, variant):
        """D_d over the whole piece, log h_d at both ends, and |u_d|^2 dt summed (n,)."""
        G, dt = self.G, self.G.dt
        n, L1, _ = X.shape
        D = np.zeros(n); E = np.zeros(n)
        for j in range(L1 - 1):
            k = k0 + j
            x = X[:, j]
            u = np.nan_to_num(G.lookup("u", variant, k, x))
            e = X[:, j + 1] - x - G.force(x) * dt
            D += ((e * u).sum(-1) - 0.5 * (u * u).sum(-1) * dt) / G.sig2
            E += (u * u).sum(-1) * dt
        lh0 = G.lookup("logh", variant, k0, X[:, 0])
        lh1 = G.lookup("logh", variant, k0 + L1 - 1, X[:, -1])
        return D, lh0, lh1, E

    def log_phys(self, X):
        G, dt = self.G, self.G.dt
        v = G.sig2 * dt
        out = np.zeros(X.shape[0])
        for j in range(X.shape[1] - 1):
            e = X[:, j + 1] - X[:, j] - G.force(X[:, j]) * dt
            out += -(e * e).sum(-1) / (2 * v) - math.log(2 * math.pi * v)
        return out

    def log_PB(self, X, variant, t_min=None, width="bb"):
        """The trainer's backward kernel with the exact reversal of `variant` (full paths from A, N steps).
        width 'bb': variance k/(k+1) sigma^2 dt (half_bridge_2d.py); 'ou': per eigendirection a of A's Hessian
        (curvature c_a), sigma^2 dt v_k / v_{k+1}, v_k = sum_{j<k} (1 - c_a dt)^(2j) (half_bridge_nd.py
        --helper_var ou)."""
        G, dt, N = self.G, self.G.dt, self.G.N
        t_min = self.t_min if t_min is None else t_min
        w, V = np.linalg.eigh(G.HA)
        if width == "ou":
            r2 = (1 - w * dt) ** 2                                   # (2,)
            vk = np.stack([(1 - r2 ** k) / (1 - r2) for k in range(N + 1)])   # v_k = sum_{j<k} r2^j, (N+1, 2)
        out = np.zeros(X.shape[0])
        for k in range(1, N):
            t1 = (k + 1) * dt
            x1 = X[:, k + 1]
            mean_drift = G.pin(x1, t1)
            if t1 >= t_min:
                r = G.lookup("rev", variant, k + 1, x1)
                ok = np.isfinite(r).all(-1)
                mean_drift = np.where(ok[:, None], r, mean_drift)
            d = X[:, k] - x1 - mean_drift * dt
            if width == "bb":
                var = np.full(2, k / (k + 1) * G.sig2 * dt)
            else:
                var = G.sig2 * dt * vk[k] / vk[k + 1]
            dp = d @ V                                               # components along A's eigendirections
            out += (-(dp * dp) / (2 * var) - 0.5 * np.log(2 * math.pi * var)).sum(-1)
        return out

    def crossings(self, X):
        """Net crossings of the cut per channel (n, 2: upper, lower) and whether the path touched the blocked
        column's side of the cut (crossed the cut in the killed channel)."""
        G = self.G
        xc, ys = G.cut["x"], G.cut["ysplit"]
        a = X[:, :-1]; b = X[:, 1:]
        sa = a[..., 0] - xc; sb = b[..., 0] - xc
        cr = (sa < 0) != (sb < 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            f = sa / (sa - sb)
        yc = a[..., 1] + f * (b[..., 1] - a[..., 1])
        sgn = np.where(sb > sa, 1.0, -1.0) * cr
        up = yc > ys
        net = np.stack([(sgn * up).sum(1), (sgn * ~up).sum(1)], 1)
        ch = 0 if self.kill == "kill_upper" else 1
        touched = (cr & (up if ch == 0 else ~up)).any(1)
        return net, touched


# ======================================================================================= 0b and the CV readout
def stationary_committor(G, core_kT=2.0):
    """q(x) = P(hit B's core before A's core) under physics; cores = basin nodes within core_kT of the minimum."""
    U, beta = G.U, G.beta
    coreA = G.inA & (beta * (U - U[G.inA].min()) < core_kT)
    coreB = G.inB & (beta * (U - U[G.inB].min()) < core_kT)
    free = ~(coreA | coreB)
    fi = np.flatnonzero(free.ravel()); bi = np.flatnonzero(coreB.ravel())
    L = G.L
    Lff = L[fi][:, fi].tocsc()
    rhs = -np.asarray(L[fi][:, bi].sum(axis=1)).ravel()
    q = np.zeros(U.size); q[bi] = 1.0
    q[fi] = spla.spsolve(Lff, rhs)
    q = q.reshape(U.shape)
    gq = np.stack(np.gradient(q, G.h, G.h), -1)
    return q, gq


def run_0b(toy, n_paths, chunk, dt=None, out=None):
    t0 = time.perf_counter()
    G = Grid2D(toy, dt=dt, variants=("exact",), keep=("u", "rev", "logh", "gradlogq", "logq"))
    P = Paths(G, "kill_upper")
    N, dt = G.N, G.dt
    q_st, gq_st = stationary_committor(G)
    G.tab["static"] = {"q": q_st[None].astype(np.float32), "gq": gq_st[None].astype(np.float32)}
    rows = dict(net=[], inB=[], D=[], K=[], cost=[], dK4=[], dKou=[])
    cv = dict(cos_fh=[], cos_st=[], umag=[], near=[], wq=[], ratio=[], upper=[])
    for c in range(0, n_paths, chunk):
        rng = rng_for("0b", toy, c, dt)
        m = min(chunk, n_paths - c)
        X = P.roll(np.repeat(G.A[None], m, 0), np.zeros(m, np.int64), N, "exact", rng=rng)
        net, _ = P.crossings(X)
        inB = G.in_B(X[:, -1])
        D, lh0, lh1, E = P.D_and_G(X, 0, "exact")
        lph = P.log_phys(X)
        lpb = P.log_PB(X, "exact")
        lpb4 = P.log_PB(X, "exact", t_min=4 * P.t_min)
        lpb_ou = P.log_PB(X, "exact", width="ou")
        K = lph + G.beta * G.energy(X[:, -1]) - lpb
        rows["net"].append(net); rows["inB"].append(inB); rows["D"].append(D); rows["K"].append(K)
        rows["cost"].append(E / (2 * G.sig2)); rows["dK4"].append(lpb - lpb4); rows["dKou"].append(lpb - lpb_ou)
        # CV readout on B-landing paths: at every point with 0.1 < q_stationary < 0.9 (the transition region)
        Xb = X[inB]
        if Xb.shape[0]:
            kk = np.broadcast_to(np.arange(N)[None], (Xb.shape[0], N)).ravel()
            pts = Xb[:, :N].reshape(-1, 2)
            qs = G.lookup("q", "static", 0, pts)
            sel = (qs > 0.1) & (qs < 0.9)
            pts, kk = pts[sel], kk[sel]
            u = G.lookup("u", "exact", kk, pts)
            gfh = G.lookup("gradlogq", "exact", kk, pts)
            gst = G.lookup("gq", "static", 0, pts)
            nu = np.linalg.norm(u, axis=-1)
            def cos(a, b):
                return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-300)
            ok = np.isfinite(u).all(-1) & np.isfinite(gfh).all(-1) & (nu > 0)
            cv["cos_fh"].append(cos(u, gfh)[ok]); cv["cos_st"].append(cos(u, gst)[ok]); cv["umag"].append(nu[ok])
            # size: |u*| against sigma^2 |grad log q_B(., t)| (equal where h is dominated by its B part)
            cv["ratio"].append((nu / (G.sig2 * np.linalg.norm(gfh, axis=-1) + 1e-300))[ok])
            # channel of each point (upper: y above the ridge point of the cut), for the per-channel cosines
            cv["upper"].append((pts[:, 1] > G.cut["ysplit"])[ok])
            # share of the bias energy |u|^2 of B-landing paths spent in the transition region
            uall = G.lookup("u", "exact", np.broadcast_to(np.arange(N)[None], (Xb.shape[0], N)).ravel(), Xb[:, :N].reshape(-1, 2))
            e_all = np.nansum(uall ** 2); e_sel = np.nansum(uall[sel] ** 2)
            cv["near"].append((e_sel, e_all, sel.mean()))
        print(f"  0b {toy}: {c + m}/{n_paths} paths, {time.perf_counter() - t0:.0f} s", flush=True)
    net = np.concatenate(rows["net"]); inB = np.concatenate(rows["inB"])
    D = np.concatenate(rows["D"]); K = np.concatenate(rows["K"]); delta = D + K
    nB = net[inB]
    share = nB[:, 0].sum() / nB.sum()
    # SE of a ratio of means by the delta method, on per-path net upper and net total
    a, b = nB[:, 0], nB.sum(1)
    se = math.sqrt(np.var(a - share * b) / len(a)) / b.mean()
    w = np.exp(-(delta - delta.max())); wB = w * inB
    share_rw = (wB * net[:, 0]).sum() / (wB * net.sum(1)).sum()
    ess = w.sum() ** 2 / (w ** 2).sum()
    cos_fh = np.concatenate(cv["cos_fh"]); cos_st = np.concatenate(cv["cos_st"])
    e_sel = sum(r[0] for r in cv["near"]); e_all = sum(r[1] for r in cv["near"])
    res = dict(toy=toy, dt=dt, N=N, n_paths=n_paths, grid=G.info,
               split=float(share), split_se=float(se), split_grid=G.info["exact"]["QA_upper_share"],
               split_reweighted=float(share_rw), ess_frac=float(ess / len(w)),
               B_fraction=float(inB.mean()), piB=G.piB,
               bias_cost=float(np.mean(np.concatenate(rows["cost"]))), bias_cost_grid=G.info["exact"]["KL_pi_pT"],
               var_delta=float(np.var(delta)), var_delta_tmin4=float(np.var(delta + np.concatenate(rows["dK4"]))),
               var_delta_ou_width=float(np.var(delta + np.concatenate(rows["dKou"]))),
               bias_cost_se=float(np.std(np.concatenate(rows["cost"])) / math.sqrt(n_paths)),
               B_fraction_se=float(math.sqrt(inB.mean() * (1 - inB.mean()) / n_paths)),
               out_of_box=P.count.get("out", 0), lookups=P.count.get("n", 0),
               cv=dict(points=int(cos_fh.size),
                       cos_u_gradq_finiteT=dict(median=float(np.median(cos_fh)), p10=float(np.quantile(cos_fh, 0.1)),
                                                frac_above_0p9=float(np.mean(cos_fh > 0.9))),
                       cos_u_gradq_stationary=dict(median=float(np.median(cos_st)), p10=float(np.quantile(cos_st, 0.1)),
                                                   frac_above_0p9=float(np.mean(cos_st > 0.9))),
                       size_ratio_u_over_sig2_gradlogq=dict(median=float(np.median(np.concatenate(cv["ratio"]))),
                                                            p10=float(np.quantile(np.concatenate(cv["ratio"]), 0.1)),
                                                            p90=float(np.quantile(np.concatenate(cv["ratio"]), 0.9))),
                       cos_stationary_by_channel={ch: dict(points=int(m_.sum()), median=float(np.median(cos_st[m_])),
                                                           p10=float(np.quantile(cos_st[m_], 0.1)))
                                                  for ch, m_ in (("upper", np.concatenate(cv["upper"])),
                                                                 ("lower", ~np.concatenate(cv["upper"]))) if m_.sum()},
                       bias_energy_share_in_transition_region=float(e_sel / e_all),
                       point_share_in_transition_region=float(np.mean([r[2] for r in cv["near"]]))),
               wall_s=time.perf_counter() - t0)
    print(json.dumps({k: v for k, v in res.items() if k != "grid"}, indent=1))
    if out:
        with open(out, "w") as f:
            json.dump(res, f, indent=1)
    return res


# ======================================================================================= 0c
def disc_seeds(centres, n, rng, r=0.15):
    c = np.array(centres)[rng.integers(0, len(centres), n)]
    ang = rng.uniform(0, 2 * math.pi, n); rad = r * np.sqrt(rng.uniform(0, 1, n))
    return c + np.stack([rad * np.cos(ang), rad * np.sin(ang)], 1)


def stats(l_c, l_x, calls, touched):
    """Signal of one consumer on one source: paired loss gap collapsed - exact, and the force calls to see it at
    3 sigma, 9 calls var(gap) / mean(gap)^2."""
    d = l_c - l_x
    md, vd = float(np.mean(d)), float(np.var(d))
    return dict(n=int(d.size), calls_per_sample=float(calls), touched=float(np.mean(touched)),
                loss_exact=float(np.mean(l_x)), loss_collapsed=float(np.mean(l_c)), gap=md,
                gap_se=math.sqrt(vd / d.size),
                calls_to_3sigma=float(9 * calls * vd / md ** 2) if md > 0 else float("inf"))


def run_0c(toy, n_full, n_seg, chunk, kill="kill_upper", out=None):
    t0 = time.perf_counter()
    G = Grid2D(toy, variants=("exact", kill), keep=("u", "rev", "logh"))
    P = Paths(G, kill)
    N, dt = G.N, G.dt
    cfg = SEEDS[toy]
    res = dict(toy=toy, kill=kill, grid=G.info, full={}, seg={}, leak={})
    A = G.A

    def full_scores(X, with_delta=True):
        net, touched = P.crossings(X)
        lph = P.log_phys(X) if with_delta else None
        sc = {}
        for v in ("exact", kill):
            D, lh0, lh1, _ = P.D_and_G(X, 0, v)
            sc[v] = dict(route=D - (lh1 - lh0))
            if with_delta:
                sc[v]["delta"] = D + lph + G.beta * G.energy(X[:, -1]) - P.log_PB(X, v)
        return sc, touched, net

    # ---- full paths from A: on-policy at each state, force-scaled hot, composites
    behaviours = [("fwd_exact", dict(variant="exact")), ("fwd_collapsed", dict(variant=kill)),
                  ("hot", dict(variant=None, fscale=cfg["beta_hot"] / G.beta))]
    behaviours += [("data_exact", dict(data="exact")), ("data_collapsed", dict(data=kill))]
    for tag, kw in behaviours:
        acc = dict(route_x=[], route_c=[], delta_x=[], delta_c=[], touched=[], inB=[])
        for c in range(0, n_full, chunk):
            m = min(chunk, n_full - c)
            rng = rng_for("0c", toy, tag, c)
            if "data" in kw:
                X = P.data_paths(m, kw["data"], rng)
            else:
                X = P.roll(np.repeat(A[None], m, 0), np.zeros(m, np.int64), N, rng=rng, **kw)
            sc, touched, _ = full_scores(X)
            acc["route_x"].append(sc["exact"]["route"]); acc["route_c"].append(sc[kill]["route"])
            acc["delta_x"].append(sc["exact"]["delta"]); acc["delta_c"].append(sc[kill]["delta"])
            acc["touched"].append(touched); acc["inB"].append(G.in_B(X[:, -1]))
        a = {k: np.concatenate(v) for k, v in acc.items()}
        fin = np.isfinite(a["route_x"]) & np.isfinite(a["route_c"]) & np.isfinite(a["delta_x"]) & np.isfinite(a["delta_c"])
        nonfinite = int((~fin).sum())
        a = {k: v[fin] for k, v in a.items()}
        dx = a["delta_x"] - a["delta_x"].mean(); dc = a["delta_c"] - a["delta_c"].mean()
        res["full"][tag] = dict(
            route=stats(a["route_c"] ** 2, a["route_x"] ** 2, N, a["touched"]),
            var_delta=stats(dc ** 2, dx ** 2, N, a["touched"]),
            route_mean_exact=float(a["route_x"].mean()), route_mean_collapsed=float(a["route_c"].mean()),
            B_fraction=float(a["inB"].mean()), nonfinite=nonfinite)
        print(f"  0c {toy} full {tag}: touched {a['touched'].mean():.4f}; route loss x/c "
              f"{np.mean(a['route_x'] ** 2):.4g}/{np.mean(a['route_c'] ** 2):.4g}; var delta x/c "
              f"{np.var(a['delta_x']):.4g}/{np.var(a['delta_c']):.4g}; {time.perf_counter() - t0:.0f} s", flush=True)

    # ---- seeded pieces: physics and forward-from-seed segments of several lengths; composites from pass seeds
    seed_laws = {"pass": cfg["pass_"]}
    if cfg.get("gap"):
        seed_laws["gap"] = cfg["gap"]
    if cfg.get("wall"):
        seed_laws["wall"] = cfg["wall"]
    lengths = [25, 100, 250, N // 2]
    for law, centres in seed_laws.items():
        for L in lengths:
            for beh in ("phys", "fwd_collapsed"):
                acc = dict(lx=[], lc=[], touched=[])
                for c in range(0, n_seg, chunk):
                    m = min(chunk, n_seg - c)
                    rng = rng_for("seg", toy, law, L, beh, c)
                    x0 = disc_seeds(centres, m, rng)
                    k0 = rng.integers(0, N - L + 1, m)
                    X = P.roll(x0, k0, L, variant=(kill if beh == "fwd_collapsed" else None), rng=rng)
                    _, touched = P.crossings(X)
                    for v, key in (("exact", "lx"), (kill, "lc")):
                        D, lh0, lh1, _ = P.D_and_G(X, k0, v)
                        acc[key].append((D - (lh1 - lh0)) ** 2)
                    acc["touched"].append(touched)
                a = {k: np.concatenate(v) for k, v in acc.items()}
                fin = np.isfinite(a["lx"]) & np.isfinite(a["lc"])
                st = stats(a["lc"][fin], a["lx"][fin], L, a["touched"][fin])
                st["nonfinite"] = int((~fin).sum())
                res["seg"][f"{law}_L{L}_{beh}"] = st
                print(f"  0c {toy} seg {law} L={L} {beh}: touched {st['touched']:.3f}; loss x/c "
                      f"{st['loss_exact']:.4g}/{st['loss_collapsed']:.4g}; calls to 3 sigma {st['calls_to_3sigma']:.3g}; "
                      f"{time.perf_counter() - t0:.0f} s", flush=True)

    # ---- composites: two-way physics shot from pass seeds; the backward half runs until it enters A's core
    # (beta (U - U_A) < 2 within A's basin) or N/2 steps; a pin bridge from A to that state completes the path
    # (the bridge is the trainer's OU-pin backward kernel, k/(k+1) sigma^2 dt); the forward half runs to T.  The
    # seed's time label t_s is uniform on [T/4, 3T/4].  Pieces that never reach A's core are dropped (counted).
    acc = dict(lx=[], lc=[], touched=[])
    dropped = 0
    UA = G.energy(A[None])[0]
    tau = np.arange(N + 1)
    for c in range(0, n_full, chunk):
        m = min(chunk, n_full - c)
        rng = rng_for("comp", toy, c)
        x0 = disc_seeds(cfg["pass_"], m, rng)
        ks = int(rng.integers(N // 4, 3 * N // 4 + 1))          # one seed time per chunk (the assembly is per chunk)
        Lb_max = min(ks - 1, N // 2)
        Xb = P.roll(x0, np.zeros(m, np.int64), Lb_max, variant=None, rng=rng)        # physics backward half
        Ub = G.energy(Xb.reshape(-1, 2)).reshape(m, Lb_max + 1)
        inA = G.inA[np.clip(np.rint((Xb[..., 0] - G.xs[0]) / G.h).astype(int), 0, G.nx - 1),
                    np.clip(np.rint((Xb[..., 1] - G.ys[0]) / G.h).astype(int), 0, G.ny - 1)]
        core = inA & (G.beta * (Ub - UA) < 2.0)
        core[:, 0] = False
        hit = core.any(1)
        dropped += int((~hit).sum())
        Xb, x0 = Xb[hit], x0[hit]
        mh = Xb.shape[0]
        if mh == 0:
            continue
        Lb = core[hit].argmax(1)                                  # first step in A's core
        ka = ks - Lb                                              # composite step of a'
        Xf = P.roll(x0, np.full(mh, ks, np.int64), N - ks, variant=None, rng=rng)    # forward half, steps ks..N
        # pin bridge from A (step 0) to a' (step ka), sampled backward from a' with the OU pin and k/(k+1) width
        Y = np.zeros((mh, N + 1, 2))
        Y[np.arange(mh), ka] = Xb[np.arange(mh), Lb]
        y = Xb[np.arange(mh), Lb].copy()
        for k in range(int(ka.max()) - 1, 0, -1):
            act = k < ka
            if not act.any():
                continue
            t1 = (k + 1) * dt
            yk1 = y[act]
            y_new = yk1 + G.pin(yk1, t1) * dt + math.sqrt(k / (k + 1) * G.sig2 * dt) * rng.standard_normal(yk1.shape)
            y[act] = y_new
            Y[act, k] = y_new
        Y[:, 0] = A
        # composite step tau: bridge for tau <= ka, reversed backward half Xb[ks - tau] for ka < tau <= ks,
        # forward half Xf[tau - ks] after
        ib = np.clip(ks - tau, 0, Lb_max); jf = np.clip(tau - ks, 0, N - ks)
        path = np.where((tau[None] <= ka[:, None])[..., None], Y,
                        np.where((tau <= ks)[None, :, None], Xb[:, ib], Xf[:, jf]))
        sc, touched, _ = full_scores(path, with_delta=False)
        acc["lx"].append(sc["exact"]["route"] ** 2); acc["lc"].append(sc[kill]["route"] ** 2)
        acc["touched"].append(touched)
        print(f"  0c {toy} composites: {c + m}/{n_full} seeds, {dropped} dropped; {time.perf_counter() - t0:.0f} s", flush=True)
    a = {k: np.concatenate(v) for k, v in acc.items()}
    fin = np.isfinite(a["lx"]) & np.isfinite(a["lc"])
    res["full"]["composite"] = dict(route=stats(a["lc"][fin], a["lx"][fin], N, a["touched"][fin]), dropped=dropped,
                                    seeds=n_full, nonfinite=int((~fin).sum()),
                                    note="calls per composite counted as N (bridge pin calls + both halves)")
    res["lookups_out_of_box"] = P.count.get("out", 0); res["lookups"] = P.count.get("n", 0)
    res["wall_s"] = time.perf_counter() - t0
    print(json.dumps({k: v for k, v in res.items() if k != "grid"}, indent=1))
    if out:
        with open(out, "w") as f:
            json.dump(res, f, indent=1)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["0b", "0c"])
    ap.add_argument("--toy", default="H")
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--n_seg", type=int, default=20000)
    ap.add_argument("--chunk", type=int, default=5000)
    ap.add_argument("--dt", type=float, default=None)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.what == "0b":
        tag = f"_dt{a.dt:g}" if a.dt else ""
        run_0b(a.toy, a.n, a.chunk, dt=a.dt, out=f"{OUT}/0b_{a.toy}{tag}.json")
    else:
        run_0c(a.toy, a.n, a.n_seg, a.chunk, out=f"{OUT}/0c_{a.toy}.json")
