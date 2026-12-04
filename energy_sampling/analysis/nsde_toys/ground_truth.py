"""Grid ground truth for the start-conditioned half-bridge toy (design note
docs/design/neural_sde_enhanced_sampling.md, section 3.19, rungs O1 and O2).

System: the tilted double-well family U(x) = h ((x/a)^2 - 1)^2 + eps x at inverse temperature beta (--well_h,
--well_a, --tilt, --beta).  The defaults (h, a, eps, beta) = (1, 1, 0.25, 5) give U = (x^2 - 1)^2 + 0.25 x at
beta = 5, the system of every grid made before the family existed.  Minima near -a (the deeper one for eps > 0) and
+a, barrier top near 0, all three found numerically (stationary_points); U'' = 8h/a^2 at the untilted minima and
-4h/a^2 at the untilted barrier top.  Start A = the deeper minimum (--start shallow: the shallower one; --A: any
point), horizon T.  B is always x > x_saddle (the right basin).  Physics: dX = b dt + sigma dW with b = -U',
sigma^2 = 2 / beta.  The npz stores the potential as beta, well_h, well_a, tilt (the json too); half_bridge_1d.py
reads it from there, and a grid without these keys (every grid made before the family) has the defaults.

Discretisation: square-root approximation (SqRA) generator on a node grid that contains A, with
reflecting walls where beta * (U - U_min) is about 30: at the default potential the fixed walls -1.9 and 1.8
(beta (U - U_min) = 33.0 and 28.6 there), so every earlier grid is reproduced; at any other potential the walls
sit where beta (U - U_min) = --wall_level (default 30) on each side, so they follow the wells as a and beta change.
--lo / --hi override either wall; an explicit --wall_level applies at the default potential too.  The symmetrised
generator is tridiagonal, so exact propagation exp(tL) comes from one tridiagonal eigendecomposition.  The grid is
anchored on A (A is a node), so each start has its own grid and its own eigendecomposition: --starts loops over the
starts.  Besides the targets, the json records the potential, both minima, beta dU (barrier top above the deep
minimum, in kT), U''(A), U''(barrier top), the next generator eigenvalue lambda_3 (in-well relaxation), the walls and
beta (U - U_min) there, and the node count M.

One family, two ways to raise the barrier: with a = sqrt(h) and eps = 0.25 / a at beta = 5, y = x / a turns the
process into dy = -(d/dy (y^2 - 1)^2 + 0.25 / h) dt + sqrt(2 / (5 h)) dW, i.e. the h = a = 1 well at beta' = 5 h,
eps' = 1.25 / beta' in coordinates stretched by a (barrier_ladder.py's climb and beta axes).

For each endpoint exponent a = c / (1 + c) (a = 1 is c = infinity) the target is the h-transform of
physics with terminal weight g_a = (pi / p_T(.|A))^a:
    h_a(x, t) = E_phys[g_a(X_T) | X_t = x],   u*_a = sigma^2 d/dx log h_a,
whose endpoint is rho_a ~ pi^a p_T^(1-a) and whose bridges are physical.  The helper's target is the
physical reversal rev*(x, t) = -b + sigma^2 d/dx log p_t(x|A) = b + sigma^2 d/dx log(p_t / pi).

Tables are on the trainer's time grid t_k = k dt, k = 0..N, so the trainer interpolates in x only.  rev* and logr are
NaN where the eigen-sum r_t = p_t / pi <= --logr_floor (default 1e-8, every grid before the barrier ladder); on a
high barrier (beta dU = 20 kT) the true r_t on the B side stays below 1e-8 until t = 2, which masks about 13% of
exact B-path points at 1e-8 and almost none at 1e-12, where the eigen-sum still matches uniformization (the ladder
grids use 1e-12; barrier_ladder.py).  The json records the floor used (logr_floor).

Several starts (rung O2's per-start scoring grids), one npz per start named <out stem>_A<+0.3000>.npz:
    python ground_truth.py --starts -0.6,0.3 --a_list 1.0 --lean 1 --out <dir>/gt_T2.npz
--a_list 1.0 keeps only the c = infinity tables; --lean 1 also drops logr and logH_* (not read by the trainer;
doc_figures.py reads them), about 25 MB per start instead of about 100 MB.
"""
import argparse
import json
import os

import numpy as np
import scipy.linalg as sla
import scipy.optimize as so

DEFAULT_POTENTIAL = dict(beta=5.0, well_h=1.0, well_a=1.0, tilt=0.25)   # npz / json keys
OLD_WALLS = (-1.9, 1.8)      # the walls of every grid before the family (default potential only)
WALL_LEVEL = 30.0            # beta (U - U_min) at the walls for any other potential
LOGR_FLOOR = 1e-8            # rev* and logr masked where r_t <= this (every grid before the barrier ladder)

BETA = 5.0
TILT = 0.25
WELL_H = 1.0
WELL_A = 1.0
SIG2 = 2.0 / BETA


def set_potential(beta=5.0, well_h=1.0, well_a=1.0, tilt=0.25):
    """Set the module's potential h ((x/a)^2 - 1)^2 + eps x and inverse temperature beta (keys as in the npz)."""
    global BETA, TILT, WELL_H, WELL_A, SIG2
    BETA, WELL_H, WELL_A, TILT = float(beta), float(well_h), float(well_a), float(tilt)
    SIG2 = 2.0 / BETA


def potential():
    return dict(beta=BETA, well_h=WELL_H, well_a=WELL_A, tilt=TILT)


def grid_potential(d):
    """The potential of a grid (an np.load result or a json dict); a missing key has its default."""
    keys = d.files if hasattr(d, "files") else d
    return {k: float(d[k]) if k in keys else v for k, v in DEFAULT_POTENTIAL.items()}


def U(x):
    return WELL_H * ((x / WELL_A) ** 2 - 1) ** 2 + TILT * x


def b(x):
    """-U'(x)."""
    return -(4 * WELL_H * (x / WELL_A) * ((x / WELL_A) ** 2 - 1) / WELL_A + TILT)


def d2U(x):
    """U''(x)."""
    return WELL_H * (12 * (x / WELL_A) ** 2 - 4) / WELL_A ** 2


def stationary_points():
    """(deep minimum, shallow minimum, barrier top) by Brent's method on brackets scaled by a (at a = 1 the brackets
    every earlier grid used, so the base values are reproduced bit for bit).  Checked against the sign changes of U'
    on a dense scan of [-3a, 3a]: exactly two minima and one maximum, each within one scan cell of its Brent point."""
    a = WELL_A
    lo = so.minimize_scalar(U, bracket=(-1.5 * a, -1.0 * a, -0.5 * a)).x
    hi = so.minimize_scalar(U, bracket=(0.5 * a, 1.0 * a, 1.5 * a)).x
    top = so.minimize_scalar(lambda x: -U(x), bracket=(-0.5 * a, 0.0 * a, 0.5 * a)).x
    xs = np.linspace(-3 * a, 3 * a, 60001)
    s = np.sign(-b(xs))
    i = np.nonzero(s[:-1] != s[1:])[0]
    roots, step = xs[i], xs[1] - xs[0]
    if len(roots) != 3 or not all(abs(r - p) <= 2 * step for r, p in zip(roots, (lo, top, hi))):
        raise ValueError(f"potential {potential()}: U' changes sign at {roots.tolist()}, Brent points "
                         f"{(lo, top, hi)}: not a double well with minima near -a, +a and a barrier near 0")
    if U(lo) > U(hi):
        raise ValueError(f"potential {potential()}: the left minimum is the shallower one (tilt <= 0); B = the right "
                         f"basin assumes the start's deep basin is on the left")
    return lo, hi, top


def start_of(kind):
    """The deeper ('deep') or the shallower ('shallow') minimum."""
    lo, hi, _ = stationary_points()
    return lo if kind == "deep" else hi


def walls(level):
    """Wall positions left of the deep minimum and right of the shallow minimum where beta (U - U_min) = level."""
    lo, hi, _ = stationary_points()
    umin = min(U(lo), U(hi))

    def f(x):
        return BETA * (U(x) - umin) - level
    xl, xr = lo - WELL_A, hi + WELL_A
    for _ in range(60):          # U grows as x^4 (h > 0), so f > 0 a few a out; the cap ends a bad potential
        if f(xl) > 0 and f(xr) > 0:
            break
        xl, xr = (xl - WELL_A if f(xl) <= 0 else xl), (xr + WELL_A if f(xr) <= 0 else xr)
    else:
        raise ValueError(f"potential {potential()}: beta (U - U_min) never reaches {level} within 60 a of the minima")
    return so.brentq(f, xl, lo, xtol=1e-14), so.brentq(f, hi, xr, xtol=1e-14)


def solve(A, T, dt, h, lo, hi, a_list, logr_floor=LOGR_FLOOR):
    """Exact tables and scalars for start A on a node grid anchored on A.  Returns (arrays, scalars).  rev* and logr
    are masked (NaN) where the eigen-sum r_t <= logr_floor."""
    x_deep, x_shallow, xs_saddle = stationary_points()
    if not lo < A < hi:
        raise ValueError(f"start {A} lies outside the walls [{lo}, {hi}]")
    n_lo = int(np.floor((A - lo) / h))
    n_hi = int(np.floor((hi - A) / h))
    x = A + h * np.arange(-n_lo, n_hi + 1)
    iA = n_lo
    M = x.size

    Ux = U(x)
    pi = np.exp(-BETA * (Ux - Ux.min()))
    pi /= pi.sum()  # node masses

    # SqRA: rate i -> i+-1 = c exp(-beta (U_j - U_i) / 2), c = 1 / (beta h^2); symmetrised off-diagonal = c.
    c = 1.0 / (BETA * h * h)
    dUx = np.diff(Ux)
    up = c * np.exp(-BETA * dUx / 2)    # i -> i+1
    dn = c * np.exp(+BETA * dUx / 2)    # i+1 -> i
    diag = np.zeros(M)
    diag[:-1] -= up
    diag[1:] -= dn
    lam, V = sla.eigh_tridiagonal(diag, np.full(M - 1, c))
    sq = np.sqrt(pi)
    phi = V / sq[:, None]               # pi-orthonormal eigenfunctions, phi[i, n]

    N = int(round(T / dt))
    tgrid = dt * np.arange(N + 1)

    # r_t(j) = P_t(A -> j) / pi_j = sum_n phi_n(A) phi_n(j) exp(lam_n t)
    def r_at(t):
        return phi @ (phi[iA] * np.exp(lam * t))

    rT = r_at(T)
    pT = rT * pi                         # node masses of p_T(.|A)
    inB = x > xs_saddle
    out = dict(x=x, pi=pi, pT=pT, A=A, x_saddle=xs_saddle, tgrid=tgrid, h=h, T=T, dt=dt,
               beta=BETA, tilt=TILT, well_h=WELL_H, well_a=WELL_A)
    scal = dict(A=A, x_saddle=xs_saddle, piB=float(pi[inB].sum()), pTB=float(pT[inB].sum()),
                pT_mass=float(pT.sum()), min_pT=float(pT.min()), lambda_2=float(np.sort(lam)[-2]))
    g = pi / pT                          # = 1 / r_T
    scal["KL_pi_pT"] = float(np.sum(pi * np.log(g)))

    # physical reversal rev*(x, t) = b + sigma^2 d/dx log r_t ; masked where r_t is at or below logr_floor
    logr = np.full((N + 1, M), np.nan)
    for k in range(1, N + 1):
        r = r_at(tgrid[k])
        ok = r > logr_floor
        logr[k, ok] = np.log(r[ok])
    rev = b(x)[None, :] + SIG2 * np.gradient(logr, h, axis=1)
    out["rev_star"] = rev
    out["logr"] = logr

    for a in a_list:
        ga = g ** a
        coef = (sq[:, None] * V).T @ ga                    # <phi_n, g_a>_pi
        logH = np.empty((N + 1, M))
        for k in range(N + 1):
            Hk = phi @ (coef * np.exp(lam * (T - tgrid[k])))
            logH[k] = np.log(np.maximum(Hk, 1e-300))
        ustar = SIG2 * np.gradient(logH, h, axis=1)
        tag = f"a{a:g}"
        out[f"ustar_{tag}"] = ustar
        out[f"logH_{tag}"] = logH
        rho = pi ** a * pT ** (1 - a)
        Z = rho.sum()
        rho /= Z
        scal[f"{tag}_h_A0"] = float(np.exp(logH[0, iA]))          # = sum pi^a pT^(1-a) = Z (1 when a = 1)
        scal[f"{tag}_Z"] = float(Z)
        scal[f"{tag}_rhoB"] = float(rho[inB].sum())
        scal[f"{tag}_KL_rho_pT"] = float(np.sum(rho * np.log(rho / pT)))   # min bias cost for this target
        # marginal of the target at time t: q_t(j) = P_t(A->j) H(j,t) / H(A,0); its mass must be 1
        masses = []
        for k in [N // 10, N // 2, N]:
            qt = r_at(tgrid[k]) * pi * np.exp(logH[k]) / np.exp(logH[0, iA])
            masses.append(float(qt.sum()))
        scal[f"{tag}_marginal_mass_checks"] = masses
        out[f"rho_{tag}"] = rho
    # the potential, its stationary points and barrier, the walls, and the next relaxation rate (lambda_2 above is the
    # largest nonzero eigenvalue of the generator, the barrier-crossing one; lambda_3 the next, in-well relaxation)
    umin = min(U(x_deep), U(x_shallow))
    scal.update(potential(), x_min_deep=float(x_deep), x_min_shallow=float(x_shallow),
                beta_dU=float(BETA * (U(xs_saddle) - U(x_deep))), U2_A=float(d2U(A)), U2_saddle=float(d2U(xs_saddle)),
                lambda_3=float(np.sort(lam)[-3]), wall_lo=float(x[0]), wall_hi=float(x[-1]),
                wall_level_lo=float(BETA * (U(x[0]) - umin)), wall_level_hi=float(BETA * (U(x[-1]) - umin)), M=int(M),
                logr_floor=float(logr_floor))
    return out, scal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=float, default=2.0)
    ap.add_argument("--dt", type=float, default=2e-3)
    ap.add_argument("--h", type=float, default=2.5e-3)
    ap.add_argument("--lo", type=float, default=None, help="left wall (default: see the module docstring)")
    ap.add_argument("--hi", type=float, default=None, help="right wall (default: see the module docstring)")
    ap.add_argument("--wall_level", type=float, default=None,
                    help=f"walls where beta (U - U_min) = this (default {WALL_LEVEL:g}; fixed walls -1.9, 1.8 at the "
                         f"default potential unless given)")
    ap.add_argument("--beta", type=float, default=DEFAULT_POTENTIAL["beta"], help="inverse temperature")
    ap.add_argument("--well_h", type=float, default=DEFAULT_POTENTIAL["well_h"], help="h in h ((x/a)^2 - 1)^2 + eps x")
    ap.add_argument("--well_a", type=float, default=DEFAULT_POTENTIAL["well_a"], help="a (minima near -a, +a)")
    ap.add_argument("--tilt", type=float, default=DEFAULT_POTENTIAL["tilt"], help="eps (> 0: the left minimum is deeper)")
    ap.add_argument("--a_list", type=str, default="0.5,1.0")
    ap.add_argument("--start", choices=["deep", "shallow"], default="deep",
                    help="start A at the deeper (left) or the shallower (right) minimum")
    ap.add_argument("--A", type=float, default=None, help="start at this x instead of a minimum (overrides --start)")
    ap.add_argument("--starts", type=str, default="",
                    help="comma list of starts: one npz per start, <out stem>_A<+0.3000>.npz (overrides --A, --start)")
    ap.add_argument("--logr_floor", type=float, default=LOGR_FLOOR,
                    help=f"mask rev* and logr where r_t <= this (default {LOGR_FLOOR:g}; the barrier ladder uses 1e-12)")
    ap.add_argument("--lean", type=int, default=0, help="1: do not save logr and logH_* (the trainer does not read them)")
    ap.add_argument("--out", type=str,
                    default="C:/Users/mikem/Projects/mxt_gfn/gfn_diffusion/energy_sampling/SCRATCH/nsde_toys/out/gt_adw_b5_T2.npz")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    a_list = [float(s) for s in args.a_list.split(",")]
    set_potential(args.beta, args.well_h, args.well_a, args.tilt)
    if args.wall_level is None and potential() == DEFAULT_POTENTIAL:
        lo, hi = OLD_WALLS
    else:
        lo, hi = walls(WALL_LEVEL if args.wall_level is None else args.wall_level)
    lo = lo if args.lo is None else args.lo
    hi = hi if args.hi is None else args.hi

    if args.starts:
        jobs = [(float(s), args.out.replace(".npz", f"_A{float(s):+.4f}.npz")) for s in args.starts.split(",")]
    elif args.A is not None:
        jobs = [(args.A, args.out)]
    else:
        jobs = [(start_of(args.start), args.out)]
    for A, path in jobs:
        out, scal = solve(A, args.T, args.dt, args.h, lo, hi, a_list, args.logr_floor)
        if args.lean:
            out = {k: v for k, v in out.items() if not k.startswith(("logr", "logH_"))}
        np.savez_compressed(path, **out)
        with open(path.replace(".npz", ".json"), "w") as f:
            json.dump(scal, f, indent=1)
        print(path)
        print(json.dumps(scal, indent=1), flush=True)


if __name__ == "__main__":
    main()
