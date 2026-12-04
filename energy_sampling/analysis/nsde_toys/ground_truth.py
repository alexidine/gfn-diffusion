"""Grid ground truth for the start-conditioned half-bridge toy (design note
docs/design/neural_sde_enhanced_sampling.md, section 3.19, rungs O1 and O2).

System: asymmetric double well U = (x^2 - 1)^2 + 0.25 x, beta = 5, start A = the deeper minimum
(--start shallow: the shallower one; --A: any point), horizon T.  B is always x > x_saddle (the right basin).
Physics: dX = b dt + sigma dW with b = -U', sigma^2 = 2 / beta.

Discretisation: square-root approximation (SqRA) generator on a node grid that contains A, with
reflecting walls where beta * (U - U_min) is about 30.  The symmetrised generator is tridiagonal, so
exact propagation exp(tL) comes from one tridiagonal eigendecomposition.  The grid is anchored on A (A is a
node), so each start has its own grid and its own eigendecomposition: --starts loops over the starts.

For each endpoint exponent a = c / (1 + c) (a = 1 is c = infinity) the target is the h-transform of
physics with terminal weight g_a = (pi / p_T(.|A))^a:
    h_a(x, t) = E_phys[g_a(X_T) | X_t = x],   u*_a = sigma^2 d/dx log h_a,
whose endpoint is rho_a ~ pi^a p_T^(1-a) and whose bridges are physical.  The helper's target is the
physical reversal rev*(x, t) = -b + sigma^2 d/dx log p_t(x|A) = b + sigma^2 d/dx log(p_t / pi).

Tables are on the trainer's time grid t_k = k dt, k = 0..N, so the trainer interpolates in x only.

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

BETA = 5.0
TILT = 0.25
SIG2 = 2.0 / BETA


def U(x):
    return (x ** 2 - 1) ** 2 + TILT * x


def b(x):
    return -(4 * x * (x ** 2 - 1) + TILT)


def start_of(kind):
    """The deeper ('deep') or the shallower ('shallow') minimum."""
    bracket = (-1.5, -1.0, -0.5) if kind == "deep" else (0.5, 1.0, 1.5)
    return so.minimize_scalar(U, bracket=bracket).x


def solve(A, T, dt, h, lo, hi, a_list):
    """Exact tables and scalars for start A on a node grid anchored on A.  Returns (arrays, scalars)."""
    xs_saddle = so.minimize_scalar(lambda x: -U(x), bracket=(-0.5, 0.0, 0.5)).x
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
               beta=BETA, tilt=TILT)
    scal = dict(A=A, x_saddle=xs_saddle, piB=float(pi[inB].sum()), pTB=float(pT[inB].sum()),
                pT_mass=float(pT.sum()), min_pT=float(pT.min()), lambda_2=float(np.sort(lam)[-2]))
    g = pi / pT                          # = 1 / r_T
    scal["KL_pi_pT"] = float(np.sum(pi * np.log(g)))

    # physical reversal rev*(x, t) = b + sigma^2 d/dx log r_t ; masked where r_t is roundoff
    logr = np.full((N + 1, M), np.nan)
    for k in range(1, N + 1):
        r = r_at(tgrid[k])
        ok = r > 1e-8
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
    return out, scal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=float, default=2.0)
    ap.add_argument("--dt", type=float, default=2e-3)
    ap.add_argument("--h", type=float, default=2.5e-3)
    ap.add_argument("--lo", type=float, default=-1.9)
    ap.add_argument("--hi", type=float, default=1.8)
    ap.add_argument("--a_list", type=str, default="0.5,1.0")
    ap.add_argument("--start", choices=["deep", "shallow"], default="deep",
                    help="start A at the deeper (left) or the shallower (right) minimum")
    ap.add_argument("--A", type=float, default=None, help="start at this x instead of a minimum (overrides --start)")
    ap.add_argument("--starts", type=str, default="",
                    help="comma list of starts: one npz per start, <out stem>_A<+0.3000>.npz (overrides --A, --start)")
    ap.add_argument("--lean", type=int, default=0, help="1: do not save logr and logH_* (the trainer does not read them)")
    ap.add_argument("--out", type=str,
                    default="C:/Users/mikem/Projects/mxt_gfn/gfn_diffusion/energy_sampling/SCRATCH/nsde_toys/out/gt_adw_b5_T2.npz")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    a_list = [float(s) for s in args.a_list.split(",")]

    if args.starts:
        jobs = [(float(s), args.out.replace(".npz", f"_A{float(s):+.4f}.npz")) for s in args.starts.split(",")]
    elif args.A is not None:
        jobs = [(args.A, args.out)]
    else:
        jobs = [(start_of(args.start), args.out)]
    for A, path in jobs:
        out, scal = solve(A, args.T, args.dt, args.h, args.lo, args.hi, a_list)
        if args.lean:
            out = {k: v for k, v in out.items() if not k.startswith(("logr", "logH_"))}
        np.savez_compressed(path, **out)
        with open(path.replace(".npz", ".json"), "w") as f:
            json.dump(scal, f, indent=1)
        print(path)
        print(json.dumps(scal, indent=1), flush=True)


if __name__ == "__main__":
    main()
