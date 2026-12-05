"""Segment memo Stage 0d: the exponential (geometric) random horizon on the 1D double well.  No training.

Adapted from the verifier's OU check (SCRATCH/nsde_design_dec04/verify_math/check_ou.py, V4, 'move_first'): the
Euler-Maruyama chain on a node grid (dense Gaussian kernel per row, renormalised: reflecting at the box), a stop
after each move with probability rho = gamma dt (physics: horizon S >= 1 step, mean dt / rho).  The minimum-bias
process with stop law pi:
    p_gamma(y) = sum_{n>=1} rho (1 - rho)^(n-1) P^n(A, y),   g = pi / p_gamma,
    h = P (rho g) + (1 - rho) P h,   v = rho g + (1 - rho) h,
    move kernel Q(x, y) = P(x, y) v(y) / h(x),   stop probability after arriving at y: rho g(y) / v(y).
Path KL = KL of the moves + KL of the stop decisions, both summed over the occupation of the biased chain; their
total equals KL(pi || p_gamma).  Compared with the fixed horizon N = mean physical horizon / dt on the same kernel:
KL(pi || P^N(A, .)).

System: U = (x^2 - 1)^2 + 0.25 x, beta = 5 (the 1D toys' well, barrier 6.3 kT above A), A = the deeper minimum.
Readouts: KL_pi_pgamma, the share of the path KL spent on stop decisions, the stop-probability ratio at A, the
expected horizon under the biased chain against physics, the stop law's mass in the barrier region (|x - x_s| < 0.3),
and the share of the move KL spent in the barrier region.
"""
import json
import math

import numpy as np
import scipy.optimize as so

beta, tilt = 5.0, 0.25
s2 = 2.0 / beta


def U(x):
    return (x ** 2 - 1) ** 2 + tilt * x


def b(x):
    return -(4 * x * (x ** 2 - 1) + tilt)


def kernel(x, dt):
    P = np.exp(-(x[None, :] - (x + b(x) * dt)[:, None]) ** 2 / (2 * s2 * dt))
    return P / P.sum(1, keepdims=True)


def run(gamma, dt, x):
    M = x.size
    P = kernel(x, dt)
    pi = np.exp(-beta * (U(x) - U(x).min())); pi /= pi.sum()
    A = so.minimize_scalar(U, bounds=(-1.5, -0.5), method="bounded").x
    xs = so.minimize_scalar(lambda z: -U(z), bounds=(-0.5, 0.5), method="bounded").x
    iA = int(np.argmin(np.abs(x - A)))
    rho = gamma * dt
    I = np.eye(M)
    Gm = np.linalg.inv(I - (1 - rho) * P)
    pg = rho * (P @ Gm)[iA]
    g = pi / pg
    h = np.linalg.solve(I - (1 - rho) * P, P @ (rho * g))
    v = rho * g + (1 - rho) * h
    Q = P * v[None, :] / h[:, None]
    stop = rho * g / v
    Ccont = Q * (1 - stop)[None, :]
    occ = np.linalg.solve((I - Ccont).T, I[iA])
    with np.errstate(divide="ignore", invalid="ignore"):
        klm = np.where(Q > 0, Q * np.log(Q / P), 0.0).sum(1)
    kl_move_x = occ * klm
    arr = occ @ Q
    kl_stop = float(arr @ (stop * np.log(stop / rho) + (1 - stop) * np.log((1 - stop) / (1 - rho))))
    kl_move = float(kl_move_x.sum())
    stop_law = arr * stop
    bar = np.abs(x - xs) < 0.3
    # fixed horizon on the same kernel at the physical mean horizon
    N = int(round(1.0 / rho))
    pN = np.linalg.matrix_power(P, N)[iA]
    return dict(gamma=gamma, dt=dt, M=M, A=float(x[iA]), x_saddle=float(xs),
                KL_pi_pgamma=float(np.sum(pi * np.log(pi / pg))), KL_path=kl_move + kl_stop, KL_move=kl_move,
                KL_stop=kl_stop, stop_share=kl_stop / (kl_move + kl_stop),
                stop_ratio_at_A=float(stop[iA] / rho), meanH_Q=float(occ.sum() * dt), meanH_phys=float(dt / rho),
                stop_law_mass_barrier=float(stop_law[bar].sum()), pi_mass_barrier=float(pi[bar].sum()),
                stop_law_minus_pi_L1=float(np.abs(stop_law - pi).sum()),
                move_KL_share_barrier=float(kl_move_x[bar].sum() / kl_move),
                fixed_T=N * dt, KL_fixed_T=float(np.sum(pi * np.log(pi / pN))))


if __name__ == "__main__":
    out = []
    for dt, M in ((0.004, 741), (0.002, 1481)):
        x = np.linspace(-1.9, 1.8, M)
        for gamma in (0.5, 0.2):
            r = run(gamma, dt, x)
            out.append(r)
            print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    with open("C:/Users/mikem/Projects/mxt_gfn/gfn_diffusion/energy_sampling/SCRATCH/nsde_toys/stage0/0d.json", "w") as f:
        json.dump(out, f, indent=1)
