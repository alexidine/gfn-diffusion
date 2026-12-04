"""Consistency check of half_bridge_1d.py's start threading (rung O2), CPU, about a minute.

Start-conditioned networks f(x, t, A) are compared with single-start wrappers f_A(x, t) = f(x, t, A) run through the
fixed-law code path, on the same random draws:
  1. one start: forward paths, noised data paths, D, K and one helper-refit loss, cond path against fixed path;
  2. a batch mixing the deep and shallow minima and A = +0.3 (U''(A) < 0; its grid from ground_truth.py --A 0.3 in
     out/o2_gt/, skipped if absent): K and D of each path against the fixed-law Run of its own start's grid.
Success: every difference is at roundoff, max |diff| <= 1e-6 x max(1, max |value|): the networks run in float32, and
a different batch shape moves their output in the last float32 bits (the control row measures that with the cond path
alone).  Where the arithmetic is the same the results are bit-equal.  The networks get random output layers so that
every term is non-zero; the last row must differ (paths scored at the wrong start).
Usage: python o2_consistency.py [--pin ou]
"""
import argparse
import os
import sys
from types import SimpleNamespace

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import half_bridge_1d as hb  # noqa: E402

OUT = os.path.normpath(os.path.join(HERE, "..", "..", "SCRATCH", "nsde_toys", "out"))


def randomise(net, seed):
    g = torch.Generator().manual_seed(seed)
    last = [m for m in net.modules() if isinstance(m, torch.nn.Linear)][-1]
    with torch.no_grad():
        last.weight.copy_(0.3 * torch.randn(last.weight.shape, generator=g))
        last.bias.copy_(0.1 * torch.randn(last.bias.shape, generator=g))
    return net


class Fixed(torch.nn.Module):
    """f_A(x, t) = f(x, t, A): a start-conditioned net seen by the fixed-law code path."""

    def __init__(self, net, A):
        super().__init__()
        self.net, self.A = net, A

    def forward(self, x, t):
        return self.net(x, t, torch.full_like(x, self.A))


def mx(a, b):
    """(max |a - b|, max |a|)"""
    if isinstance(a, float):
        return abs(a - b), abs(a)
    a, b = a.detach(), b.detach()
    return float((a - b).abs().max()), float(a.abs().max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin", default="ou", choices=["bb", "ou", "oulin"])
    ap.add_argument("--n", type=int, default=256)
    args = ap.parse_args()
    torch.set_num_threads(3)
    dev = torch.device("cpu")
    gA = hb.GT(f"{OUT}/gt_adw_b5_T2.npz", dev)
    gB = hb.GT(f"{OUT}/gt_adw_b5_T2_shallow.npz", dev)
    A1, A2 = gA.A, gB.A
    ns_fix = SimpleNamespace(pin=args.pin)
    ns_cnd = SimpleNamespace(pin=args.pin, start_law=f"list:{A1!r},{A2!r}")
    R1, R2, Rc = hb.Run(gA, ns_fix), hb.Run(gB, ns_fix), hb.Run(gA, ns_cnd)
    assert Rc.cond and not R1.cond
    torch.manual_seed(0)
    fwd = randomise(hb.Net(64, 3, gA.T, cond=1), 1)
    hel = randomise(hb.Net(64, 3, gA.T, cond=1), 2)
    n, N = args.n, Rc.N
    rows = []

    # 1. one start, cond path against fixed path, same draws
    f1, h1 = Fixed(fwd, A1), Fixed(hel, A1)
    torch.manual_seed(5)
    xf, bf = R1.sample_forward(lambda x, k: f1(x, torch.full_like(x, k * R1.dt)), n)
    torch.manual_seed(5)
    step_c, tab_c = hb.cond_drift(fwd, Rc)
    xc, bc = Rc.sample_forward(step_c, n, starts=torch.full((n,), A1))
    rows.append(("forward paths, one start", mx(xf, xc)))
    rows.append(("D (log P_F - log P_phys), one start", mx(R1.D(f1, xf, bf)[0], Rc.D(fwd, xc, bc)[0])))
    rows.append(("K (log P_phys - log pi~ - log P_B), one start", mx(R1.K(h1, xf, bf), Rc.K(hel, xc, bc))))
    torch.manual_seed(6)
    yf, _ = R1.sample_bridge(n, h1)
    torch.manual_seed(6)
    yc, _ = Rc.sample_bridge(n, hel, starts=torch.full((n,), A1))
    rows.append(("noised data paths (helper), one start", mx(yf, yc)))
    torch.manual_seed(7)
    yf, _ = R1.sample_bridge(n, None)
    torch.manual_seed(7)
    yc, _ = Rc.sample_bridge(n, None, starts=torch.full((n,), A1))
    rows.append(("noised data paths (Brownian bridge), one start", mx(yf, yc)))
    import copy
    hf, hc = copy.deepcopy(hel), copy.deepcopy(hel)
    of, oc = torch.optim.Adam(hf.parameters(), lr=1e-3), torch.optim.Adam(hc.parameters(), lr=1e-3)
    torch.manual_seed(8)
    lf = R1.fit_helper(Fixed(hf, A1), of, xf, 1, 512)
    torch.manual_seed(8)
    lc = Rc.fit_helper(hc, oc, xc, 1, 512)
    rows.append(("helper refit loss, one step, one start", mx(lf, lc)))
    rows.append(("helper after one refit step, max |param diff|",
                 max(mx(p, q) for p, q in zip(hf.parameters(), hc.parameters()))))
    rows.append(("helper error vs grid reversal, one start", mx(R1.helper_err(h1, xf)[0], Rc.helper_err(hel, xc)[0])))

    # 2. a batch mixing the starts against each start's own fixed-law Run; a third start off a minimum, where
    #    U''(A) < 0, when its grid exists (ground_truth.py --A 0.3 into out/o2_gt/)
    runs = [(A1, R1), (A2, R2)]
    p3 = f"{OUT}/o2_gt/gt_adw_b5_T2_A+0.3000.npz"
    if os.path.exists(p3):
        g3 = hb.GT(p3, dev)
        runs.append((g3.A, hb.Run(g3, ns_fix)))
    nn_ = n // len(runs)
    torch.manual_seed(9)
    starts = torch.cat([torch.full((nn_,), A) for A, _ in runs])
    xm, bm = Rc.sample_forward(step_c, nn_ * len(runs), starts=starts)
    Km, Dm = Rc.K(hel, xm, bm), Rc.D(fwd, xm, bm)[0]
    Ks, Ds = [], []
    for j, (A, Rj) in enumerate(runs):
        sl = slice(j * nn_, (j + 1) * nn_)
        Ks.append(Rj.K(Fixed(hel, A), xm[sl], bm[sl]))
        Ds.append(Rj.D(Fixed(fwd, A), xm[sl], bm[sl])[0])
    rows.append(("K, mixed batch vs each start's own Run", mx(Km, torch.cat(Ks))))
    rows.append(("D, mixed batch vs each start's own Run", mx(Dm, torch.cat(Ds))))
    rows.append(("control: D, cond path, mixed batch vs one-start batch", mx(Dm[:nn_], Rc.D(fwd, xm[:nn_], bm[:nn_])[0])))
    rows.append(("check: K of start-2 paths scored at start 1 (must differ)",
                 mx(Km[nn_:2 * nn_], R1.K(h1, xm[nn_:2 * nn_], bm[nn_:2 * nn_]))))

    print(f"pin = {args.pin}; {n} paths; starts {', '.join(f'{A:+.4f}' for A, _ in runs)}. "
          f"max |cond path - fixed path| (max |value|):")
    for name, (v, sc) in rows:
        print(f"  {name:60s} {v:.3e}  ({sc:.3e})")
    ok = all(v <= 1e-6 * max(1.0, sc) for name, (v, sc) in rows if not name.startswith("check")) and rows[-1][1][0] > 1.0
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
