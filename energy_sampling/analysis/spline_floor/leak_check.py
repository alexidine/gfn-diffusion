"""The height floor's mass leak, from the NF's own start against the best start. For a few toy rows: one spline fitted
from the uniform layout only (the NF's zero-initialised spline; Adam then LBFGS, a stand-in for local descent in
training) and from the best of the 13 starts (spline1d.standard_inits); for each, KL(p||q), the number of bins sitting
at the height floor (height < 2 h_min) and their total mass, against the prediction bins x h_min.

    CUDA_VISIBLE_DEVICES=-1 python analysis/spline_floor/leak_check.py analysis/spline_floor/out/leak_check.jsonl
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', 'toy_ladder')))
sys.path.insert(0, HERE)
from target import MixtureTarget  # noqa: E402
from spline1d import fit, standard_inits, bin_layout  # noqa: E402
from toy_floor import PROBLEMS, row_density  # noqa: E402

torch.set_default_dtype(torch.float64)


def main(out):
    torch.set_num_threads(2)
    G = 8192
    dx = 2.0 / G
    xg = -1 + dx * (torch.arange(G) + 0.5)
    c = torch.zeros(1, 0)
    for prob, j in (('UBase', 0), ('UBase', 1), ('UBase', 2), ('UBase', 3)):
        t = MixtureTarget(**PROBLEMS[prob], seed=0)
        xs, _ = t.sample(c.expand(3, 0), gen=torch.Generator().manual_seed(123))   # toy_floor's conditioning points
        p, w_eff, _, _ = row_density(t, c, j, None if j == 0 else xs[0], xg)
        circ = bool(t.circ[j])
        for K in (16, 32, 64):
            for hm in (1e-3, 1e-7):
                inits = standard_inits(xg, p, dx, K, hm, circ)
                for start, sel in (('uniform', inits[:1]), ('best', inits)):
                    r = fit(xg, p, dx, K, circ, hm, 2.0, sel, n_polish=3)
                    _, hb = bin_layout(r['theta'], K, hm)
                    fl = hb < 2 * hm
                    rec = dict(problem=prob, row=j, kind='c' if circ else 'b', n_modes=int((w_eff > 1e-3).sum()),
                               bins=K, h_min=hm, start=start, kl=r['kl'], n_floor_bins=int(fl.sum()),
                               floor_mass=float(hb[fl].sum()), predicted_leak=K * hm)
                    with open(out, 'a') as f:
                        f.write(json.dumps(rec) + '\n')
                    print(rec, flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
