"""Part C, step 2: basins, widths and internal structure of each energy-scan slice (out/partC_scans.pt), and the
slice densities for the spline fits (fit_jobs.py).

Each slice's energy E(x) (kJ/mol) is interpolated linearly onto a uniform 20,000-point grid (step 1e-4; the scan is at
1e-4 wherever E is within 20 kT of the slice minimum, 5e-4 elsewhere; circular rows wrap), and the target slice
density is p(x) = exp(-(E - E_min) / kT), kT = 2.5 kJ/mol, normalised on [-1, 1]; set to 0 where (E - E_min) / kT > 60.
For the last row in the flow's order (row 11) this is exactly the flow's conditional p(x_11 | x_<11); for the other
rows it is the conditional on ALL other rows, which is at least as sharp as the flow's p(x_j | x_<j) at a typical
point (later rows not marginalised out), so it overstates the need on those rows if anything.

    python partC_analyze.py    # -> out/partC_slices.jsonl, out/partC_dens.pt
"""
import json
import math
import os

import numpy as np
import torch

from common import HERE
from basins import basins, summary

G = 20000
DX = 2.0 / G
XG = -1 + DX * (np.arange(G) + 0.5)


def main():
    S = torch.load(os.path.join(HERE, 'out', 'partC_scans.pt'), weights_only=False)
    T = S['T']
    circ = S['circular']
    items = []
    out = os.path.join(HERE, 'out', 'partC_slices.jsonl')
    open(out, 'w').close()
    for A in S['anchors']:
        for j, sc in A['scans'].items():
            x, E = np.asarray(sc['x'], np.float64), np.asarray(sc['E'], np.float64)
            if circ[j]:
                Eg = np.interp(XG, x, E, period=2.0)
            else:
                Eg = np.interp(XG, x, E)
            u = (Eg - Eg.min()) / T
            p = np.where(u > 60, 0.0, np.exp(-u))
            p = p / (p.sum() * DX)
            bs = basins(p, DX, circ[j], sub_prom=0.05)
            s = summary(bs)
            # where is the anchor's own value, and which basin holds it
            xa = float(A['latent'][j])
            own = None
            for b in bs:
                lo, hi = -1 + DX * b['lo'], -1 + DX * b['hi']
                if not circ[j] and lo <= xa < hi:
                    own = b
            edge = float(p[:100].sum() * DX + p[-100:].sum() * DX) if not circ[j] else 0.0
            # local resolution: scan points per narrowest sigma
            pts_per_sig = None if s['sig_min'] is None else s['sig_min'] / 1e-4
            rec = dict(anchor=A['prior_row'], anchor_energy=A['energy'], row=j, circular=bool(circ[j]), **s,
                       E_min=float(E.min()), E_anchor=float(A['energy']), anchor_x=xa,
                       anchor_basin_mass=None if own is None else own['mass'], wall_mass_0p01=edge,
                       scan_pts_per_sig_min=pts_per_sig,
                       basins=[{k: b[k] for k in ('centre', 'sigma', 'mass', 'sub_peaks')} for b in bs])
            with open(out, 'a') as f:
                f.write(json.dumps(rec) + '\n')
            items.append(dict(id=f'mipcas_scan|a{A["prior_row"]}|row{j}', set='mipcas_scan', row=j,
                              what='slice', anchor=A['prior_row'], p=torch.tensor(p, dtype=torch.float32),
                              circular=bool(circ[j]), n_basins=s['n_basins'], sig_min=s['sig_min']))
            print(A['prior_row'], j, s, f'Emin-Eanchor {E.min() - A["energy"]:.2f}', flush=True)
    torch.save(dict(dx=DX, items=items), os.path.join(HERE, 'out', 'partC_dens.pt'))


if __name__ == '__main__':
    main()
