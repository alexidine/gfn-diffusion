"""Basin counting on a 1-D grid density, shared by Part B (KDE of latent rows) and Part C (Boltzmann slices).

A BASIN is a density peak whose prominence is >= 25% of its own height (the saddle to any higher peak is at most 75%
of it: a barrier >= 0.29 nats) and whose catchment (split at the lowest point between neighbouring basins) holds >= 1%
of the mass. Its width sigma = FWHM / 2.355 (latent units; the fraction of the [-1, 1] interval is sigma / 2).
INTERNAL STRUCTURE of a basin: further local maxima inside its catchment with prominence >= `sub_prom` of their own
height (sub-peaks that are not basins by the 25% rule), counted per basin.
"""
import math

import numpy as np
from scipy.signal import find_peaks, peak_widths

BASIN_PROM = 0.25
MASS_MIN = 0.01


def basins(p, dx, circular, sub_prom=0.05, mass_min=MASS_MIN):
    """List of dicts (centre, sigma, mass, sub_peaks) for the basins of grid density p [G] on [-1, 1]."""
    a = np.asarray(p, dtype=np.float64)
    G = a.shape[0]
    shift = 0
    if circular:
        shift = int(np.argmin(a))
        a = np.roll(a, -shift)
    # pad bounded rows with zeros so a peak on the wall is found
    pad = 1
    ap = np.concatenate([[0.0], a, [0.0]]) if not circular else np.concatenate([[a[-1] * 0], a, [0.0]])
    pk, pr = find_peaks(ap, prominence=0)
    pk = pk - pad
    prom = pr['prominences']
    main = pk[prom >= BASIN_PROM * a[pk]]
    if len(main) == 0:
        return []
    main = np.sort(main)
    # catchment boundaries: argmin of a between consecutive main peaks
    bounds = [0]
    for l, r in zip(main[:-1], main[1:]):
        bounds.append(l + int(np.argmin(a[l:r + 1])))
    bounds.append(G)
    tot = a.sum()
    w = peak_widths(ap, main + pad, rel_height=0.5)[0]
    # a peak on a wall of a bounded row is a half-peak: its measured width is one-sided, so double it
    w = np.where((main == 0) | (main == G - 1), 2 * w, w) if not circular else w
    sub_all = pk[prom >= sub_prom * a[pk]]
    out = []
    for i, c in enumerate(main):
        lo, hi = bounds[i], bounds[i + 1]
        m = float(a[lo:hi].sum() / tot)
        n_sub = int(((sub_all >= lo) & (sub_all < hi)).sum()) - 1
        x = -1 + dx * (c + 0.5 + shift)
        if circular:
            x = (x + 1) % 2 - 1
        out.append(dict(centre=float(x), sigma=float(w[i] * dx / 2.355), mass=m, sub_peaks=max(n_sub, 0),
                        lo=int(lo), hi=int(hi)))
    return [b for b in out if b['mass'] >= mass_min]


def summary(bs):
    if not bs:
        return dict(n_basins=0, sig_min=None, sub_max=0, sub_total=0)
    return dict(n_basins=len(bs), sig_min=min(b['sigma'] for b in bs),
                sub_max=max(b['sub_peaks'] for b in bs), sub_total=int(sum(b['sub_peaks'] for b in bs)),
                mass_in_basins=float(sum(b['mass'] for b in bs)))
