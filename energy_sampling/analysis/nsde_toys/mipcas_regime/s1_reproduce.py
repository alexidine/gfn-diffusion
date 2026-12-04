"""Step 1: do the stored MIPCAS physical minima reproduce on the current code path?  (scratch, 2026-12-03)

    CUDA_VISIBLE_DEVICES=-1 python s1_reproduce.py

Reads artifacts/hessian_search_2026-10-16/out/phys_coverage.pt (632 minima: x, H of E/kT on the 1 A enveloped
eLJ, E on the hard cutoff, all built 2026-10-17). On the current GFN + MXtalTools code:
  a. hard-cutoff E_phys at the stored x against stored E (criterion: max relative difference <= 1e-4);
  b. enveloped E_phys (the current trainer's route, lj_envelope 1.0 A) and its gradient there; Newton decrement
     0.5 g^T H^-1 g with the stored H (the stored polish stopped at 1e-4 nats);
  c. eLJ call rates at 3 threads: forward rows/s and forward+gradient rows/s.
Writes OUT/s1_reproduce.json and OUT/s1_reproduce.pt (enveloped E, gradients).
"""
import json
import os
import time

import numpy as np
import torch

torch.set_num_threads(3)
from mlib import ART, OUT, Phys, build_ef, get_mol_and_tsf, log  # noqa: E402

ph = torch.load(os.path.join(ART, 'phys_coverage.pt'), weights_only=False)
X, H, E0 = ph['x_minima'].double(), ph['H_minima'].double(), ph['E_minima'].double()
n = len(X)
mol, tsf = get_mol_and_tsf()
ef, kT, args = build_ef(tsf)
log(f'{n} stored minima; tsf {tsf:.10f}; kT {kT} (energy_config.temperature); energy_function {args.energy_function}; '
    f'analyze_kwargs (config) {vars(args.energy_config.analyze_kwargs) if hasattr(args.energy_config.analyze_kwargs, "__dict__") else args.energy_config.analyze_kwargs}; '
    f'ef.analyze_kwargs {ef.analyze_kwargs}')

Ph = Phys(ef, kT, mol, envelope=None, chunk=256)
Pe = Phys(ef, kT, mol, envelope=1.0, chunk=256)

# timing on the first 256 rows
t0 = time.time(); _ = Ph.f(X[:256]); tf = time.time() - t0
t0 = time.time(); _ = Pe.fg(X[:256], wrap=False); tg = time.time() - t0
log(f'call rate at 3 threads: forward {256 / tf:.0f} rows/s, forward+grad {256 / tg:.0f} rows/s')

Eh = Ph.f(X) * kT
rel = (Eh - E0).abs() / E0.abs()
log(f'a. hard cutoff: |E_new - E_stored| / |E_stored| max {float(rel.max()):.2e}, p50 {float(rel.median()):.2e}; '
    f'abs max {float((Eh - E0).abs().max()):.3e} kJ/mol')
Fe, Ge = Pe.fg(X, wrap=False)
Ee = Fe * kT
dec = 0.5 * torch.einsum('ni,nij,nj->n', Ge, torch.linalg.inv(H), Ge)
gn = Ge.norm(dim=1)
log(f'b. enveloped E - hard E: p50 {float((Ee - Eh).median()):+.3f}, range {float((Ee - Eh).min()):+.3f}..{float((Ee - Eh).max()):+.3f} kJ/mol; '
    f'Newton decrement 0.5 g H^-1 g (nats): p50 {float(dec.median()):.2e}, p90 {float(dec.quantile(.9)):.2e}, max {float(dec.max()):.2e}; '
    f'share > 1e-3: {float((dec > 1e-3).double().mean()):.3f}')
ev = torch.linalg.eigvalsh(H)
res = dict(n=n, tsf=tsf, kT_kJ_per_mol=kT, energy_function=args.energy_function,
           rate_forward_rows_per_s=256 / tf, rate_fg_rows_per_s=256 / tg,
           hard_rel_max=float(rel.max()), hard_rel_p50=float(rel.median()), hard_abs_max=float((Eh - E0).abs().max()),
           env_minus_hard_p50=float((Ee - Eh).median()), env_minus_hard_min=float((Ee - Eh).min()),
           env_minus_hard_max=float((Ee - Eh).max()),
           newton_dec_p50=float(dec.median()), newton_dec_p90=float(dec.quantile(.9)), newton_dec_max=float(dec.max()),
           newton_dec_share_gt_1e3=float((dec > 1e-3).double().mean()),
           H_min_eig_min=float(ev[:, 0].min()), H_min_eig_p50=float(ev[:, 0].median()),
           criterion_a='max relative |E_new - E_stored|/|E_stored| <= 1e-4',
           pass_a=bool(rel.max() <= 1e-4))
json.dump(res, open(os.path.join(OUT, 's1_reproduce.json'), 'w'), indent=1)
torch.save(dict(E_env=Ee, E_hard=Eh, G_env=Ge, dec=dec), os.path.join(OUT, 's1_reproduce.pt'))
log('saved', json.dumps(res))
