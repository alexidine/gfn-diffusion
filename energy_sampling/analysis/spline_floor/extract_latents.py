"""Latent rows of a pre-noised crystal prior, as the NF policy sees them (read-only on the prior file).

train.py::Modeller._batch_latents (crystal_coordinates 'latent') -> batch.latent_params(gauge_fix_free_axes=True);
the row kinds (models/gfn.py::get_periodic_dimensions with periodic centroid axes from
models/aunit_periodicity.py::sg_periodic_centroid_axes and dead rows from models/dead_latent_rows.py::resolve_dead_rows)
and models/nf_policy.py bounded_rows 'linear' (every live unwrapped row on the closed [-1, 1]). Writes a small .pt with
the [n, 12] latents, the row kinds, the build's row kind (anchor / child), split, energies, and the noised_prior load
filter (window_kT x temperature above the condition floor, as configs/mk_dev.yaml noised_prior.window_kT reads it).

    CUDA_VISIBLE_DEVICES=-1 python analysis/spline_floor/extract_latents.py PRIOR.pt OUT.pt
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ES = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.abspath(os.path.join(ES, '..', '..', 'mxtaltools')))
sys.path.insert(0, os.path.abspath(os.path.join(ES, '..')))
sys.path.insert(0, ES)

from models.aunit_periodicity import sg_periodic_centroid_axes  # noqa: E402
from models.dead_latent_rows import resolve_dead_rows  # noqa: E402


def main(src, out):
    d = torch.load(src, map_location='cpu', weights_only=False)
    b = d['prior']
    sgs = sorted(set(int(s) for s in b.sg_ind.tolist()))
    zp = sorted(set(int(s) for s in b.z_prime.tolist()))
    assert len(sgs) == 1 and zp == [1], (sgs, zp)
    sg = sgs[0]
    lat = []
    for i in range(0, b.num_graphs, 4096):
        sub = b.subsample_new_batch(torch.arange(i, min(i + 4096, b.num_graphs)))
        lat.append(sub.latent_params(gauge_fix_free_axes=True).float())
    lat = torch.cat(lat)
    circ = [False] * 6 + [a in sg_periodic_centroid_axes(sg) for a in range(3)] + [False, True, True]
    dead = list(resolve_dead_rows(sg, True, 1))
    nb = d.get('noised_build', {})
    torch.save(dict(latents=lat, circular=circ, dead=dead, sg=sg, kind=b.noised_kind.clone(),
                    split=b.noised_split.clone(), parent=b.noised_parent.clone(),
                    gfn_energy=b.gfn_energy.clone(), physical_energy=b.physical_energy.clone(),
                    packing=b.packing_coeff.clone(), temperature=nb.get('temperature'),
                    source=src, build={k: v for k, v in nb.items() if k in ('k', 'log_lo', 'log_hi', 'counts', 'anchors')}),
               out)
    print(lat.shape, 'sg', sg, 'circular rows', [i for i, c in enumerate(circ) if c], 'dead', dead)
    print('row min', lat.min(0).values.numpy().round(3))
    print('row max', lat.max(0).values.numpy().round(3))
    print('kinds', torch.unique(b.noised_kind, return_counts=True), 'splits', torch.unique(b.noised_split, return_counts=True))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
