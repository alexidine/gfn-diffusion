"""Latent rows of the acridine old-MACE prior (an older, non-noised prior format), as the NF policy would see them;
read-only on the prior file.

The file holds 'equalized_prior' (what train.py loads for a non-noised prior, train.py: prior = prior_data
['equalized_prior']): 33,890 states x 8 symmetry images, space group 14, Z' 1, with 'is_anchor' (5,290 search anchors
x 8 images; the rest are 'flood' states) and 'image_id'. Latents as analysis/spline_floor/extract_latents.py takes
them (latent_params(gauge_fix_free_axes=True), the row kinds from sg_periodic_centroid_axes / resolve_dead_rows).
Output keys match that script's, with kind 0 = anchor, 1 = flood, plus image_id.

    CUDA_VISIBLE_DEVICES=-1 python extract_acridine.py
"""
import os

import torch

from common import HERE
torch.set_default_dtype(torch.float32)
from models.aunit_periodicity import sg_periodic_centroid_axes  # noqa: E402
from models.dead_latent_rows import resolve_dead_rows  # noqa: E402

SRC = 'D:/crystal_datasets/conditional/priors/acridine_oldmace_oct23_prior.pt'
OUT = os.path.join(HERE, 'out', 'acridine_latents.pt')


def main():
    d = torch.load(SRC, map_location='cpu', weights_only=False)
    b = d['equalized_prior']
    sg = int(b.sg_ind[0])
    assert bool((b.sg_ind == sg).all()) and bool((b.z_prime == 1).all())
    lat = []
    for i in range(0, b.num_graphs, 8192):
        sub = b.subsample_new_batch(torch.arange(i, min(i + 8192, b.num_graphs)))
        lat.append(sub.latent_params(gauge_fix_free_axes=True).float())
    lat = torch.cat(lat)
    circ = [False] * 6 + [a in sg_periodic_centroid_axes(sg) for a in range(3)] + [False, True, True]
    dead = list(resolve_dead_rows(sg, True, 1))
    kind = (~d['is_anchor'].bool()).long()
    torch.save(dict(latents=lat, circular=circ, dead=dead, sg=sg, kind=kind, image_id=d['image_id'].clone(),
                    source_row=d['source_row'].clone(), mace=b.mace.clone(), source=SRC), OUT)
    print(lat.shape, 'sg', sg, 'circular', [i for i, c in enumerate(circ) if c], 'dead', dead)
    print('row min', lat.min(0).values.numpy().round(3))
    print('row max', lat.max(0).values.numpy().round(3))
    print('anchors', int((kind == 0).sum()), 'flood', int((kind == 1).sum()))


if __name__ == '__main__':
    main()
