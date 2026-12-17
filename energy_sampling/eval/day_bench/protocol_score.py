"""RDF distances from every sample at every optimisation depth to every reference minimum (the benchmark protocol's
coverage score, ``docs/design/generator_benchmark_protocol.md`` step 2.1.1).

Structures: the reference minima (``day_landscape``'s reference folder REF_DIR after ``protocol_refine`` wrote its
deepest depth there: ``reference.csv``, ``refine_<energy>.csv``, ``depth_<max>/*.extxyz``) and each source's samples at
each depth (``protocol_refine``'s labelled ``depth_<k>/*.extxyz``), all rebuilt as P1 cells of the constant conformer
(``p1_relax.p1_crystal``) and given envwise RDFs in one ``rdf_embed.rdfs`` call, so every structure shares one channel
labelling. A structure is rebuilt as ``protocol_refine`` rebuilds a sample (``rebuild``): from its Niggli-reduced cell
when a cell angle lies outside the builder range, and once more from the reduced cell when the largest rebuild error
exceeds ``protocol_refine.REBUILD_TOL``. A structure whose rebuild still fails (no crystal, or error above the
tolerance) is left out of the scored set: a sample's draw then finds nothing at that depth in ``protocol_report`` (as
a draw refine could not rebuild), and a reference minimum is absent from the reference. Distances are
``crystal_rdf.compute_rdf_distance`` (mean over active channels of the per-channel earth mover's distance), computed
on the device in blocks against the reference only. CONFORMER defaults to REF_DIR's ``conformer.txt``.

usage (licensed CSD Python API; GPU):
    python -m eval.day_bench.protocol_score OUT_NPZ REFCODE REF_DIR LABEL=DIR[+DIR...] [LABEL=DIR ...]
        [--conformer SPEC] [--energy exp6] [--device cuda] [--vram 0.3]

Writes OUT_NPZ: ``D`` [structures, minima], ``D_ref`` [minima, minima], per scored structure ``label``, ``folder``,
``depth``, ``fname``, ``path``, ``rebuild_residual`` (Angstrom); per scored minimum ``ref_file``, ``ref_path``,
``ref_rebuild_residual``, ``ref_fitdma_rel`` and ``ref_corrected_rel`` (kJ/mol above the landscape's lowest under
Day's two rankings; NaN where the correction does not cover it), ``ref_e`` (the benchmark energy at the deepest
depth), ``ref_f`` (largest generalised force there), ``ref_sg`` and ``ref_zprim`` (molecules per primitive cell). Per
structure left out: ``dropped_kind`` ('ref' or 'sample'), ``dropped_label`` ('' for a minimum), ``dropped_depth``,
``dropped_path``, ``dropped_residual`` (NaN where no crystal was built) and ``dropped_why``. Per (sample label, depth):
``drop_count_label``, ``drop_count_depth``, ``drop_count`` (structures left out) and ``drop_count_of`` (structures
read).
"""
import argparse
import csv
import glob
import os
import re
import time
import warnings
from collections import Counter

import numpy as np
import torch
from ase.io import read

from eval.day_bench.p1_relax import p1_crystal
from eval.day_bench.protocol_refine import REBUILD_TOL, out_of_range, reduced
from eval.day_bench.rdf_embed import rdfs
from mxtaltools.analysis.crystal_rdf import compute_rdf_distance

BLOCK = 64  # structures per distance block


def rebuild(path, ref, identifier):
    """(crystal, largest rebuild error in Angstrom, '') for the structure at ``path`` rebuilt as ``protocol_refine``
    rebuilds a sample, or (None, error or NaN, reason) when no rebuild reproduces it within ``REBUILD_TOL``."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        atoms = read(path)
        if out_of_range(atoms):  # the builder would clip this cell's angles: build it in the reduced basis
            atoms = reduced(atoms)
        c, residual = p1_crystal(atoms, ref, identifier=identifier)
        if c is not None and residual > REBUILD_TOL:
            c2, r2 = p1_crystal(reduced(atoms), ref, identifier=identifier)
            if c2 is not None and r2 <= REBUILD_TOL:
                c, residual = c2, r2
    if c is None:
        return None, np.nan, f'rebuild: {residual}'[:100]
    if residual > REBUILD_TOL:
        return None, residual, 'rebuilt cell does not reproduce the structure'
    return c, residual, ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out_npz')
    ap.add_argument('refcode')
    ap.add_argument('ref_dir')
    ap.add_argument('sources', nargs='+')
    ap.add_argument('--conformer', default=None)
    ap.add_argument('--energy', default='exp6')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--vram', type=float, default=0.3, help='share of GPU memory this process may use')
    a = ap.parse_args()
    conformer = a.conformer or open(os.path.join(a.ref_dir, 'conformer.txt')).read().strip()
    from ccdc import io as ccdc_io
    from eval.day_bench.day_landscape import load_reference
    torch.set_num_threads(2)
    if str(a.device).startswith('cuda'):
        torch.cuda.set_per_process_memory_fraction(a.vram)
    ref = load_reference(a.refcode, conformer, ccdc_io.EntryReader('CSD'))

    day = {r['file']: r for r in csv.DictReader(open(os.path.join(a.ref_dir, 'reference.csv')))}
    refine = [r for r in csv.DictReader(open(os.path.join(a.ref_dir, f'refine_{a.energy}.csv')))
              if r['rebuilt'] == 'True']
    deep = max(int(re.search(r'depth_(\d+)', p).group(1)) for p in glob.glob(os.path.join(a.ref_dir, 'depth_*')))
    num = lambda v: float(v) if v != '' else np.nan
    conv = [r for r in refine if r['file'] in day]
    entries = [dict(kind='ref', label='', depth=deep, path=os.path.join(a.ref_dir, f'depth_{deep}', r['file']),
                    file=r['file'], fitdma_rel=num(day[r['file']]['fitdma_rel']),
                    corrected_rel=num(day[r['file']]['corrected_rel']), ref_e=float(r[f'e_{deep}']),
                    ref_f=float(r[f'f_{deep}']), ref_sg=int(day[r['file']]['day_sg']),
                    ref_zprim=int(day[r['file']]['z_prim'])) for r in conv]
    print(f'reference: {len(conv)} of {len(day)} minima rebuilt and relaxed, read at depth {deep}', flush=True)
    for spec in a.sources:
        lab, dirs = spec.split('=', 1)
        for d in dirs.split('+'):
            for p in sorted(glob.glob(os.path.join(d, 'depth_*', '*.extxyz'))):
                entries.append(dict(kind='sample', label=lab, folder=os.path.basename(os.path.normpath(d)),
                                    depth=int(re.search(r'depth_(\d+)', p).group(1)), file=os.path.basename(p),
                                    path=p))
    t0 = time.time()
    kept, crystals, dropped = [], [], []  # entries keep their order, so the scored minima stay first
    for e in entries:
        c, residual, why = rebuild(e['path'], ref, e['file'])
        e['residual'] = residual
        if c is None:
            e['why'] = why
            dropped.append(e)
            continue
        kept.append(e)
        crystals.append(c)
    n_ref = sum(e['kind'] == 'ref' for e in kept)
    assert n_ref, f'no reference minimum rebuilt within {REBUILD_TOL} A'
    print(f'{len(kept)} structures rebuilt in {time.time() - t0:.0f} s ({n_ref} reference minima); left out '
          f'(rebuild error above {REBUILD_TOL} A after the reduced-cell retry, or no crystal): '
          f'{len(conv) - n_ref} of {len(conv)} reference minima, {len(dropped) - (len(conv) - n_ref)} of '
          f'{len(entries) - len(conv)} sample structures', flush=True)
    n_read = Counter((e['label'], e['depth']) for e in entries if e['kind'] == 'sample')
    n_drop = Counter((e['label'], e['depth']) for e in dropped if e['kind'] == 'sample')
    pairs = sorted(n_read)
    for lab in dict.fromkeys(lab for lab, _ in pairs):
        print(f'  {lab}: left out by depth ' + ', '.join(f'{k}: {n_drop[(l, k)]}/{n_read[(l, k)]}'
                                                       for l, k in pairs if l == lab), flush=True)
    rdf, bins = rdfs(crystals, device=a.device, chunk=32 if str(a.device).startswith('cuda') else 4)  # 4 on CPU: rdf_embed.CHUNK
    assert torch.isfinite(rdf).all(), 'non-finite RDF'
    print(f'RDFs {tuple(rdf.shape)} in {time.time() - t0:.0f} s', flush=True)
    r_ref = rdf[:n_ref].to(a.device)
    bins = bins.to(a.device)
    D = np.empty((len(kept), n_ref), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(kept), BLOCK):
            blk = rdf[i:i + BLOCK].to(a.device)
            D[i:i + len(blk)] = compute_rdf_distance(blk[:, None], r_ref[None], bins).cpu().numpy()
    print(f'distances in {time.time() - t0:.0f} s', flush=True)
    s, refs = kept[n_ref:], kept[:n_ref]
    np.savez_compressed(
        a.out_npz, D=D[n_ref:], D_ref=D[:n_ref], label=np.array([e['label'] for e in s]),
        folder=np.array([e['folder'] for e in s]), depth=np.array([e['depth'] for e in s]),
        fname=np.array([e['file'] for e in s]), path=np.array([e['path'] for e in s]),
        rebuild_residual=np.array([e['residual'] for e in s], dtype=float),
        **{f'ref_{k}': np.array([e[k] for e in refs]) for k in ('file', 'path')},
        ref_rebuild_residual=np.array([e['residual'] for e in refs], dtype=float),
        **{f'ref_{k}': np.array([e[k] for e in refs]) for k in ('fitdma_rel', 'corrected_rel')},
        **{k: np.array([e[k] for e in refs]) for k in ('ref_e', 'ref_f', 'ref_sg', 'ref_zprim')},
        dropped_kind=np.array([e['kind'] for e in dropped], dtype=str),
        dropped_label=np.array([e['label'] for e in dropped], dtype=str),
        dropped_depth=np.array([e['depth'] for e in dropped], dtype=int),
        dropped_path=np.array([e['path'] for e in dropped], dtype=str),
        dropped_residual=np.array([e['residual'] for e in dropped], dtype=float),
        dropped_why=np.array([e['why'] for e in dropped], dtype=str),
        drop_count_label=np.array([lab for lab, _ in pairs], dtype=str),
        drop_count_depth=np.array([k for _, k in pairs], dtype=int),
        drop_count=np.array([n_drop[p] for p in pairs], dtype=int),
        drop_count_of=np.array([n_read[p] for p in pairs], dtype=int))
    print(f'wrote {a.out_npz}', flush=True)


if __name__ == '__main__':
    main()
