"""Score a set of crystals under one acr_nov29 model's TRAINING reward (MolecularCrystal.log_reward), for importance
reweighting of the samplers (w = R / q; q is computed locally from the flows, no checkpoint is needed here).

The input file (torch, written by the local export) holds: params [n, 12] and hand [n] (cell parameters and
handedness, MolCrystalData layout), idx [n] (pool indices, carried through), tag [n] ('own' / 'mix'), row (the model's
condition row: its gas-phase molecule), energy_clip and reward_clip (the soft clip as train.py arms it from the prior's
energies; None when the config has no reward_range). The config gives the energy function, its keys and the MLIP path.

Output: resumable chunk files <out_dir>/<tag>_<model>_<k>.npz with idx, log_r (log R on the model's FD chart row),
log_ref (the chart's log reference density at that row), energy (the MLIP energy as scored).

usage: python eval/model_compare/score_rewards.py --model esens --input in/esens.pt --config configs/acr_nov29/esens.yaml
           --out_dir out/ [--mlip_path PATH] [--device cuda] [--batch 10] [--chunk 2000]"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]
import numpy as np
import torch
import yaml


def build_reward(cfg, device, mlip_path=None):
    from energies.molecular_crystal import MolecularCrystal
    kw = dict(device=device, energy_function=cfg['energy_function'], space_groups=cfg['space_groups'],
              z_primes=cfg['z_primes'], sg_conditioning=cfg.get('sg_conditioning', False),
              temperature_conditioning=cfg.get('temperature_conditioning', False),
              zp_conditioning=cfg.get('zp_conditioning', False),
              vector_conditioning=cfg.get('vector_conditioning', False),
              vector_conditioning_dim=cfg.get('vector_conditioning_dim'),
              embedding_conditioning=cfg.get('embedding_conditioning', False),
              embedding_conditioning_dim=cfg.get('embedding_conditioning_dim'))
    kw.update(cfg['energy_config'])
    kw.update(mlip_path=mlip_path or cfg['mlip_path'], device=device, internal_oom_recovery=False)
    ef = MolecularCrystal(**kw)
    ef.set_n_molecules(1)
    return ef


@torch.no_grad()
def main(a):
    import acr_sweep as S
    if a.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    torch.set_num_threads(4)
    inp = torch.load(a.input, weights_only=False)
    cfg = yaml.safe_load(open(a.config))
    ef = build_reward(cfg, a.device, a.mlip_path)
    if inp['energy_clip'] is not None:
        ef.energy_clip, ef.reward_clip = float(inp['energy_clip']), float(inp['reward_clip'])
    print(f'{a.model}: {len(inp["idx"]):,} crystals; energy_function {cfg["energy_function"]}; energy_clip {ef.energy_clip}',
          flush=True)
    row = inp['row']
    radius = float(row.radius.reshape(-1)[0])
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tags = np.asarray(inp['tag'])
    t0 = time.time()
    for tag in sorted(set(tags.tolist())):
        sel = np.flatnonzero(tags == tag)
        for k, lo in enumerate(range(0, len(sel), a.chunk)):
            f = out / f'{tag}_{a.model}_{k:03d}.npz'
            if f.exists():
                continue
            part = sel[lo:lo + a.chunk]
            P = torch.as_tensor(inp['params'][part]).double()
            H = torch.as_tensor(inp['hand'][part]).double()
            ok, s, lr = S.to_chart(ef, P, H, radius)
            log_r = np.full(len(part), np.nan)
            energy = np.full(len(part), np.nan)
            good = np.flatnonzero(ok.numpy())
            for b in range(0, len(good), a.batch):
                ii = good[b:b + a.batch]
                mb = row.subsample_new_batch(torch.zeros(len(ii), dtype=torch.long)).to(a.device)
                mb.orient_molecule(mode='standard')
                mb2, log_T, _, _ = ef.condition_samples(
                    mb, temperature=float(ef.temperature) * torch.ones(len(ii), device=a.device),
                    sg_inds=torch.full((len(ii),), S.SG, device=a.device, dtype=torch.long),
                    z_primes=torch.ones(len(ii), device=a.device, dtype=torch.long))
                lr_, cb = ef.log_reward(s[ii].to(a.device), mol_batch=mb2, log_temperature=log_T, return_exp=True)
                log_r[ii] = lr_.detach().double().flatten().cpu().numpy()
                energy[ii] = getattr(cb, ef.energy_function).detach().double().flatten().cpu().numpy()
            np.savez(f, idx=np.asarray(inp['idx'])[part], log_r=log_r, log_ref=lr.numpy(), energy=energy)
            print(f'  {tag}: {lo + len(part):,} of {len(sel):,} scored, {time.time() - t0:.0f} s', flush=True)
    print(f'{a.model} done, {time.time() - t0:.0f} s')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--input', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--mlip_path', default=None, help='overrides the config (local test)')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--mem_frac', type=float, default=0.9)
    ap.add_argument('--batch', type=int, default=10)
    ap.add_argument('--chunk', type=int, default=2000)
    main(ap.parse_args())
