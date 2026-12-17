"""SALA sampling for one molecule in one space group (Z' = 1), the inference guide's defaults (Flow-2M, 24 steps),
GPU memory capped at 30%. usage: python run_sala_panel.py SMILES SPACE_GROUP N SEED OUT"""
import sys

import torch

smiles, sg, n, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(0.3)
from sala.predict import predict

res = predict(smiles=smiles, space_group=sg, copies=1, num_samples=n, num_steps=24, seed=seed, device='cuda',
              output=out, checkpoint='C:/Users/mikem/Projects/mxt_gfn/external_generators/sala_ckpt/sala_ema.ckpt')
print('generated', res.get('num_generated'))
