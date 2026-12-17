"""Linux copy of ../generators/sala_run.py for the Torch cluster: the same SALA call (Flow-2M, 24 steps, Z' = 1,
copies 1, the given seed, CUDA), with two differences only: the checkpoint path is an argument instead of the local
Windows path, and the GPU memory cap is an absolute size, SALA_VRAM_GB from the environment (run.sbatch sets 6 GB;
unset or 0 = no cap), instead of 30% of the local GPU, because run.sbatch runs several of these processes on one A100.
usage: python sala_run.py SMILES SPACE_GROUP N SEED OUT CHECKPOINT"""
import os
import sys

import torch

smiles, sg, n, seed, out, ckpt = (sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5],
                                  sys.argv[6])
torch.set_num_threads(2)
cap_gb = float(os.environ.get('SALA_VRAM_GB', '0') or 0)
if cap_gb > 0:
    total_gb = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap_gb / total_gb))
    print(f'GPU memory cap {cap_gb:g} GB of {total_gb:.1f} GB')
from sala.predict import predict

res = predict(smiles=smiles, space_group=sg, copies=1, num_samples=n, num_steps=24, seed=seed, device='cuda',
              output=out, checkpoint=ckpt)
print('generated', res.get('num_generated'))
