"""Linux copy of ../generators/sala_run.py for the Torch cluster: the same SALA call (Flow-2M, 24 steps, Z' = 1,
copies 1, the given seed, CUDA), with two differences only: the checkpoint path is an argument instead of the local
Windows path, and there is no GPU memory cap (the local run shared its GPU at 30%; a cluster job owns an A100).
usage: python sala_run.py SMILES SPACE_GROUP N SEED OUT CHECKPOINT"""
import sys

import torch

smiles, sg, n, seed, out, ckpt = (sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5],
                                  sys.argv[6])
torch.set_num_threads(2)
from sala.predict import predict

res = predict(smiles=smiles, space_group=sg, copies=1, num_samples=n, num_steps=24, seed=seed, device='cuda',
              output=out, checkpoint=ckpt)
print('generated', res.get('num_generated'))
