"""CrystAF-UMA sampling through Clari's SMILES path (smoke wrapper, dec15).

Clari's own builder (clari.inference.sample.request_to_crystal -> Crystal.from_smiles,
add_hs=True) makes the input; clari.inference.sample.load_lit is wrapped so the loaded
Clari-M LitDiT gets the CrystAF student swapped in with
crystal_nft.meanflow.adapter.apply_meanflow_checkpoint_to_lit -- the same call that
CrystAF's patches/clari.patch adds to clari.evaluation.sample.load_lit.

Sampling settings follow scripts/eval_crystaf.sh for NFE 32: interval flow-map sampler,
power schedule, rho = 1, EMA weights. FP32 (--no-bf16), matching the authors' eval,
which disables autocast. No sampling-time correctors (all CRYSTAF_* corrector env unset).

Usage:
  python run_crystaf.py REQUEST_JSON OUT_DIR [--device cuda|cpu] [--batch-size N]
         [--seed S] [--mem-frac 0.3] [--nfe 32]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

CLARI_MED = (
    "C:/Users/mikem/.cache/huggingface/hub/models--the-matter-lab--clari/snapshots/"
    "dc1377405f85e658d8d2f2cfe8e0da97588510e4/clari-med.ckpt"
)
CRYSTAF_CKPT = (
    "C:/Users/mikem/Projects/mxt_gfn/external_generators/crystaf_ckpt/"
    "crystaf-uma-rl-seed929-epoch6.pt"
)

# Correctors that must stay off for the plain CrystAF-UMA arm.
CORRECTOR_ENV = [
    "CRYSTAF_MIRROR_FIX", "CRYSTAF_STEREO_REFLECT", "CRYSTAF_MMFF", "CRYSTAF_RELAX_CLASH",
    "CRYSTAF_VOL_SCALE", "CRYSTAF_UMA_GUIDE", "CRYSTAF_UMA_RELAX", "CRYSTAF_PCFM_BOND",
    "CRYSTAF_PCFM", "CRYSTAF_RIGID", "CRYSTAF_PCFM_FINAL", "CRYSTAF_RELAX_TORSION",
    "CRYSTAF_STEREO_SWAP",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("request_json")
    ap.add_argument("out_dir")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mem-frac", type=float, default=0.3)
    ap.add_argument("--nfe", type=int, default=32)
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()

    for k in CORRECTOR_ENV:
        os.environ.pop(k, None)
    os.environ["MEANFLOW_SAMPLER_MODE"] = "interval"
    os.environ["MEANFLOW_INTERVAL_SCHEDULE"] = "power"
    rho = {8: "0.30", 16: "0.75"}.get(args.nfe, "1")
    os.environ.setdefault("MEANFLOW_INTERVAL_RHO", rho)
    os.environ["HF_HUB_OFFLINE"] = "1"

    import torch

    if args.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, 0)

    import clari.inference.sample as cis
    from crystal_nft.meanflow.adapter import apply_meanflow_checkpoint_to_lit

    orig_load_lit = cis.load_lit

    def load_lit_crystaf(path, device, use_ema, n_steps, compile):
        t0 = time.time()
        lit = orig_load_lit(path, device, use_ema, n_steps, compile)
        apply_meanflow_checkpoint_to_lit(
            lit, CRYSTAF_CKPT, meanflow_steps=int(args.nfe), load_ema=use_ema
        )
        lit = lit.to(device).eval()
        print(
            f"[crystaf] student loaded: sampler={type(lit.sampler).__name__} "
            f"steps={args.nfe} rho={os.environ['MEANFLOW_INTERVAL_RHO']} "
            f"ema={use_ema} load_s={time.time() - t0:.1f}",
            file=sys.stderr,
        )
        return lit

    cis.load_lit = load_lit_crystaf

    orig_sample_batch = cis.ClariSampler.sample_batch
    timing = {"s": 0.0, "n": 0}

    def timed_sample_batch(self, crystal, count, pbar=None):
        _ = self.lit  # load outside the timed region
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        out = orig_sample_batch(self, crystal, count, pbar=pbar)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t
        timing["s"] += dt
        timing["n"] += len(out)
        print(f"[crystaf] batch of {len(out)} sampled in {dt:.2f} s", file=sys.stderr)
        return out

    cis.ClariSampler.sample_batch = timed_sample_batch

    from clari.inference.core import main as clari_main

    argv = [
        "--config", args.request_json,
        "--model", CLARI_MED,
        "--output-dir", args.out_dir,
        "--n-steps", str(args.nfe),
        "--device", args.device,
        "--batch-size", str(args.batch_size),
        "--seed", str(args.seed),
        "--torch-threads", str(args.threads),
        "--no-bf16",
        "--no-pbar",
    ]
    t0 = time.time()
    rc = clari_main(argv)
    wall = time.time() - t0
    msg = f"[crystaf] total wall {wall:.1f} s (incl. model load)"
    if timing["n"]:
        msg += (f"; sampling {timing['s']:.2f} s for {timing['n']} samples = "
                f"{timing['s'] / timing['n']:.3f} s/sample")
    if args.device.startswith("cuda"):
        msg += f"; torch peak allocated {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB"
        msg += f", peak reserved {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB"
    print(msg, file=sys.stderr)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
