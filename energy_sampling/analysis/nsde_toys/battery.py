"""Run a battery of half_bridge_1d.py arms concurrently, then write its scorecard.

Usage: python battery.py <battery.json> [--parallel 6]
battery.json: {"name": "...", "common": "<flags for every arm>", "seeds": [0, 1],
               "arms": [{"name": "...", "flags": "<flags>"}, ...], "order": "seed" (optional: seed-major launch order)}
Each run writes <out>/<battery>/<arm>_s<seed>.{json,pt,log}; an existing .json is skipped (resume).
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
OUT = "C:/Users/mikem/Projects/mxt_gfn/gfn_diffusion/energy_sampling/SCRATCH/nsde_toys/out"


def free_vram_mb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.strip().split(",")
        return float(out[0]) - float(out[1])
    except Exception:
        return 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("battery")
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--min_free_mb", type=float, default=2500, help="launch a run only if this much VRAM is free")
    ap.add_argument("--gap", type=float, default=15, help="seconds to wait after a launch before the next free-memory check")
    args = ap.parse_args()
    B = json.load(open(args.battery))
    folder = os.path.join(OUT, B["name"])
    os.makedirs(folder, exist_ok=True)
    json.dump(B, open(os.path.join(folder, "battery.json"), "w"), indent=1)
    jobs = []
    pairs = [(arm, seed) for arm in B["arms"] for seed in B.get("seeds", [0])]
    if B.get("order") == "seed":  # interleave arms so a partial battery stays balanced across arms
        pairs.sort(key=lambda p: B.get("seeds", [0]).index(p[1]))
    for arm, seed in pairs:
        stem = os.path.join(folder, f"{arm['name']}_s{seed}")
        if os.path.exists(stem + ".json"):
            continue
        cmd = [PY, os.path.join(HERE, B.get("script", "half_bridge_1d.py"))] + shlex.split(B.get("common", "")) + \
            shlex.split(arm.get("flags", "")) + ["--seed", str(seed), "--out", stem + ".json"]
        jobs.append((stem, cmd))
    print(f"{B['name']}: {len(jobs)} runs to do, {args.parallel} at a time", flush=True)
    running = []
    t0 = time.time()
    while jobs or running:
        while jobs and len(running) < args.parallel and free_vram_mb() > args.min_free_mb:
            stem, cmd = jobs.pop(0)
            env = dict(os.environ, PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
            f = open(stem + ".log", "w")
            running.append((stem, subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env), f))
            time.sleep(args.gap)  # let the new process claim its VRAM before the next free-memory check
        time.sleep(5)
        still = []
        for stem, p, f in running:
            if p.poll() is None:
                still.append((stem, p, f))
            else:
                f.close()
                print(f"  done {os.path.basename(stem)} exit={p.returncode} t={time.time() - t0:.0f}s", flush=True)
        running = still
    subprocess.run([PY, os.path.join(HERE, "scorecard.py"), folder])


if __name__ == "__main__":
    main()
