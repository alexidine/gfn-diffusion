# MolCrystalFlow on Torch: raw draws for the day_bench small tier (prepared 2026-12-17, not yet run)

This kit generates MolCrystalFlow's 500 raw draws for each of the 38 small-tier molecules on Torch. Generation is the only step that runs there. The draws come back by Globus and are collected, relaxed and scored locally, as in the panel run.

The command, settings and seeds are those of the local panel run (`../generators/runs_dec15/gpu.sh`, 15 Dec 2026). The code and checkpoint are the exact local files, transferred to the cluster rather than re-downloaded there.

## Files

1. `setup.sh` runs once on a login node. It needs internet and compiles nothing.
   - It refuses to continue unless the transferred clone and checkpoint (below) are present and byte-identical to the local ones. It checks the clone's HEAD, a sha256 manifest of its 91 `.py` files, and the sha256 of `best.ckpt` and `config.yaml`.
   - It installs uv 0.13.16 and CPython 3.11.9, the local venv's version.
   - It builds `venv/` from the local venv's `pip freeze`, with every version pinned. The differences are listed under "Linux changes" below.
   - It checks that every package is at its pin.
   - It runs a CPU check of the exact code path: imports from the clone, the `obabel` feature step, a checkpoint load, and two draws at Z = 2.
   - Last, it writes `setup.done`.
   - Everything it builds goes to `/scratch/mk8347/projects/gfn_cond/molcrystalflow/`.
2. `run.sbatch` is one script for every job. It runs on one A100 (`--gres=gpu:a100:1`) with 40 GB of RAM, 16 CPUs and a 1.5 h limit.
   - **Stacking:** a task runs its K = 8 molecules at the same time on its one GPU, one process chain per molecule (its three `packing_gen` calls in turn). Each process has 2 CPU threads and a cap on torch's GPU allocator of 0.9/K of the card (`torch.cuda.set_per_process_memory_fraction`, set before `packing_gen` runs as `python -m` would run it). Every `packing_gen` flag, seed and count is unchanged, so the draws come from the same distribution.
   - **Sharing mode,** logged in the job log and in each `check.txt`: MPS if `nvidia-cuda-mps-control -d` starts without root (pipe and log directories under `$TMPDIR`) and a test client connects; otherwise plain concurrent processes; and if the GPU is in Exclusive_Process mode with no MPS, one molecule at a time. `NO_MPS=1` skips the MPS attempt.
   - **Smoke** (not an array): 8 molecules (benzen, uracil, bnzqui, cimnuh, furane, imazol, pymdon, zasguy) stacked as one task, 32 draws per Z, written to `.../molcrystalflow/smoke_dec17/`. It measures the sharing mode, the utilisation and the per-process GPU memory of a full-width task.
   - **Array** (`SMOKE=0`): task t runs lines 8t+1 to 8t+8 of `panel/small_inputs/molecules.txt` at full counts, written to `.../molcrystalflow/small_dec17/`. 38 molecules make 5 tasks (8, 8, 8, 8, 6).
   - **Pre-flight** (every job, before any GPU work): `setup.done` exists, the clone sits at the pinned commit, the checkpoint sha256 matches, `molecules.txt` equals the 38 refcodes of `small_random_set.csv`, and every molecule has `conformer.xyz` and `z_plan.json`. The smoke therefore also gates the array on complete inputs.
   - **Dry run:** `DRY=1 bash run.sbatch` prints every command of the task, lane by lane, and runs nothing. For an array task off the cluster: `DRY=1 SMOKE=0 SLURM_ARRAY_TASK_ID=4 SLURM_ARRAY_TASK_MAX=4 IN=<small_inputs> bash run.sbatch`.
3. `README.md` is this file.

## Transfer (Globus, local to Torch, before setup)

| local path (this PC) | cluster destination | contents | size |
|---|---|---|---|
| `C:/Users/mikem/Projects/mxt_gfn/external_generators/MolCrystalFlow/` (whole directory, including `.git/`) | `/scratch/mk8347/data/day_bench_gen/molcrystalflow/MolCrystalFlow/` | clone at `3c493f8d` (Liu-Group-UF/MolCrystalFlow), 164 files | 8,831,439 B (8.8 MB) |
| `C:/Users/mikem/Projects/mxt_gfn/external_generators/molcrystalflow_ckpt/model-checkpoints/omc25-mcf/best.ckpt` | `/scratch/mk8347/data/day_bench_gen/molcrystalflow/omc25-mcf/best.ckpt` | sha256 `c607fee8eef6821dcc25bb37bbc2a0e5a43dcc1427d06544ef316ec1fafb7d85` | 55,358,655 B |
| `C:/Users/mikem/Projects/mxt_gfn/external_generators/molcrystalflow_ckpt/model-checkpoints/omc25-mcf/config.yaml` | `/scratch/mk8347/data/day_bench_gen/molcrystalflow/omc25-mcf/config.yaml` | sha256 `2992423a26a1a14c26724dc7aa6de391154c197e5edf03282cd3d7e14745ea78`; `load_model` reads it beside the checkpoint | 3,243 B |

Caption: the files `setup.sh` asserts, with local sizes and hashes read on 2026-12-17; about 64 MB in all. Transfer the bytes exactly as they are (Globus does).
- Do not re-clone on the cluster. The local files have CRLF line endings, and the source manifest hashes those bytes.
- Not needed: `model-checkpoints.zip` (102 MB) and the `thurlemann23` checkpoint.

## Command

You need three things before running this:
- the transfer above;
- `panel/small_inputs/` (38 molecule folders and `molecules.txt`) pushed to the branch the cluster checkout tracks;
- this kit pushed to that same branch.

On a login node:

```bash
cd /scratch/mk8347/projects/gfn_cond/gfn-diffusion && git pull && bash energy_sampling/eval/day_bench/molcrystalflow_cluster/setup.sh && J=$(sbatch --parsable energy_sampling/eval/day_bench/molcrystalflow_cluster/run.sbatch) && sbatch --dependency=afterok:$J --kill-on-invalid-dep=yes --array=0-4%8 --job-name=mcf_small --export=ALL,SMOKE=0 energy_sampling/eval/day_bench/molcrystalflow_cluster/run.sbatch
```

What happens:
- If the setup fails, it prints `FATAL ...` and nothing is submitted.
- The smoke (`mcf_smoke`) exits 0 only if all 8 molecules' `check.txt` start with `PASS`.
- If the smoke fails, the array (`mcf_small`, 5 tasks, at most 8 at once) is cancelled.
- If the array range does not cover all molecules, the task refuses to start.
- Job logs go to `/scratch/mk8347/logs/mcf_smoke-<jobid>.out` and `mcf_small-<jobid>.out`. Each molecule's verdict is the first line of `<OUT_ROOT>/<mol>/check.txt`. The job log ends with the sharing mode, the task's mean GPU utilisation (whole job and during generation) and the peak GPU memory, in total and per process.
- To rerun named molecules: `MOLS=a,b sbatch --job-name=mcf_rerun --export=ALL,SMOKE=0 run.sbatch` (MOLS goes in the environment: sbatch splits --export at commas). A molecule that already passed is skipped. Any other earlier output for it is moved aside to `<mol>.stale_<epoch>` first.

## Settings (same as the local run)

| setting | value | source |
|---|---|---|
| entry point, working directory | `python -m molcrystalflow_gen.packing_gen`, cwd `MolCrystalFlow/csp-pipeline` | gpu.sh |
| checkpoint | omc25-mcf `best.ckpt` (+ `config.yaml`) | env.sh `MCFCKPT` |
| input | Day's rigid conformer with H, `panel/small_inputs/<mol>/conformer.xyz` | locally `<mol>/p1gen/conformer.xyz` |
| Z and draws per Z | 2:142, 4:328, 8:30 (500 total); `z_plan.json` must agree | gpu.sh `zn` list |
| `--axis_flip` | on (half the draws mirrored) | gpu.sh |
| `--seed` | Z × 1000 (2000, 4000, 8000) | gpu.sh |
| `--formula` / `--device` | `mol` / `cuda` | gpu.sh |
| timesteps, scaling, exp rate | packing_gen defaults 50, 9.0, 3.0 | not passed locally either |
| `obabel` on PATH | venv `bin/` first on PATH (openbabel-wheel 3.1.1.23) | gpu.sh puts the venv `Scripts` on PATH |
| threads | `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2` | gpu.sh |

Caption: every flag and environment setting of one generation call. Each is traced to the local run script in the right-hand column. The command lines `DRY=1` prints were checked against `gpu.sh`, flag for flag.

**Linux changes**
- torch 2.7.1+cu128, torch-scatter 2.1.2+pt27cu128 and torch-cluster 1.6.3+pt27cu128 come as the Linux builds of the same versions.
- The Linux torch wheel adds its pinned nvidia-* CUDA libraries and triton, which the Windows wheel bundles.
- The editable `molcrystalflow` install is dropped. `packing_gen.py` puts the clone root on `sys.path` itself, so the same files are imported, and `setup.sh` asserts this.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is not set. It was inert locally: the local logs show torch's "not supported on this platform" warning.
- The local runs applied no Windows patches to MolCrystalFlow.

**Not reproducible bit for bit:** the seeds and settings match, but different GPU kernels (A100 here, RTX 5080 locally) give different draws. The draws are the same in distribution, not identical.

## Success criterion (`check.txt`, per molecule)

The first line is `PASS` when, for each of Z = 2, 4, 8:
- the call exited 0;
- the log says the model loaded on cuda;
- the `num_heavy_atoms` feature in the log equals the conformer's heavy-atom count. Otherwise `obabel` failed, and MolCrystalFlow ran silently on zeroed basic and chemical features.
- `crystals_z<Z>.xyz` holds exactly the planned number of frames, each with Z × (conformer atoms) atoms in the conformer's element order, `bb_indices` molecule labels, finite positions and a positive cell volume.

`z_plan.json` must also agree with 2:142, 4:328, 8:30.

The file carries a captioned table (one row per Z) and the input conformer's sha256. The checker was run on the local panel output for mexcup (PASS, 500 of 500) and on a wrong count (FAIL).

## Outputs and the way back

The output is `/scratch/mk8347/data/crystal_datasets/day_bench/molcrystalflow/small_dec17/<mol>/`, with:
- `p1gen/raw_mcf/z{2,4,8}/mol/generated/crystals_z<Z>.xyz`;
- `pred_combined.xyz` and `mol/molecule.xyz`, as packing_gen writes them;
- `logs/mcf_z<Z>.log`;
- `check.txt`.

Per-task GPU traces are in `small_dec17/logs/`: `gpu_<jobid>.csv` (utilisation and memory every 10 s) and `gpu_apps_<jobid>.csv` (memory per GPU process every 30 s; under MPS only the MPS server shows).

This is the local raw layout. After the Globus pull into `artifacts/generator_scouting_oct19/small_dec17/`, collect the draws locally as gpu.sh does:

```bash
$PY -m eval.day_bench.protocol_p1gen collect mcf $R/z2/mol/generated/crystals_z2.xyz,$R/z4/mol/generated/crystals_z4.xyz,$R/z8/mol/generated/crystals_z8.xyz $D/mcf
```

Here `R=$D/p1gen/raw_mcf`.

## Time and disk (estimates, unverified on Torch)

- **Local timing:** about 9–10 min per molecule (dihixl: 9.4 min for all three calls; mexcup: 5.6 min for Z = 4 and 0.9 min for Z = 8), at 15–30 % of a shared RTX 5080. MolCrystalFlow draws one sample at a time (the `for sample_idx` loop in `FlowModule.forward`), so its speed depends on latency, not throughput.
- One process alone leaves the GPU idle most of the time. Torch cancels jobs whose GPU utilisation over the trailing ~2 h averages below ~54 %.
- **Why K = 8:** with one process busy ~25–35 % of the time, 8 side by side ask for 2–2.8 GPUs' worth of kernel time, so the GPU stays near full even while the last molecules finish. GPU memory is not the limit: the model is 55 MB and draws one small crystal at a time, so a process should need well under 2 GB (CUDA context included; not measured, `gpu_apps_<jobid>.csv` will show it), 8 of them under 16 GB of a 40 GB card. CPUs are the next limit: 8 processes × 2 threads = 16.
- **Array, per task:** 8 molecules at once, each slowed by sharing the GPU: about 20–30 min (range 15–45 min), under the 1.5 h limit. Expected mean utilisation during generation: above 75 %.
- **GPU-hours:** 5 tasks × ~25 min ≈ 2 GPU-hours (range 1.3–3.8), against about 7 GPU-hours before (10 tasks × ~40 min, one molecule at a time). The GPU work is the same; the idle reservation is what shrinks.
- **Smoke:** 8 molecules × 96 draws at once, about 5–10 min.
- **Setup:** about 10–20 min, mostly downloading torch and its CUDA libraries (~3 GB). The venv is about 6 GB.
- **Outputs:** about 3 MB per molecule, so about 120 MB for all 38.

## Open risks

1. `uv pip install` with direct wheel URLs for torch and PyG has not been run here. It was checked that every pinned version has a Linux cp311 wheel or is pure Python, and that the three URLs exist. If the install fails, the pin check in step 5 stops the setup.
2. The CPU check in `setup.sh` (step 6) was run locally with the local venv and passed. The Linux venv has not run it.
3. Three things have not been exercised on Torch: the `obabel` entry point of openbabel-wheel on Linux, `git` on the compute node, and `timeout`.
4. The 1.5 h limit assumes an A100 is no slower per sample than the local shared GPU, and that 8-way sharing slows each process by no more than ~3×. `wall (s)` in `check.txt` and the smoke's utilisation line will show it. If the GPU is in Exclusive_Process mode and MPS cannot start, molecules run one at a time (~80 min per task) and may hit the limit. On a timeout, only that task's unfinished molecules are lost, and a rerun skips those that passed.
5. MolCrystalFlow has not run locally on any of these 38 molecules; it has run only on the six panel molecules. The smallest (kemzil, 4 atoms; ethylene, 6) are the likeliest to misbehave in its principal-axis frame. A failure is confined to that molecule's `check.txt`, and the task exits non-zero.
6. Stacking has not run anywhere. Untested on Torch: whether a user may start MPS inside a job, the GPU's compute mode, whether 16 CPUs per A100 task are granted, and the allocator-cap wrapper (`python -c` + `runpy.run_module`; checked locally only for an identical `sys.argv`). The smoke exercises all of them before the array starts.
7. With plain sharing (no MPS) the GPU time-slices between the 8 processes. nvidia-smi counts any running kernel as busy, so the scheduler's utilisation figure is met, but the speed-up over one-at-a-time is smaller than under MPS.
