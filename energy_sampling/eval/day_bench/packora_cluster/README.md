# Packora-L on Torch: raw draws for the day_bench small tier (prepared 2026-12-17, not yet run)

Generation only. Each of the 38 molecules in `../panel/small_inputs/molecules.txt` gets 500 Packora-L draws in P1, at
the settings of the local panel run (`../generators/runs_dec15/gpu2.sh`, driver `../generators/packora_run.py`). The
draws come back by Globus, then are collected, relaxed and scored locally as before.

## What differs from the local run, and why

1. **Featurization runs locally, once.** Packora's prediction API turns each SMILES into model input through the
   licensed CSD Python API (`ccdc`; `src/prediction/api/chemistry.py`). The cluster has no `ccdc`.
   With Z given, that step does not depend on the sample seed: the RDKit template is embedded with fixed seeds, and the
   seed only draws Z when Z is omitted. `packora_cluster.py featurize` therefore calls Packora's own
   `featurize_request` on Windows, as `PackoraPredictor.predict` would (max_atoms 512, seed Z*100000). It checks that
   a second seed gives an identical input, then pickles one input per (molecule, Z).
   On the cluster, `featurize_request` returns the cached input after checking that the SMILES, Z, model and max_atoms
   match. Sampling itself is Packora's unchanged code: EMA weights, `L.seed_everything(seed)`, EDM-Heun with 200 steps,
   bf16 autocast, one sample per call.
2. **The three Windows fixes in `packora_run.py` are dropped.** The no-Triton shim, the SDF temp-file fix and the
   openbabel drop are not needed on Linux. The Packora-L config sets `use_triton` false, so the code path is the
   local one, and the driver still asserts this on the first draw.
3. **Ten worker processes are stacked on the GPU.** One Packora call draws one sample and keeps the GPU busy only
   part of the time (launch-bound, 6–9 s per draw locally), so a lone process would leave an A100 mostly idle, and
   Torch cancels jobs whose GPU utilisation stays below about 54 %. The default is `NPROC=10`, each worker with
   1 CPU thread and a 0.07 cap on the GPU allocator (2.8 GB on a 40 GB A100; local peak 1.1 GB per process, flat in
   Z). Each worker takes a contiguous block of 50 of the molecule's (Z, seed) list. Every draw is seeded on its own
   inside the call, so splitting the list changes no draw. Batch size is unchanged (one sample per call).
   - The job first starts its own MPS daemon (`nvidia-cuda-mps-control -d`, pipe and log under `$TMPDIR`, no root)
     and probes it with one CUDA allocation. MPS lets the workers' kernels run side by side.
   - If that fails, it quits the daemon and runs the workers as plain concurrent processes; the GPU then time-slices
     between them, which still fills each worker's idle gaps. `MPS=0` skips the attempt.
   - If the GPU is in an exclusive compute mode and MPS failed, only one process may use it, so the job runs one
     worker and says so.
   - The log line `GPU sharing mode: ...` and the last line of `check.txt` say which mode ran.
   - Why stack within a molecule rather than run several molecules per task: the existing per-molecule split already
     is the stacking mechanism, so outputs, `check.txt` and the skip/rerun rule stay one molecule per task. GPU
     overlap depends on how many processes are stacked, not on which molecule they draw for.
4. **CUDA 12.8 builds of torch 2.10.0** (local: +cu130). OXtal's environment proves CUDA 12.8 runs on these A100
   nodes; nothing here shows the drivers support CUDA 13.
5. Seeds, draw counts, file names and folder layout are the local ones. The draws will not be bit-identical to what
   the local GPU would give, because GPU, CUDA build and bf16 kernels differ.

## Settings

Caption: every setting the job passes or inherits, traced to the local command it reproduces.

| setting | value | source |
|---|---|---|
| model | `packora-l`, EMA weights | gpu2.sh / packora_run.py `--model packora-l`; `ModelRegistry._load(eval_with_ema=True)` |
| sampler | EDM-Heun, 200 steps, `time_epsilon` 1e-3, bf16 autocast | Packora API defaults (`PACKORA_NUM_STEPS` unset; asserted 200) |
| samples per call | 1 (`multiplicity=1`) | Packora API; owner rule: settings as published |
| draws per Z (molecules per P1 cell) | Z 2: 142, Z 4: 328, Z 8: 30 | `<mol>/z_plan.json`; the job refuses any other plan |
| seeds | Z*100000 + i, i = 0..n-1 | gpu2.sh `--seed0 $((z * 100000))` |
| SMILES | `<mol>/smiles.txt` (first line) | gpu2.sh `$(cat $D/p1gen/smiles.txt)` |
| file stem | `<MOL>_packora_l_seed<seed>` | packora_run.py |
| max atoms | 512 | API default (`PACKORA_MAX_ATOMS` unset) |
| `PACKORA_DATA_ROOT` | transferred `packora_data` | gpu2.sh |

## Globus transfer (local → cluster) before setup

`setup.sh` checks every item below: presence, sha256 (the checkpoint hash matches the HF repo's `SHA256SUMS`), the
clone's commit, and a digest of the clone's `src/` and `configs/` bytes.

| local path | cluster destination | contents | size |
|---|---|---|---|
| `C:/Users/mikem/Projects/mxt_gfn/external_generators/packora/` | `/scratch/mk8347/data/day_bench_gen/packora/packora/` | the whole clone, `.git` included, at `81679f89` (327 files) | 72 MB |
| `C:/Users/mikem/Projects/mxt_gfn/external_generators/packora_ckpt/` | `/scratch/mk8347/data/day_bench_gen/packora/packora_ckpt/` | `packora-l/checkpoints/packora-l.ckpt` (2,259,757,768 B), `packora-l/.hydra/config.yaml` (9,163 B), `model_manifest.json` (396 B), `z_distribution.json` (1,547 B), `SHA256SUMS`, `README.md`, `ckpt_download.log` | 2.26 GB |
| `C:/Users/mikem/Projects/mxt_gfn/external_generators/packora_data/` | `/scratch/mk8347/data/day_bench_gen/packora/packora_data/` | `csd_clari/dataset_stats.json` (15,893 B) | 16 KB |
| `C:/Users/mikem/Projects/mxt_gfn/external_generators/packora_featurized/` | `/scratch/mk8347/data/day_bench_gen/packora/featurized/` | `small_dec17.pkl` and `small_dec17.pkl.sha256`, built by the command below | about 0.6 MB (15 KB per molecule) |

Build the featurization cache **after** `panel/small_inputs/` is final, and transfer it last. It runs on CPU and takes
seconds:

```bash
cd /c/Users/mikem/Projects/mxt_gfn/external_generators/packora && CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=3 PACKORA_DATA_ROOT=C:/Users/mikem/Projects/mxt_gfn/external_generators/packora_data /c/Users/mikem/venvs/packora/Scripts/python.exe C:/Users/mikem/Projects/mxt_gfn/gfn_diffusion/energy_sampling/eval/day_bench/packora_cluster/packora_cluster.py featurize --inputs C:/Users/mikem/Projects/mxt_gfn/gfn_diffusion/energy_sampling/eval/day_bench/panel/small_inputs --out C:/Users/mikem/Projects/mxt_gfn/external_generators/packora_featurized/small_dec17.pkl --packora_commit 81679f891c72fb22f857ebbc91f71d248aca524c
```

If a molecule's `smiles.txt` changes afterwards, rebuild and re-transfer the cache. `setup.sh` and every job refuse a
cache whose SMILES differ from `smiles.txt`.

`panel/small_inputs/` (`molecules.txt`, `<mol>/smiles.txt`, `<mol>/z_plan.json`) and this folder must be pushed, so
that `git pull` brings them to the cluster.

## Command

On a login node:

```bash
cd /scratch/mk8347/projects/gfn_cond/gfn-diffusion && git pull && bash energy_sampling/eval/day_bench/packora_cluster/setup.sh && J=$(sbatch --parsable --export=ALL,SMOKE=1 --job-name=packora_smoke --time=00:40:00 energy_sampling/eval/day_bench/packora_cluster/run.sbatch) && sbatch --dependency=afterok:$J --kill-on-invalid-dep=yes --array=0-37%8 energy_sampling/eval/day_bench/packora_cluster/run.sbatch
```

1. `setup.sh` builds `/scratch/mk8347/projects/gfn_cond/packora/.venv` and runs every check. On any failure it
   prints `FATAL ...` and nothing is submitted.
   - The venv is uv 0.13.16 with CPython 3.11.9, synced to a 253-package lock that is embedded in the script.
   - The lock is the local venv's `pip freeze`, resolved for x86_64-manylinux_2_28. Every local pin resolves to its
     local version. What was dropped or added, and why, is listed in step 3 of the script.
   - Only `antlr4-python3-runtime` and `pandarallel` come as sdists. Both are pure Python (`py3-none-any` locally),
     so the login node's missing gcc does not matter.
2. **Smoke job:** molecule 0, the first 20 seeds of each Z, 60 draws over the same 10 stacked workers (6 each),
   written to `/scratch/mk8347/data/crystal_datasets/day_bench/packora/smoke_dec17/`. Its last `check.txt` line
   gives the stacked throughput, mean GPU utilisation and sharing mode before the array starts.
3. **Array:** 38 tasks, one molecule per task (10 stacked workers each), at most 8 at once, written to
   `/scratch/mk8347/data/crystal_datasets/day_bench/packora/small_dec17/<mol>/`. It starts only if the smoke exits 0.
   If the smoke fails, the array is cancelled.
4. **Logs:** `/scratch/mk8347/logs/packora_smoke-<job>_*.out` and `packora_small-<job>_<task>.out`.

To print one task's commands without running anything (this also works locally):
`DRY=1 SLURM_ARRAY_TASK_ID=0 bash run.sbatch`.

## Success criterion

`<mol>/check.txt` starts with `PASS` when every planned draw is valid and no CIF has a seed outside the plan. A draw
is valid when:
- its CIF and JSON both exist;
- the JSON summary has this Z, `z_source` explicit and model `packora-l`;
- the atom count is Z × (atoms per molecule, H included);
- the cell is finite and non-singular.

The table in `check.txt` also reports two figures:
- median volume per molecule (Å^3), a quick check that cells are packed;
- median wall time per draw.

The last line gives throughput (draws/h), mean GPU utilisation and peak GPU memory from `gpu.csv`, and the sharing
mode (`mps` or `shared`). The job exits 0 only if every
worker exited 0 and the check passed.

Tested locally: the check passes on the six-molecule run's 500 mexcup draws, and fails when one CIF is removed.

## Output and the way back

Each molecule's folder `<mol>/` holds:
- `p1gen/raw_packora/z{2,4,8}/` with `cifs/`, `json/` and `timing.json` (the per-worker `timing_w<k>_seed<s>.json`
  merged in seed order), the layout of the local runs;
- `logs/worker<k>.log`, and `logs/mps_probe.log` when MPS was tried;
- `gpu.csv`;
- `check.txt`.

Pull `small_dec17/` into the local small-tier folder, then run the usual collect step:
`python -m eval.day_bench.protocol_p1gen collect clari $R/z2/cifs,$R/z4/cifs,$R/z8/cifs $D/packora`.

A molecule whose `check.txt` starts with `PASS` is skipped on resubmission. An unfinished one is moved to
`<mol>.stale_<time>` and redone from scratch.

## Expected time and disk (estimates, unmeasured on Torch)

- **Local reference:** one process took 6–9 s per draw on a shared RTX 5080 (peak 1.1 GB VRAM per process). That is
  about 1.1 h per molecule. The time barely depends on Z, which suggests the run is limited by kernel launches.
- **GPU work per draw:** if one process keeps the GPU busy about a third of the time, a draw needs about 2.7 s of
  GPU time. Stacked workers can at best fill the GPU, so 500 draws need about 22 min without MPS (less if MPS runs
  small kernels side by side), plus 2–3 min to load the model and check.
- **Per task:** about 25 min expected; 10–45 min is the plausible range (GPU busy fraction per process 0.15–0.6).
  Mean GPU utilisation should sit near 80–90 % over the task (the model load and the check are the idle part).
  - The time limit is 1 h 30 min.
  - Each worker is killed after 80 min, so the check still runs.
- **Array:** 5 waves of 8, so about 2–4 h of wall time plus queueing.
- **GPU-hours** (tasks × task wall): about 38 × 0.42 h ≈ 16 A100-hours, plausible range 8–28. One process per
  molecule would be 38 × 1.1 h ≈ 42 GPU-hours at about a third utilisation; the previous 4-worker default was
  estimated at 10–42.
- **Setup:** 15–30 min on a login node, mostly the torch and NVIDIA wheels. The venv takes about 6–8 GB.
- **Outputs:** about 16 MB and 1,000 files per molecule (from the local mexcup run), so about 0.6 GB and 38k files
  in total.

## Unverified points

- **Sampling path:** never run with the cache patch on a GPU; no GPU was used in preparing this. The smoke is the
  test.
- **GPU-utilisation reaper.** The cluster cancels jobs whose trailing ~2 h mean utilisation is below about 54 %.
  Tasks should end well before 2 h, and 10 stacked workers should keep utilisation high. The GPU busy fraction of
  one Packora process on an A100 is an estimate, not a measurement: the smoke's last `check.txt` line measures it.
- **MPS.** Whether Torch lets a user start an MPS daemon inside a job is unknown; the job falls back without it.
  Under MPS, a worker that hits a fatal GPU error can take the other workers on that GPU down with it; the check
  then fails and the molecule reruns.
- **Host memory.** Ten workers load the 2.26 GB checkpoint at the same time. `--mem=96G` allows about 9 GB each;
  never measured on Linux.
- **Exclusive compute mode** (if Torch sets it) without MPS drops to one worker, about 1.1 h per molecule, close to
  the 80-min worker limit.
- **Install commands not run on Linux:** `uv python install 3.11.9` and `uv pip sync` with the cu128 extra index.
  The lock was resolved on Windows for the Linux target with uv 0.13.16, but it has not been installed anywhere.
- **Clone check through git:** `git rev-parse` reads the commit. The byte check uses the digest, not `git diff`,
  because the Windows clone has CRLF line endings.
