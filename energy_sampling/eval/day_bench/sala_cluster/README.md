# SALA on Torch: small-tier raw draws (prepared 2026-12-17, not yet run)

This kit generates SALA's raw draws for the 38 molecules of the day_bench small tier on Torch. Each array task runs 5 molecules at once on one A100, because a single SALA process leaves the GPU mostly idle and Torch cancels jobs whose GPU utilisation stays low. It only generates. The draws come back to the local PC by Globus, where the conformer is fitted (`eval/day_bench/conformer_fit.py`), relaxed and scored as before.

The spec is the local run: `../generators/sala_run.py`, called by the SALA loop in `../generators/runs_dec15/gpu2.sh`. The layout follows the OXtal kit (`../oxtal/`).

## Files

1. `setup.sh` builds the environment once, on a login node. It compiles nothing. Its steps:
   - asserts that the transferred clone is at `9caf868a` with clean tracked files, and that the checkpoint has the right size and sha256;
   - installs uv 0.13.16 and CPython 3.11.9;
   - creates `venv/` from the local venv's pinned package list, adapted for Linux (see "Environment");
   - checks every pin and the imports, and runs SALA's SMILES conditioning on CPU.

   It writes `setup.log`, `requirements_linux.txt`, `env_freeze.txt` and finally `setup.done` under `/scratch/mk8347/projects/gfn_cond/sala/`.
2. `run.sbatch` runs K = 5 molecules per array task, at once (A100, 1 h 40 min limit, 64 GB, 12 CPUs). Each molecule is one background chain of four `sala_run.py` processes, one per space group, in the local order, followed by its `check.txt`. The task waits for all chains, then prints the task's mean GPU utilisation and each molecule's verdict.
   - Task i runs molecules i, i+T, i+2T, ... of `molecules.txt` (0-based), T = ceil(N / 5) = the number of tasks. For 38 molecules that is 8 tasks: six of 5 molecules, two of 4.
   - GPU sharing: the script starts the MPS control daemon as the user (pipe and log directories under `$TMPDIR`) and keeps it only if a CUDA probe succeeds through it within 180 s. Otherwise it stops the daemon and the processes share the GPU plainly. If the GPU is in exclusive-process mode and MPS failed, the molecules run one after another. `task.log` records which mode ran. `MPS=0` skips MPS.
   - `SMOKE=1` gives the smoke run: the first 5 molecules of the list at once (as a real task), 48 draws per space group, 20 min. It exercises the stacking and records utilisation.
   - `DRY=1` prints one task's molecules and their concurrent commands and touches nothing.
3. `sala_run.py` is the Linux copy of `../generators/sala_run.py`. It makes the same `sala.predict.predict` call. It differs in two ways only:
   - the checkpoint path is a sixth argument;
   - the GPU memory cap is an absolute size, `SALA_VRAM_GB` (run.sbatch sets 6 GB per process; measured peak 2.9 GB), not 30% of the GPU.

   The local driver is unchanged.

## Globus transfer (before setup)

Caption: what to copy from this PC to Torch before running `setup.sh`. Sizes and the hash were read from the local files on 2026-12-17. `setup.sh` refuses to run if the commit, the clean tracked tree, the checkpoint size or its sha256 differ.

| local source | cluster destination | contents | size |
|---|---|---|---|
| `C:/Users/mikem/Projects/mxt_gfn/external_generators/SALA/` (whole folder, **including `.git/`**) | `/scratch/mk8347/data/day_bench_gen/sala/SALA/` | 131 files: 95 tracked at commit `9caf868aae426cdcc417d16fe389fa4878d3ff73`, `.git/` (shallow), ignored `sala_crystal.egg-info/` | 1.44 MB |
| `C:/Users/mikem/Projects/mxt_gfn/external_generators/sala_ckpt/sala_ema.ckpt` | `/scratch/mk8347/data/day_bench_gen/sala/sala_ckpt/sala_ema.ckpt` | EMA weights, sha256 `453db9f2dc8af7047d117b156ff3e8568789fbff349f2f3063577620b290804f` (the value `sala/predict.py` pins) | 1,945,255,862 B |
| same folder: `SHA256SUMS`, `model.json`, `config.json`, `README.md` | same `sala_ckpt/` folder | the Hugging Face release metadata; the job does not read them | 8.7 KB |

The checkpoint folder's `.cache/` is not needed.

## Cluster command (login node)

```bash
cd /scratch/mk8347/projects/gfn_cond/gfn-diffusion && git pull && bash energy_sampling/eval/day_bench/sala_cluster/setup.sh && J=$(sbatch --parsable --export=ALL,SMOKE=1 --time=00:20:00 --job-name=sala_smoke energy_sampling/eval/day_bench/sala_cluster/run.sbatch) && sbatch --dependency=afterok:$J --kill-on-invalid-dep=yes --array=0-$(( ($(grep -c '[[:alnum:]]' energy_sampling/eval/day_bench/panel/small_inputs/molecules.txt) + 4) / 5 - 1 ))%8 --job-name=sala_small energy_sampling/eval/day_bench/sala_cluster/run.sbatch
```

The array range comes from `panel/small_inputs/molecules.txt`: ceil(N / 5) tasks, so 0-7 for 38 molecules, and it follows the list if molecules are dropped (36 molecules also give 0-7). The 5 in the command must equal `K` in `run.sbatch`; a task outside the range stops with `FATAL`, and a mismatched array maximum prints a `WARNING`.

The array starts only if the smoke exits 0, and the smoke exits 0 only if all five of its molecules' `check.txt` read PASS. If the smoke fails, the array is cancelled. If setup fails, it prints `FATAL ...` and nothing is submitted.

- Job logs: `/scratch/mk8347/logs/sala_smoke-<jobid>.out` and `sala_small-<jobid>.out`.
- Verdicts: line 1 of `<out>/<mol>/check.txt`; `<out>/tasks/task<i>_<jobid>/task.log` ends with all of the task's verdicts and its mean GPU utilisation.

To rerun molecules: `MOL=<refcode>[,<refcode>...] sbatch --export=ALL energy_sampling/eval/day_bench/sala_cluster/run.sbatch` (sbatch splits --export at commas, so MOL goes in the environment) (listed molecules run at once). Each resumes from the space groups that are not yet complete.

## Settings (same as the local run)

Caption: what each `sala_run.py` call receives, against the local source. The check of the local pilot output (below) confirms the seed, step count and checkpoint from SALA's own `summary.json`.

| setting | value | local source |
|---|---|---|
| space group : draws | 2 : 101, 14 : 248, 19 : 119, 61 : 32 (500 total) | `gpu2.sh` loop `for gn in 2:101 14:248 19:119 61:32` |
| seed | 1000 × space group (2000, 14000, 19000, 61000) | `gpu2.sh` `$((g * 1000))` |
| sampler / steps | Flow-2M, 24 | `sala_run.py` `num_steps=24` |
| molecules in the asymmetric unit (Z′) | 1 | `sala_run.py` `copies=1` |
| batch | one draw per forward pass | `sala.predict` fixes `sample_batch_size=1` |
| input | line 1 of `panel/small_inputs/<mol>/smiles.txt` | `gpu2.sh` `SMI=$(cat $D/p1gen/smiles.txt)` |
| CPU threads | `torch.set_num_threads(2)`, OMP/MKL 2 | `sala_run.py`, `gpu2.sh` |
| GPU memory cap | 6 GB per process, `SALA_VRAM_GB` (local: 30% of a shared 16 GB GPU, 4.9 GB) | changed on purpose: 5 processes share a 40 GB A100 |
| GPU sharing | 5 molecules' processes at once on one GPU (MPS or plain) | changed on purpose; no sampler input changes, so the draws are the same distribution |

## Output (per molecule)

The output goes to `/scratch/mk8347/data/crystal_datasets/day_bench/sala/small_dec17/<mol>/`; the smoke writes to `.../sala/smoke_dec17/<mol>/`.

- `p1gen/raw_sala/sg{2,14,19,61}/` holds what `predict` writes: `generated/smiles_target/sample_###.cif`, `generated_results.pt`, `input.json`, `manifest.json` and `summary.json`. This is the local layout. Locally, `conformer_fit <mol>/p1gen/raw_sala <mol>/sala <conformer.xyz>` reads every CIF under it recursively.
- `logs/` holds:
  - `sala_sg<g>.log`, as locally;
  - `sala_task.log` (this molecule's chain);
  - `sala_sg_status.txt` (space group, exit code, wall time);
- `check.txt` is the verdict file.
- Per task, not per molecule (the GPU is shared): `<out root>/tasks/task<i>_<jobid>/` holds `task.log` and `gpu.csv` (GPU utilisation and memory every 30 s). The smoke's is `smoke_dec17/tasks/smoke_<jobid>/`. It is outside every molecule folder.
- `stale/` appears only on a rerun. It holds unfinished space-group folders, kept outside `p1gen/` so the recursive CIF glob cannot pick them up.

## Success criterion (`check.txt` line 1 = PASS)

For every space group, all of these hold:
- the CIF count equals `summary.json` `num_generated`, which equals the draws requested;
- the summary's seed is 1000 × the space group;
- `num_steps` is 24;
- `checkpoint_sha256` is the pinned hash;
- the conditioning echoes the same space group, Z′ = 1 and the input SMILES.

A labelled table, one row per space group, follows the PASS or FAIL line. A molecule that already passed is not rerun.

## Environment

- **Python:** CPython 3.11.9, as in the local venv `C:/Users/mikem/venvs/sala`.
- **Packages:** the local venv's `pip freeze` (74 pins), with these changes:
  - `torch==2.11.0+cu128` comes from `download.pytorch.org/whl/cu128` (the Linux `manylinux_2_28_x86_64` wheel exists);
  - `colorama` is dropped (Windows-only);
  - the editable SALA install is replaced by `PYTHONPATH=<clone>`.
- **Wheels:** on 2026-12-17, PyPI listed a Linux cp311 wheel at the pinned version for every compiled package. Only two packages are sdist-only, and both are pure Python, so they build without gcc: `antlr4-python3-runtime` 4.9.3 (needed by hydra/omegaconf) and `bibtexparser` 1.4.4 (needed by pymatgen).
- **Windows patches:** the SALA driver applies no Windows runtime patches (unlike Packora's), so there is nothing to remove.

## Expected cost (estimates, not measured on Torch)

- **Local reference:** the Dec-16 pilot logs (dihixl, dunven, fowbau, mexcup) give 21–23 min of wall per molecule for the four processes, about 2.4 s per draw plus about 25 s of model load per process, on an RTX 5080 shared with the overnight queue. Peak GPU memory per process: 2.9 GB reserved (smoke run, mexcup).
- **GPU busy fraction of one process:** not measured for SALA; one draw per forward pass, estimated at about a third (OXtal's one-draw panel averaged 36%). With 5 processes the demand is about 5 × 1/3 ≈ 1.7 GPUs, so the GPU should be saturated and the task's mean utilisation well above the 54% cancel line. A 4-molecule task gives about 1.3. Utilisation stays above 54% for any single-process fraction above about 0.11–0.14.
- **Task wall:** about 1.7 × 22 min ≈ 40 min expected (slowdown = demand when it exceeds 1). If one process keeps the GPU half busy, about 55 min. The time limit is 1 h 40 min: each `sala_run.py` call is killed after 60 s + 10 s per draw (4× the local rate), 87 min for the whole chain.
- **GPU-hours:** before, 38 tasks × about 0.4 h ≈ 15 A100-hours (at most 19). Now 8 tasks × 0.65–0.9 h ≈ 5–7 A100-hours. With the %8 throttle all 8 tasks run together, so the panel takes about one task wall.
- **Memory:** VRAM 5 × (6 GB cap + about 0.5 GB CUDA context) ≤ 33 GB of 40 GB. CPU: 5 × 2 threads, plus 2 spare. Host RAM: 64 GB, assuming ≤ 10 GB per process (not measured).
- **Smoke run:** 2 molecules × 64 draws at once, about 5 min.
- **Disk:**
  - the venv: about 6–8 GB (torch plus its CUDA libraries);
  - the output: about 6 MB per molecule locally, about 0.25 GB for all 38.

## Verified here (2026-12-17)

- `bash -n` on both scripts.
- Stacking (2026-12-17): `DRY=1` for all 8 tasks lists each of the 38 molecules exactly once (5,5,5,5,5,5,4,4 per task); task 8 and a run with no index stop with `FATAL`. A simulated task (real script with stub python, stub `nvidia-smi` and scratch paths) launched 4 molecule chains at the same second, wrote PASS for all four and printed the mean utilisation; a rerun skipped all four; with a stub exclusive-process GPU it ran serially, and one failing space group gave that molecule FAIL and a task exit of 1. MPS was not exercised (no `nvidia-cuda-mps-control` locally).
- `DRY=1` printed the expected commands for array task 0, for the smoke, and for a molecule without a SMILES file (a placeholder is printed). These used a fake checkout in the scratchpad with CRLF `molecules.txt` and `smiles.txt`; the `\r` was stripped.
- An out-of-range task and a run with no index both stop with `FATAL`.
- The `check.txt` code, run on the local pilot output (`artifacts/generator_scouting_oct19/pilot_dec15/{mexcup,fowbau,dunven}/p1gen/raw_sala`), gave PASS with 500/500 draws. With one draw count changed, it gave FAIL.
- The pin check in `setup.sh`, run against the local venv, found all 74 pins at their versions.

## Unverified points

- Whether `uv pip install` with `--index-strategy unsafe-best-match` resolves the pinned set on Linux without conflict.
- Whether Torch's driver runs torch 2.11 cu128. OXtal's cu128 torch 2.10 ran on Torch A100s, so it probably does.
- Whether git on the cluster sees the Windows-transferred clone as clean. The working tree has CRLF line ends, and `core.autocrlf=true` is passed so that only content is compared. If the check fails anyway, the scripts stop with `FATAL`; they do not run modified code.
- The A100 speed per draw, and the GPU busy fraction of one process; the smoke's `gpu.csv` measures the stacked utilisation.
- Whether MPS starts inside a Torch job without root. If not, the processes share the GPU plainly (time-sliced), which still fills one process's idle gaps; `task.log` says which mode ran.
- Host RAM per process (64 GB assumes ≤ 10 GB each).
