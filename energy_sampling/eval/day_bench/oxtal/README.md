# OXtal on Torch: environment, smoke and panel run (prepared 2026-12-15, not yet run)

Sources were read on 2026-12-15:
- the repository github.com/OXtal/OXtal, at main = `ca982aeb` (2026-06-23): README, pyproject.toml, uv.lock, run_inference.sh, configs/, runner/, oxtal/model/layer_norm/, packages/openfold/model/primitives.py, oxtal/data/;
- the Hugging Face repo OXtal-CSP/OXtal, at main = `d3fb1e6f`;
- the paper, arXiv 2512.06987 (ICLR 2026).

Claims marked **(unverified)** have no primary source, or come from reading the code without running it.

## Files

1. `setup.sh` builds the environment once, on a login node (it needs internet). It works in five steps:
   - installs uv 0.13.16 under `/scratch/mk8347/projects/gfn_cond/oxtal/tools`;
   - clones OXtal and pins it to `ca982aeb`;
   - installs CPython 3.11 and runs `uv sync --frozen`, so the venv `OXtal/.venv` matches OXtal's own `uv.lock` exactly;
   - checks every installed version against that lock, then checks the imports on CPU;
   - downloads `OXtal-v1.1.pt` (1.08 GB, not gated) into `oxtal/hf_home`, refuses to continue if HF main has moved off `d3fb1e6f`, and loads the file with the runner's own `torch.load` call.

   It writes `setup.log`, `env_freeze.txt` and finally `setup.done`. A rerun skips finished steps and repeats the checks.
2. `smoke.sbatch` is one GPU job (`--gres=gpu:1`, 1 h limit, 32 GB, 8 CPUs).
   - It refuses to start unless `setup.done` exists and the clone sits clean at the pinned commit.
   - It writes `panel.json` with the six panel molecules (dihixl, dunven, fowbau, lijfug, mexcup, xdhurc; 30 copies each).
   - It runs `runner/inference.py` with weights read offline from the cache.
   - It then checks every output file.

   It writes to `/scratch/mk8347/data/crystal_datasets/day_bench/oxtal/smoke_dec15/`.
3. `README.md` is this file.

## Command

The kit is in the repository (`energy_sampling/eval/day_bench/oxtal/`), so a pull brings it to the cluster. On a login node:

```bash
cd /scratch/mk8347/projects/gfn_cond/gfn-diffusion && git pull && bash energy_sampling/eval/day_bench/oxtal/setup.sh && J=$(sbatch --parsable energy_sampling/eval/day_bench/oxtal/smoke.sbatch) && sbatch --dependency=afterok:$J --kill-on-invalid-dep=yes --array=0-5 --time=03:00:00 --job-name=oxtal_panel --export=ALL,N_SEEDS=500,OUT=/scratch/mk8347/data/crystal_datasets/day_bench/oxtal/panel_dec16 energy_sampling/eval/day_bench/oxtal/smoke.sbatch
```

The first job is the smoke (20 clusters per molecule). The second, the panel (500 clusters per molecule, the benchmark's draw count; a six-task array, one molecule per task with its own output folder and a 3 h limit, so a timeout costs one molecule), starts only if the smoke exits 0, which it does only when `check.txt` starts with `PASS`. If the smoke fails, the panel is cancelled (`--kill-on-invalid-dep`). If the setup fails, it prints `FATAL ...` and nothing is submitted. Job logs: `/scratch/mk8347/logs/oxtal_smoke-<jobid>.out` and `oxtal_panel-<jobid>.out`; verdicts: the first line of `check.txt` in each output folder.

## 38-molecule small set (added 2026-12-17; stacked processes the same day)

The environment was installed on Dec 16 and the six-molecule panel ran clean, so this skips setup. One OXtal process alone kept the A100 busy only 36–41% of the time on the Dec 16 panel (`gpu.csv`: 8–10 s per 30-copy cluster, mostly launch overhead), and Torch cancels jobs whose GPU utilisation over the last ~2 h averages below ~54%. So each array task now runs 4 OXtal processes on its one GPU, and a short stacked smoke runs first. On a login node:

```bash
cd /scratch/mk8347/projects/gfn_cond/gfn-diffusion && git pull && J=$(MOLS=uracil,yapmei sbatch --parsable --time=00:30:00 --cpus-per-task=16 --mem=64G --job-name=oxtal_small_smoke --export=ALL,PANEL=small,N_SEEDS=40,PROC_TIMEOUT=1200,OUT=/scratch/mk8347/data/crystal_datasets/day_bench/oxtal/small_smoke_dec17 energy_sampling/eval/day_bench/oxtal/smoke.sbatch) && sbatch --dependency=afterok:$J --kill-on-invalid-dep=yes --array=0-37%8 --time=02:00:00 --cpus-per-task=16 --mem=64G --job-name=oxtal_small --export=ALL,PANEL=small,N_SEEDS=500 energy_sampling/eval/day_bench/oxtal/smoke.sbatch
```

`MOLS` is set in front of `sbatch` because `--export` splits its value at commas. The array starts only if the smoke exits 0 (`check.txt` starts with `PASS`); otherwise it is cancelled.

What `PANEL=small` changes in `smoke.sbatch` (everything else, including the run without `PANEL`, is as before):
- The molecule comes from `energy_sampling/eval/day_bench/panel/small_inputs/molecules.txt`: array index = line number − 1, one molecule per task. Its SMILES is the first line of `small_inputs/<mol>/smiles.txt`, the same stereo-free SMILES every other generator gets. It is used both for `panel.json` and for the heavy-atom count in `check.txt`.
- **Stacking.** The task's seeds 0–499 are cut into `PROCS` (default 4) contiguous blocks (0–124, 125–249, 250–374, 375–499), and each block runs as its own `runner/inference.py` process on the same GPU, writing into the same folder. Every seed is drawn once, with the same settings, one sample per seed, so the draws are those of a single process. Each process gets:
  - its own `MASTER_PORT`: OXtal's Fabric DDP strategy opens a TCP store, and Lightning's SLURM default port is one per job, so stacked processes would otherwise collide;
  - `SLURM_CPUS_PER_TASK / PROCS` CPU threads (4 with `--cpus-per-task=16`);
  - a timeout, `PROC_TIMEOUT` (default 5400 s, under the 2 h limit), so the task always reaches its check.
- **GPU sharing.** The job tries to start MPS inside itself without root (`nvidia-cuda-mps-control -d`, with pipe and log directories under `$TMPDIR`). It counts MPS as running only if a test CUDA client starts and the daemon lists a server. Under MPS each process is capped at `VRAM_CAP` (default 8G; measured peak per process 1.8–2.4 GB on the Dec 16 panel). Otherwise the processes share the GPU by time-slicing, uncapped. The job log prints which mode ran. `MPS=0` skips MPS. If the GPU is in Exclusive_Process mode and MPS did not start, the job stops with `FATAL` (rerun with `PROCS=1`).
- Output goes to `/scratch/mk8347/data/crystal_datasets/day_bench/oxtal/small_dec17/<mol>/`, with the same files as the panel run. `inference.log` joins the processes' logs, each headed `### process j of 4: seeds a..b, exit rc`. `run_s<j>/` and `hydra_s<j>/` replace `run/` and `hydra/`. Two files are new:
  - `concurrency.txt`: the sharing mode; mean GPU utilisation over the whole run and while all processes were drawing; peak GPU memory; seconds per draw for each process and for the task;
  - `mps_probe.log`.
- The job stops with `FATAL` if `molecules.txt` is missing, if the array index runs past its last line, or if a molecule has no `smiles.txt`. Without an array, `MOLS=<comma list>` must name the molecules; the script never runs all 38 in one job. The smoke uses this path: 2 molecules × 40 seeds over 4 processes, 20 draws per process.
- Rerunning the same line skips molecules whose `check.txt` starts with `PASS` and moves unfinished outputs aside. So after a timeout or failure, resubmit just those indices (`--array=<i>,<j>`).
- `DRY=1` writes `panel.json`, prints the 4 per-process commands and exits. It skips the setup and commit checks and needs no GPU. Point it at a test tree with `INPUTS=<dir> OUT=<dir>`, and `DRY_PY=<python>` if `python` is not on the path.

**Cost (estimate, unverified until the smoke).**
- Before stacking: 38 tasks × ~1.3 h ≈ 50 GPU-hours, at ~37% utilisation.
- One process keeps the GPU busy ~37% of the time, so 4 processes ask for ~150% and the GPU saturates. The task's throughput is then ~2–2.5× one process: ~14–18 s per draw per process, ~32–40 min for 125 draws, plus ~2–3 min of model loading. That gives ~0.55–0.7 h per task and 38 × that ≈ 21–27 GPU-hours, at an expected 75–90% utilisation over the task.
- If time-slicing costs more than expected (1.5× throughput), the figures are ~0.9 h per task and ~34 GPU-hours, still under the 1.5 h and 2 h marks.
- Wall time with 8 tasks at once: 5 rounds, about 3–4.5 h plus queue time. The smoke costs ~10 min.
- `concurrency.txt` from the smoke gives the measured seconds per draw and utilisation; if they fall outside these ranges, `PROCS` is the knob.

Success criterion: per molecule, `check.txt` starts with `PASS` (500 complete clusters, no `ERR` file). Its "s per cluster" figure is now the task's wall time / 500, which includes 4-way sharing. Job logs: `/scratch/mk8347/logs/oxtal_small-<jobid>.out` and `oxtal_small_smoke-<jobid>.out`.

## Settings used in the smoke run

| setting | value | source |
|---|---|---|
| diffusion steps (`N_step`) | 200 | model/default.yaml; paper §B.2.4 |
| sampler `gamma0` / noise scale / step scale | 0.8 / 1.003 / 1.5 | model/default.yaml; paper §B.2.4 |
| recycles (`N_cycle`) | 2 | model/default.yaml |
| precision (`dtype`) | bf16 | model/default.yaml |
| samples per seed (`N_sample`) | 1 | run_inference.sh; the paper uses "1 sample from 30 different seeds" |
| seeds | 0..19 | paper uses 0..29; the smoke takes 20 |
| copies per cluster (`count`) | 30 | every entry in examples/*.json; paper App. D, "30 molecular copies" |
| EvoformerAttention (`use_deepspeed_evo_attention`) | false | run_inference.sh; turning it on needs CUTLASS |
| logger | csv | the default list also includes wandb with placeholder project names |
| `LAYERNORM_TYPE` | unset | see "Kernel" below |

Caption: these are the inference settings the smoke job passes or inherits. Each value is traced to the OXtal file or paper section in the right-hand column.

## Success criterion

`check.txt` starts with `PASS` when all of these hold:
- all 120 clusters exist (6 molecules × 20);
- every cluster holds 30 × (the molecule's heavy-atom count) atoms in 30 chains, with no hydrogens;
- no `ERR/<name>.txt` file was written.

The same file also reports:
- whether any CIF carries a cell (0 expected);
- the median nearest-neighbour distance between molecule centroids (Å), as a quick check that clusters are packed rather than scattered;
- the inference wall time per cluster;
- `gpu.csv`, which logs GPU utilisation and memory every 10 s.

## Expected time and disk (all unverified estimates)

- **Setup:** about 10–30 min on a login node. Most of it is downloading the locked wheels (torch 2.10.0+cu128 plus its NVIDIA libraries) and the 1.08 GB checkpoint.
- **Setup disk:** about 8–10 GB in `/scratch/mk8347/projects/gfn_cond/oxtal`. The venv and the uv cache are hard-linked, so they share space. The venv has tens of thousands of files, well inside the 5M-file scratch quota.
- **Smoke run:** under 15 min once it starts, plus queue time. The paper's Tables 11–13 give 0.10 h of wall time on one L40S for CSP5 (6 targets). With 30 samples per target (paper §4.1 and App. D), that is about 2 s per 30-copy cluster. Our molecules have only 7–8 heavy atoms each.
- **Smoke outputs:** under 10 MB.
- **GPU memory:** not stated anywhere in OXtal's docs. `gpu.csv` will record it.

## Kernel: correction to the plan's blocker (unverified, from reading the code)

The fused LayerNorm is opt-in.
- `packages/openfold/model/primitives.py` imports `oxtal.model.layer_norm.FusedLayerNorm` only when `LAYERNORM_TYPE=fast_layernorm`. Otherwise `LayerNorm()` returns `OpenFoldLayerNorm`, which calls `nn.functional.layer_norm`.
- Only the opt-in path JIT-builds `fastfold_layer_norm_cuda`, with `-gencode` for sm_70, 80, 86 and 90.
- No file in run_inference.sh, the configs or the README sets that variable.

So the default inference path needs no nvcc and no custom kernel. The locked torch (2.10.0+cu128) is the only GPU constraint, and the smoke job leaves the variable unset.

Two consequences:
- The cluster's H100 (sm_90), L40S (sm_89) and A100 (sm_80) all work. Even on the fused path, sm_89 would run the sm_86 binary.
- The local RTX 5080 is probably not blocked either, since torch cu128 wheels carry sm_120 kernels.

The plan's line "fused LayerNorm kernel is JIT-built for sm_70–90 only, so it cannot run locally" is not supported by the code.

The repo also commits the authors' build files under `oxtal/model/layer_norm/` (`build.ninja`, `.ninja_log`, `*.o`, built against their own paths). These matter only if `fast_layernorm` is turned on.

## What OXtal outputs

From OXtal's code and paper:
- **One mmCIF file per sample:** `<dump_dir>/cifs/<name>_seed<seed>_sample_<i>.cif`. The writer is biotite `pdbx.set_structure`, called from `runner/dumper.py` and `oxtal/data/utils.py`. Each molecule copy is its own chain (A, B, ... AD); `json_to_feature.build_full_atom_array` assigns them.
- **Heavy atoms only:** SMILES input passes through RDKit `AddHs` → `EmbedMolecule` → `rdkit_mol_to_atom_array(removeHs=True)`. The paper adds that "We remove hydrogens for training", and for its energy analysis it added hydrogens back with the CCDC API (App. H.1).
- **No unit cell:** the paper says the method "sidesteps explicit lattice parametrization" and "Our generators output finite blocks without periodic conditions" (App. C.1). The writer sets no box. (unverified: biotite writes no `_cell` block when no box is set; `check.txt` counts any.)
- **No ranking or energy:** `need_atom_confidence` is stored but nothing is written with it.
- **Runner quirk:** the resume check in `runner/inference.py` looks for `<dump_dir>/<name>_sample_<seed>.cif`, but files are written under `cifs/`. Resuming therefore never skips anything, which is why the smoke job guards on `check.txt` instead.

## What our lattice extractor would need to do

OXtal's own method, from the paper (App. C.1):
1. Find the translation vectors that map the finite cluster onto itself, for example "by correlating molecular centroids or local environments".
2. "least-squares fit three independent vectors to define a primitive lattice".
3. Convert the atoms to fractional coordinates.

The paper also mentions Patterson analysis of interatomic difference vectors as a route to the Bravais lattice. It presents both as possibilities. It does not say the authors ran either in practice: their scoring compares 15-molecule clusters with CCDC COMPACK and counts a match when at least 8 of 15 molecules align (§4, App. C.1).

For us, that means (our proposal, not from OXtal):
1. Read each chain as one molecule.
2. Fit our hydrogenated conformer to each copy's heavy atoms. This gives every copy a rotation, a mirror flag and a centroid, and puts hydrogens back. It reuses the heavy-atom fit path planned for SALA and PackFlow.
3. Group copies by orientation, allowing improper rotations for racemic packings. Take centroid differences within each group, cluster them, and least-squares fit three independent vectors.
4. Reduce the lattice (Niggli). Then Z = the number of distinct orientation groups per cell.
5. Report separately the clusters with no consistent lattice, which would be extraction failures, and the copies at the cluster surface that disagree with the fitted lattice.

The main risk: 30 copies may contain too few repeats along some direction to fix a third vector, especially for Z ≥ 4.

The alternative skips extraction and scores clusters directly with COMPACK, as the paper does. That needs the CSD Python API, which we have locally under Python 3.11.

## Licences

The code is MIT. The weights are CC BY-NC 4.0 (`LICENSE-MODEL-WEIGHTS`), because they were trained on CSD data.

## Unverified points

- Whether `uv sync --frozen` succeeds as written. The workspace lists a member `config`, while `tool.uv.sources` names `configs`. The authors' plain `uv sync` evidently works, but the frozen form has not been run. If it fails, fall back to `uv sync --python 3.11`. That re-locks against pyproject and drops deepspeed; the version check in step 4 will then show any drift.
- Whether freesasa 2.2.1 has a manylinux wheel for CPython 3.11. If it does not, uv builds it from source with the login node's gcc.
- Whether Lightning Fabric starts cleanly with a single task when launched without `srun`. The job script sets defaults for `SLURM_PROCID`, `SLURM_LOCALID` and `SLURM_NODEID` in case they are missing.
- Whether `torch.load` (with torch 2.10's `weights_only` default) opens the checkpoint. `setup.sh` checks this on CPU before any GPU job is submitted.
- Whether the login node allows a 10–30 min download and install. If it does not, run `setup.sh` inside an interactive CPU job (`srun --pty`), assuming that node has internet (also unverified).
- The time and disk figures above.

## Review of 2026-12-16 (applied)

An independent read of OXtal at `ca982aeb` confirmed every override, the input schema, the output paths and the biotite calls. Applied from it:
prody and freesasa skipped (no Linux 3.11 wheel, never imported); ihm and crcmod (source-only; Torch login nodes have no gcc) skipped with modelcif and tos, the only packages that need them, which no OXtal file imports; PYTHONPATH and HF cache variables unset; the weights sha256 asserted; A100 pinned for both jobs so smoke timing transfers; the panel as a per-molecule array; an unfinished earlier output moved aside before a rerun.

Not changed, on purpose: the SMILES are the stereo-free ones every other generator received (`<mol>/p1gen/smiles.txt`). fowbau has two unassigned stereocentres (RDKit embeds the cis and trans-fused forms about half each) and dihixl two enantiomers; OXtal embeds one conformer per seed and copies it 30 times. The lattice extractor must record each copy's diastereomer and handedness. Seeds do not make runs reproducible: the RDKit embed is unseeded.
