# CrystAF-UMA on Torch: raw draws for the day_bench small tier (prepared 2026-12-17, not yet run)

This kit makes CrystAF-UMA's 500 raw draws for each of the 38 small-tier molecules (`../panel/small_random_set.csv`) on Torch. It only generates. The draws come back to the PC by Globus, where they are collected, relaxed and scored as `../generators/runs_dec15/crystaf.sh` did for the six pilot molecules.

The kit copies the OXtal kit's conventions (`../oxtal/`):
- uv-built environment under `/scratch/mk8347/projects/gfn_cond/crystaf`;
- PYTHONPATH and HF variables unset;
- checkpoint sha256 asserted;
- `--gres=gpu:a100:1`;
- an unfinished output is moved aside before a rerun;
- a smoke job, then an array chained with `--dependency=afterok` and `--kill-on-invalid-dep`;
- a `check.txt` per molecule with a PASS/FAIL line and a labelled table.

Nothing is downloaded from Hugging Face or GitHub on the cluster. Code and weights are the local files, transferred first.

## Files

1. `setup.sh` builds the environment once, on a login node. It needs PyPI and download.pytorch.org, and compiles nothing. Its steps:
   - asserts the transferred files exist and the two checkpoints' sha256 match the local files;
   - installs uv 0.13.16 and CPython 3.11.9 (the local venv's exact Python);
   - installs torch 2.8.0+cu128 from the CUDA 12.8 index, with `--no-deps`;
   - installs 103 more packages with `--no-deps`: the local venv's `pip freeze`, with colorama dropped (Windows-only), plus torch's Linux-only requirements at the exact versions its metadata pins (14 `nvidia-*`, triton 3.4.0) and setuptools 65.5.0;
   - installs clari 0.1.10 and crystal-nft 1.0.0 editable from the transferred clone, as locally;
   - checks the transferred source by content hash;
   - runs `uv pip check` and checks that the installed set equals the pin list exactly;
   - runs CPU imports and opens both checkpoints.

   It writes `setup.log`, `env_freeze.txt` and finally `setup.done`.
2. `run.sbatch` runs one GPU job (A100, 16 GB RAM, 4 CPUs).
   - **No array index:** the smoke. It runs the first molecule of `molecules.txt` into `.../crystaf/smoke_dec17/`, with a 30 min limit.
   - **With `--array`:** task *i* runs molecules *10i … 10i+9* into `.../crystaf/small_dec17/`, so `0-3` covers all 38.
   - Before anything runs, it checks that `molecules.txt` holds exactly the 38 refcodes of `small_random_set.csv`, and that every molecule's inputs exist.
   - `DRY=1 bash run.sbatch` prints the commands for one molecule and runs nothing.
3. `crystaf_run_linux.py` is the Linux entry to `../generators/crystaf_run.py`. It runs that driver's own `main()` unchanged, with the same arguments. Only the two hard-coded Windows checkpoint paths are replaced, by `CLARI_MED_CKPT` and `CRYSTAF_CKPT` from the environment. The local driver is not modified.

## Globus transfer (local → Torch), before setup

| local source | size | cluster destination |
|---|---|---|
| `C:/Users/mikem/Projects/mxt_gfn/external_generators/CrystAF/` (whole folder, recursive, including `.git`) | 247 files, 20.6 MB | `/scratch/mk8347/data/day_bench_gen/crystaf/CrystAF/` |
| `C:/Users/mikem/Projects/mxt_gfn/external_generators/crystaf_ckpt/crystaf-uma-rl-seed929-epoch6.pt` | 751,232,863 B | `/scratch/mk8347/data/day_bench_gen/crystaf/ckpt/crystaf-uma-rl-seed929-epoch6.pt` |
| `C:/Users/mikem/.cache/huggingface/hub/models--the-matter-lab--clari/snapshots/dc1377405f85e658d8d2f2cfe8e0da97588510e4/clari-med.ckpt` | 851,459,447 B | `/scratch/mk8347/data/day_bench_gen/crystaf/ckpt/clari-med.ckpt` |

Caption: the three items `setup.sh` asserts, about 1.62 GB in all. The clone is HaCTang/CrystAF at `d63350b1`, with the Clari submodule at `ae1b21ff` (clari 0.1.10) carrying CrystAF's `patches/clari.patch`. The patch touches `clari/evaluation/` only, which is not on the inference path. The MolCrystalFlow submodule is empty and not needed.

`setup.sh` asserts these hashes:

| item | sha256 |
|---|---|
| crystaf-uma-rl-seed929-epoch6.pt | `0d7c382f148836f732bb5062d158faad50f67ef562d36928ca689ad530de8f04` |
| clari-med.ckpt | `14a3922529221d51357a8d6cd46f87ce3076d664a8f9f17363c8445fddd78467` |
| source tree | `b20f1080e42918f73a19bdbb4e086659f14812f5b5c5e050e4be4420ba662c4e` |

The source tree hash covers the 103 `.py` files under `src/crystal_nft` and `CrystalGenModel/clari/clari`, plus both `pyproject.toml` files. It hashes file content, not git status: the Windows checkout has CRLF line endings.

The inputs (`../panel/small_inputs/<mol>/{clari_2,clari_4,clari_8,z_plan}.json, smiles.txt` and `small_inputs/molecules.txt`) arrive with `git pull`. They must be committed and pushed first.

## Cluster command (login node)

```bash
cd /scratch/mk8347/projects/gfn_cond/gfn-diffusion && git pull && bash energy_sampling/eval/day_bench/crystaf_cluster/setup.sh && J=$(sbatch --parsable energy_sampling/eval/day_bench/crystaf_cluster/run.sbatch) && sbatch --dependency=afterok:$J --kill-on-invalid-dep=yes --array=0-3%8 --time=01:00:00 --job-name=crystaf_small energy_sampling/eval/day_bench/crystaf_cluster/run.sbatch
```

The array starts only if the smoke exits 0, which it does only when its molecule's `check.txt` says PASS.
- **Logs:** `/scratch/mk8347/logs/crystaf_smoke-<job>.out` and `crystaf_small-<job>.out`.
- **Verdicts:** the first line of each `<mol>/check.txt`.
- **Rerunning:** resubmitting the same array skips molecules that already passed.

## Settings, cross-checked against `../generators/runs_dec15/crystaf.sh` and `crystaf_run.py`

| setting | cluster value | local value (source) |
|---|---|---|
| driver | `crystaf_run.py` `main()` via `crystaf_run_linux.py` | `crystaf_run.py` (crystaf.sh `RUN`) |
| input | `<mol>/p1gen/clari_{2,4,8}.json` (copied from `small_inputs`) | `$D/p1gen/clari_$z.json` |
| `--device` / `--batch-size` / `--mem-frac` | cuda / 50 / 0.3 | same (crystaf.sh) |
| `--seed` | 1000 × Z = 2000, 4000, 8000 | `$((z * 1000))` |
| NFE, sampler | 32; interval flow-map sampler, power schedule, rho 1 | driver defaults (`--nfe 32`; rho from the table in `main`) |
| precision, weights | FP32 (`--no-bf16`), EMA | driver |
| correctors | none (the driver pops every `CRYSTAF_*` corrector variable; the job also unsets `CRYSTAF_*` and `MEANFLOW_*`) | driver |
| torch threads; OMP/MKL threads | 3 (driver default); 2 | same |
| draws | 142 / 328 / 30 for Z = 2 / 4 / 8, 500 per molecule | the request files (`protocol_p1gen prep`) |

Caption: every flag of the local CrystAF call, with the value the cluster job passes or inherits. The only differences are the checkpoint paths (same bytes, sha256 asserted) and the GPU: an A100 instead of the RTX 5080. With TF32 matmuls (`torch.set_float32_matmul_precision("high")` in Clari), the same seed is not bitwise reproducible across GPUs.

## Output layout (mirrors the local pilot's `p1gen/raw_crystaf`)

Per molecule, `/scratch/mk8347/data/crystal_datasets/day_bench/crystaf/small_dec17/<mol>/` holds:
- `p1gen/clari_{2,4,8}.json`, `p1gen/z_plan.json`, `p1gen/smiles.txt`: the inputs the draws were made from;
- `p1gen/raw_crystaf/z{2,4,8}/cifs/sample_*.cif`, `predictions.parquet`, `config.json`: Clari's own export;
- `logs/crystaf_z{2,4,8}.log`, `logs/status.txt`: the driver log and exit code for each Z;
- `check.txt`.

`gpu_<job>_<task>.csv` sits one level up, one file per task: GPU utilisation and memory every 10 s. The job log ends with the task's mean utilisation.

Back on the PC, per molecule (as in crystaf.sh):
1. `protocol_p1gen collect clari <R>/z2,<R>/z4,<R>/z8 $D/crystaf`, with `<R>` = the transferred `p1gen/raw_crystaf`;
2. then `protocol_refine`.

## Success criterion (`check.txt`, per molecule)

PASS when, for each of Z = 2, 4, 8:
- the driver exited 0;
- requested draws = CIFs written = CIFs holding Z × (atoms per molecule with H, counted with Clari's own RDKit parse) = parquet rows;
- Clari's `config.json` shows n_steps 32, EMA on, bf16 off, batch 50, cuda and the transferred clari-med.ckpt;
- the log shows the CrystAF student swapped in at steps 32, rho 1, EMA.

The table also gives the median cell volume per molecule (a sanity read, with no threshold) and the driver wall time. The job exits 0 only if every molecule passes.

Verified locally:
- the check passes on the pilot's mexcup draws;
- it fails when one CIF is removed;
- `bash -n` passes on both scripts;
- `DRY=1` prints the right commands for the smoke and for array task 3;
- the wrapper's path override reaches the driver module;
- setup steps 6 and 8 pass against the local clone and checkpoints.

## Expected cost (estimates, unverified on Torch)

- **Setup:** about 10–20 min, mostly the torch and nvidia wheels (~3 GB). The venv is about 8 GB, hard-linked with the uv cache.
- **GPU per molecule:** about 1–2 min: three driver calls of about 20–40 s each, including model load. The pilot measured 0.02 GPU-h per molecule on a shared RTX 5080.
- **Per task:** 10 molecules, about 15–20 min. The limit is 1 h; the smoke's is 30 min.
- **Hangs:** each driver call is capped at 30 min by `timeout`.
- **Output:** about 60–100 MB for 19,000 CIFs plus parquets.

## Open risks

- `uv pip install --no-deps` of the frozen list is untested on Linux. A local dry resolution against PyPI found every pinned version with a manylinux x86_64 cp311 or pure-Python wheel, except bibtexparser 1.4.4. That one is a pure-Python sdist, built with setuptools and needing no compiler.
- rdkit 2026.3.1's wheel is manylinux_2_28, so it needs glibc 2.28 or later on the nodes. OXtal's environment already runs rdkit there.
- The editable installs point at `/scratch/mk8347/data/day_bench_gen/crystaf/CrystAF`. Deleting that copy breaks the environment.
- The Globus personal endpoint must be able to read the HF cache path under `C:/Users/mikem/.cache`.
- The `molecules.txt` order decides which molecule the smoke runs (the first line).
