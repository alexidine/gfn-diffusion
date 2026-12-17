# SALA on Torch: small-tier raw draws (prepared 2026-12-17, not yet run)

This kit generates SALA's raw draws for the 38 molecules of the day_bench small tier on Torch, one A100 per molecule. It only generates. The draws come back to the local PC by Globus, where the conformer is fitted (`eval/day_bench/conformer_fit.py`), relaxed and scored as before.

The spec is the local run: `../generators/sala_run.py`, called by the SALA loop in `../generators/runs_dec15/gpu2.sh`. The layout follows the OXtal kit (`../oxtal/`).

## Files

1. `setup.sh` builds the environment once, on a login node. It compiles nothing. Its steps:
   - asserts that the transferred clone is at `9caf868a` with clean tracked files, and that the checkpoint has the right size and sha256;
   - installs uv 0.13.16 and CPython 3.11.9;
   - creates `venv/` from the local venv's pinned package list, adapted for Linux (see "Environment");
   - checks every pin and the imports, and runs SALA's SMILES conditioning on CPU.

   It writes `setup.log`, `requirements_linux.txt`, `env_freeze.txt` and finally `setup.done` under `/scratch/mk8347/projects/gfn_cond/sala/`.
2. `run.sbatch` runs one molecule per array task (A100, 1 h, 32 GB, 4 CPUs). For that molecule it runs four `sala_run.py` processes, one per space group, then writes `check.txt`. `SMOKE=1` gives the smoke run: the first molecule of the list, 4 draws per space group, 20 min. `DRY=1` prints one molecule's commands and touches nothing.
3. `sala_run.py` is the Linux copy of `../generators/sala_run.py`. It makes the same `sala.predict.predict` call. It differs in two ways only:
   - the checkpoint path is a sixth argument;
   - there is no `set_per_process_memory_fraction(0.3)` (the job owns its GPU).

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
cd /scratch/mk8347/projects/gfn_cond/gfn-diffusion && git pull && bash energy_sampling/eval/day_bench/sala_cluster/setup.sh && J=$(sbatch --parsable --export=ALL,SMOKE=1 --time=00:20:00 --job-name=sala_smoke energy_sampling/eval/day_bench/sala_cluster/run.sbatch) && sbatch --dependency=afterok:$J --kill-on-invalid-dep=yes --array=0-$(( $(grep -c . energy_sampling/eval/day_bench/panel/small_inputs/molecules.txt) - 1 ))%8 --job-name=sala_small energy_sampling/eval/day_bench/sala_cluster/run.sbatch
```

The array range comes from `panel/small_inputs/molecules.txt`: 0-37 for 38 lines, and it follows the list if molecules are dropped. Task i runs line i+1.

The array starts only if the smoke exits 0, and the smoke exits 0 only if its `check.txt` reads PASS. If the smoke fails, the array is cancelled. If setup fails, it prints `FATAL ...` and nothing is submitted.

- Job logs: `/scratch/mk8347/logs/sala_smoke-<jobid>.out` and `sala_small-<jobid>.out`.
- Verdicts: line 1 of `<out>/<mol>/check.txt`.

To rerun one molecule: `sbatch --export=ALL,MOL=<refcode> energy_sampling/eval/day_bench/sala_cluster/run.sbatch`. It resumes from the space groups that are not yet complete.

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
| GPU memory cap | none (local: 30% of a shared 16 GB GPU) | dropped on purpose |

## Output (per molecule)

The output goes to `/scratch/mk8347/data/crystal_datasets/day_bench/sala/small_dec17/<mol>/`; the smoke writes to `.../sala/smoke_dec17/<mol>/`.

- `p1gen/raw_sala/sg{2,14,19,61}/` holds what `predict` writes: `generated/smiles_target/sample_###.cif`, `generated_results.pt`, `input.json`, `manifest.json` and `summary.json`. This is the local layout. Locally, `conformer_fit <mol>/p1gen/raw_sala <mol>/sala <conformer.xyz>` reads every CIF under it recursively.
- `logs/` holds:
  - `sala_sg<g>.log`, as locally;
  - `sala_task.log`;
  - `sala_sg_status.txt` (space group, exit code, wall time);
  - `sala_gpu.csv` (GPU utilisation and memory every 10 s).
- `check.txt` is the verdict file.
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

- **GPU time:** locally, 0.49 h per molecule at 15–30% of a shared GPU. At most about 19 A100-hours for 38 molecules, and about 2.5 h of wall time with 8 tasks at once. `--time=01:00:00` per task is 2× the local figure.
- **GPU use:** SALA samples one draw per forward pass (about 3 s per 24-step draw locally), so each A100 will be lightly used. `sala_gpu.csv` will show by how much.
- **Smoke run:** under 10 min.
- **Disk:**
  - the venv: about 6–8 GB (torch plus its CUDA libraries);
  - the output: about 6 MB per molecule locally, about 0.25 GB for all 38.

## Verified here (2026-12-17)

- `bash -n` on both scripts.
- `DRY=1` printed the expected commands for array task 0, for the smoke, and for a molecule without a SMILES file (a placeholder is printed). These used a fake checkout in the scratchpad with CRLF `molecules.txt` and `smiles.txt`; the `\r` was stripped.
- An out-of-range task and a run with no index both stop with `FATAL`.
- The `check.txt` code, run on the local pilot output (`artifacts/generator_scouting_oct19/pilot_dec15/{mexcup,fowbau,dunven}/p1gen/raw_sala`), gave PASS with 500/500 draws. With one draw count changed, it gave FAIL.
- The pin check in `setup.sh`, run against the local venv, found all 74 pins at their versions.

## Unverified points

- Whether `uv pip install` with `--index-strategy unsafe-best-match` resolves the pinned set on Linux without conflict.
- Whether Torch's driver runs torch 2.11 cu128. OXtal's cu128 torch 2.10 ran on Torch A100s, so it probably does.
- Whether git on the cluster sees the Windows-transferred clone as clean. The working tree has CRLF line ends, and `core.autocrlf=true` is passed so that only content is compared. If the check fails anyway, the scripts stop with `FATAL`; they do not run modified code.
- The A100 speed per draw. The 1 h limit assumes it is no slower than the local shared GPU.
