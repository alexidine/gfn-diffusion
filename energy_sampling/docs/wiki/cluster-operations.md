# Cluster operations

*Drift: **C** (code-bound). Verified against commit `78de930`, 2026-10-04; the figure-cadence paragraph verified 2026-10-28 against commit `03b94c74` with uncommitted working-tree changes. Sources at the end.*

A *battery* is a directory under `configs/` holding one YAML file per *arm*, a tab-separated index, and one SLURM submission script. This page is about what that directory contains once written, how it reaches the cluster, and what the cluster does with it. How the YAMLs are derived from the canonical config is [battery-generation](battery-generation.md); what a checkpoint holds is [checkpoints-and-resume](checkpoints-and-resume.md).

## The submission artefacts

A generator writes three things beside its arm YAMLs: `joblogs/` with a `.gitkeep` inside it, an index, and `submit_<battery>.sbatch`. The `.gitkeep` text says it ships the directory to the cluster because SLURM cannot create the directory named in `--output`.

The script is formatted from one template, `configs/final_sep19/make.py::SBATCH`, among whose substituted fields are the battery name, the tag, the wall time, the last array index, the leg letter and the seed block. The leg letter names the index the script reads, `INDEX_<leg>.tsv`; `configs/final_sep19/make.py` formats the template once per leg, writing `INDEX_a.tsv` and `INDEX_b.tsv` beside `submit_final_sep19_a.sbatch` and `submit_final_sep19_b.sbatch`. The header, each directive beside the value the template wrote into one battery's script:

| directive | value in `configs/prod_sep20/submit_prod_sep20.sbatch` |
|---|---|
| `--time` | `2-00:00:00`, from `configs/final_sep19/make.py::WALL` |
| `--gres` | `gpu:a100:1` |
| `--mem`, `--cpus-per-task`, `--tasks-per-node` | `48G`, `8`, `1` |
| `--array` | `0-7`, written as `0-{last}` with `last` the arm count minus one |
| `--account`, `--job-name` | `torch_pr_226_chemistry`, the battery tag (`p20`) |
| `--output` | an absolute cluster path into the battery's `joblogs/`, named `%x_%A_%a.out` |
| `--mail-user`, `--mail-type` | the owner's address, `END,FAIL` |

The array index is a *row* selector, not an arm name: `ROW=$((SLURM_ARRAY_TASK_ID + 2))` indexes `INDEX_a.tsv` past its header, and `awk` pulls the arm name, the warm-start source arm, the prior filename and the prior's byte size out of that row. A comment in the generated file states that `--array` is rewritten by `make.py`.

Paths are absolute and cluster-side throughout: `configs/mle_w3_sep16/make.py::CLUSTER_CKPTS` and `::CLUSTER_DATA` are the two roots, and `::_scan_local_paths` raises at generation time on any config string beginning `c:`/`d:` or containing a backslash.

## What the script does before `train.py` runs

Each array task, in order:

1. **Sentinel.** If `{CKPTS}/{ARM}.dead` exists, the task prints that the arm aborted UNRECOVERABLE on an earlier leg and exits 0.
2. **Cross-repo guards.** It greps `MXtalTools/mxtaltools/common/sym_utils.py` for `MONO_CLASS`, exiting `FATAL` if absent, and branches on which of three states that file is in to decide whether to export `MXT_NIGGLI_TRICLINIC=1` ([cell-fundamental-domains](cell-fundamental-domains.md)).
3. **Data guard.** `stat -c %s` on the prior file must equal the byte count in the index row.
4. **Resume or seed.** Three branches, tested in this order. With `CK_STEP=<N>` in the environment, the arm's own `{CKPTS}/*{ARM}_*_step<N>.pt` archive, where anything other than exactly one match is `FATAL` and so is a match with no `_buffers.pt` sidecar beside it. Otherwise the newest `{CKPTS}/*{ARM}_*_running.pt` if one exists. Otherwise the seed block the generator substituted, after which the script sets `WO=true`; the other two branches leave `WO=false`. `configs/final_sep19/make.py::SEED_A`, the block in `configs/prod_sep20/submit_prod_sep20.sbatch`, takes the source arm's `*_best.pt`, where anything other than exactly one match is `FATAL`. `configs/final_sep19/make.py::SEED_B` takes the source arm's newest `_step<N>.pt` archive, `FATAL` when none exists, or with `SRC_RUNNING` set in the environment the source arm's `_running.pt`, `FATAL` on anything other than exactly one match; each is `FATAL` without its buffers sidecar beside it.
5. **Prior model.** `PM=null` on every leg, with the printed line `prior model <- null (anchors-only churn; never loaded)`.
6. **Substitution.** `sed` replaces `WARM_CHECKPOINT_PLACEHOLDER` with the chosen checkpoint's basename, `PRIOR_MODEL_PLACEHOLDER` with `PM` and `WEIGHTS_ONLY_PLACEHOLDER` with `WO`, writing a *resolved* YAML into `joblogs/`; a surviving placeholder is `FATAL`. An arm YAML that holds the third placeholder as its `cfg:load_weights_only` value gets `true` on its seeded first launch and `false` on every resume and every `CK_STEP` restart. `configs/prod_sep20/submit_prod_sep20.sbatch` as it sits in the tree carries the first two substitutions and not the third.

The launch is `srun singularity exec --nv` with a read-only overlay, two `--bind` mounts, `--pwd` at `energy_sampling`, `PYTHONPATH` prefixed with both repository roots, an inline `python -c` that imports `mxtaltools.common.sym_utils` and asserts `getattr(s, 'NIGGLI_TRICLINIC', True)`, and `python -u train.py --config ${RESOLVED}`, piped through `tee` into `joblogs/<arm>_<jobid>.trainlog`. After the pipe, `grep -q UNRECOVERABLE` on that log creates the `.dead` sentinel.

## The conformer script

`configs/conformer_cond/make.py::conformer_template` derives the conformer route's script from the same template, with four substitutions. Each is refused unless its span occurs exactly once in `configs/final_sep19/make.py::SBATCH`.
- The two index reads of the prior (columns 5 and 6) become one read of column 5 into `RDKIT`, the RDKit version the condition sets were built under.
- The block from the `MONO_CLASS` grep through the prior byte check becomes `conformer_cond/make.py::DATA_GUARD`. It sets `NIG_EXPORT` empty and exits `FATAL` when `RDKIT` is empty. It loops over the (path, bytes, sha256) triples from column 6 of the index row, comparing `stat -c %s` of each file under `DATA` with its recorded size and, when the size matches, `sha256sum` with its recorded hash. It exits `FATAL` before `srun` when the row holds no triple, and names every mismatched file.
- The inline `NIGGLI_TRICLINIC` assertion becomes an assertion that `rdkit.__version__` equals `RDKIT` and that RDKit's `AllChem` carries `MMFFGetMoleculeForceField`, followed by an import of `mxtaltools.conformers.builder`. It runs inside the container, where a failure exits the task before `conformer_modeller.py` starts.
- The launch becomes `python -u conformer_modeller.py --config ${RESOLVED}`.

Its seed block, `conformer_cond/make.py::SEED_FRESH`, sets `CK=null`, so a first launch substitutes `null` for `WARM_CHECKPOINT_PLACEHOLDER`. A resubmit takes the template's own branches: the arm's `_running.pt` when one exists, or `_step<N>.pt` under `CK_STEP=<N>`. The arm config carries `load_weights_only: false`, so each of these is a full load. The RESUME and CK_STEP globs and the `<arm>.dead` sentinel match on the arm name, which ends in `conformer_cond/make.py::arm_digest` ([battery-generation](battery-generation.md)), so they find only files written under this exact arm. `tests/config/test_conformer_battery.py` runs the rendered script under bash against a fake project, data and checkpoint tree with `srun` and the SLURM tools replaced by shims. The legs it runs are a first launch, a resume, a regenerated arm beside the old arm's `_running.pt` and `<arm>.dead`, a `CK_STEP` restart with and without its sidecar, an ambiguous `CK_STEP` match, a file of the wrong size, a file of the right size with other bytes, an index row with no artifact, and the `<arm>.dead` sentinel.

## Two repositories, both at the intended commit

`PYTHONPATH` is set to `${PROJECT_ROOT}/MXtalTools:${PROJECT_ROOT}/gfn-diffusion`, so the arm imports from two working copies pulled independently. The generator reads its base config from `git show HEAD:energy_sampling/configs/mk_dev.yaml` (`configs/final_sep19/make.py::committed_mk_dev`) and warns with the output of `configs/mle_w3_sep16/make.py::dirty_files`, which lists `configs/mk_dev.yaml` and every modified or untracked `.py` outside `configs/`, `tests/` and `SCRATCH/`. The `MONO_CLASS` grep and the inline `NIGGLI_TRICLINIC` command both read the *second* repository's working copy, and a failure of either exits the task before the step loop begins. `mxtaltools/common/sym_utils.py` in the sibling repository defines no `NIGGLI_TRICLINIC` attribute and raises `RuntimeError` at import when `MXT_NIGGLI_TRICLINIC` is set, so against that file the assertion reads its default `True` and the command fails only when the import fails.

## wandb logging

`train.py::Modeller.train` opens `wandb.init(project="GFN Energy", config=..., name=self.run_name, tags=...)` with no `mode` argument; the tags are `cfg:tag`, plus `smoke` when `cfg:smoke` is true, so the mode comes from the environment and nothing in the submission script sets it. Outside `tests/`, `WANDB_MODE` is assigned in four files of the repository, each to `disabled`: `bench/calibrate_noise.py`, `tierc_smoke.py` in the environment of the subprocess it launches, and `eval/conformer_logz_check.py` and `eval/conformer_model_eval.py` by `os.environ.setdefault`.

`train.py::Modeller._log_metrics` catches every exception from `wandb.log`, prints on the first of each run of consecutive failures, publishes the cumulative count as `run/log_failures`, and raises after `train.py::Modeller._MAX_LOG_FAILURES` (200) consecutive failures. The comment beside the batch-controller series in `train.py::Modeller.ten_step_reporting` states that wandb uploads no console log at all for a run left in state `crashed`, while history series survive a hard kill.

The evaluation block in `train.py::Modeller.train` runs when the step is a positive multiple of `cfg:eval_period`, at step 50, and when the stage controller's `request_eval` flag is set, and `train.py::Modeller.figs_due` gates `do_figs` inside it: figures fire on an evaluation whose step is a multiple of `cfg:figs_every_n_evals` times `cfg:eval_period` (canonical 2 and 250), and on every pulled-forward evaluation. `configs/prod_sep20/p20_mip_n5.yaml` sets the step period `cfg:figs_period` 1000 against an `cfg:eval_period` of 500; off the conformer route that key is retired, `config_invariants.py::step_cadence_keys_are_retired` reports it as an `ERROR` and `train.py::Modeller.init_gfn` raises on it. `utils.py::_report_config_invariants` prints violations at load without raising; its docstring records 47 of 2,244 configs in the tree with a non-multiple `figs_period`.

## What a live log looks like

The step loop is `trange(init_step, self.args.epochs + 1)`, and tqdm rewrites one line with a carriage return, so a `cat` of the `.out` file shows the bar parked at the last completed iteration whether or not the process is still stepping. Two code paths advance that bar while the run makes no progress: a non-finite-gradient streak, which returns before the optimizer steps and aborts only at `cfg:nonfinite_abort_streak` consecutive steps, and the rewind loop, which reloads state and continues. Both end in `train.py::FrozenTrainingState` with a message beginning `UNRECOVERABLE`, the string the submission script greps for.

Artefacts with independent clocks sit beside the log. `joblogs/<arm>_<jobid>.info` is written once at start from `nvidia-smi -L`, `scontrol show job` and the node list. `joblogs/<arm>_<jobid>_smi.csv` is an `nvidia-smi --query-gpu=... -l 10` sidecar started under `stdbuf -oL` before `srun` and killed in an `EXIT`/`TERM` trap, so its mtime advances every ten seconds for as long as the *job* exists, independent of the Python process. The same trap writes `joblogs/<arm>_<jobid>_sacct.txt`. `train.py::Modeller.vram_ledger` prints at named points through initialization.

## The occupancy reading and the cancellation

Two occupancy readings exist, sampled on different clocks. In-process, a daemon thread started by `train.py::Modeller._start_gpu_util_thread` samples every `cfg:gpu_util_sample_period_s` seconds, and `train.py::Modeller._gpu_util_mean` returns the trailing means that `train.py::Modeller.ten_step_reporting` publishes as `gpu/util_recent` over `cfg:gpu_util_window_s` and `gpu/util_policy` over `cfg:gpu_util_policy_window_s`; a window with fewer than five samples, or spanning less than `train.py::_UTIL_MIN_SPAN_S` (60 s), returns `None`, which is absence of a reading. `train.py::Modeller._announce_gpu_util_source` prints once which sensor answered and which card it read: `torch.cuda.utilization()` reads the already-remapped current device, while the `nvidia-smi` fallback selects a row of a node-wide table and does the `CUDA_VISIBLE_DEVICES` remap itself (`gpu_guard.py::_visible_index`).

Out of process, wandb's `system.gpu.0.gpu` stream and the `_smi.csv` sidecar sample on a wall clock that knows nothing about the training loop. The comment at the publication site records that the scheduler judges the out-of-process number, not `gpu/util_policy`, and `cfg:gpu_util_policy_window_s` defaults to 7200 s to match the window the cancellation is averaged over. The cancellation line on a trailing device-utilisation mean of about two hours is **[calibration, prod_sep02, 2026-09-07]** 54 to 55 percent. Utilisation multiplied by step time is a per-run constant across that run's fast and slow regimes to within **[calibration, prod_sep02, 2026-09-07]** 5 to 9 percent coefficient of variation. What the percent itself measures is [gpu-occupancy](gpu-occupancy.md); reading a kill off a log is [failure-signatures](failure-signatures.md).

## Multi-leg jobs

`--time` bounds a single leg: an arm needing more than one leg is continued by resubmitting the same file, whose resume branch then finds `*{ARM}_*_running.pt` and substitutes `false` for `WEIGHTS_ONLY_PLACEHOLDER`. A resubmission with `CK_STEP=<N>` in the environment takes the arm's `_step<N>.pt` archive and its frozen buffers sidecar in place of the `_running.pt`. `cfg:epochs` bounds the absolute step counter, so a leg whose restored step already exceeds it runs zero iterations and exits through the finish path. Buffers ride in a sidecar written at eval cadence, so a leg restores buffers up to `cfg:eval_period` steps staler than its weights ([checkpoints-and-resume](checkpoints-and-resume.md)).

Resubmission is per array, not per arm: the same `--array=0-{last}` range re-enters every row, and the only per-arm suppression is the `.dead` sentinel.

## Owner choices

*No owner decision recorded yet. Three buckets: bullets bitten, design choices, priorities.*

## Config keys

`cfg:run_name`, `cfg:tag`, `cfg:smoke`, `cfg:epochs`, `cfg:eval_period`, `cfg:figs_period`, `cfg:figs_every_n_evals`, `cfg:checkpoints_dir`, `cfg:checkpoint_name`, `cfg:prior_model_name`, `cfg:load_weights_only`, `cfg:nonfinite_abort_streak`, `cfg:gpu_util_window_s`, `cfg:gpu_util_sample_period_s`, `cfg:gpu_util_policy_window_s`.

Code: `train.py::Modeller.train`, `._log_metrics`, `._MAX_LOG_FAILURES`, `._start_gpu_util_thread`, `._sample_gpu_util`, `._gpu_util_mean`, `._gpu_util_capacity`, `._announce_gpu_util_source`, `.vram_ledger`, `.ten_step_reporting`; `train.py::_UTIL_MIN_SPAN_S`, `train.py::FrozenTrainingState`; `gpu_guard.py::_visible_index`; `utils.py::_report_config_invariants`; `config_invariants.py::check`, `::figs_period_fires`, `::step_cadence_keys_are_retired`; `train.py::Modeller.figs_due`, `::Modeller.init_gfn`; `configs/final_sep19/make.py::SBATCH`, `::SEED_A`, `::SEED_B`, `::WALL`, `::committed_mk_dev`; `mxtaltools/common/sym_utils.py::MONO_CLASS`; `configs/conformer_cond/make.py::conformer_template`, `::render_sbatch`, `::DATA_GUARD`, `::SEED_FRESH`, `::arm_digest`; `configs/mle_w3_sep16/make.py::dirty_files`, `::_scan_local_paths`, `::CLUSTER_CKPTS`, `::CLUSTER_DATA`; `configs/prod_sep20/submit_prod_sep20.sbatch`, `configs/prod_sep20/INDEX_a.tsv`, `configs/prod_sep12/submit_prod_sep12.sbatch`.

## Could be tooling

Several of the checks above are string comparisons a script could make before anything is submitted. A preflight could resolve each index row the way the script does and report what it would find: which checkpoint the glob selects and whether it is ambiguous, whether the prior file's size matches, whether a placeholder survives. A two-repository commit stamp could go in the resolved YAML, so the pair of HEADs behind a wandb run is readable from the run.

## Sources

The code above, read at the stamped commit, `configs/conformer_cond/make.py` and `tests/config/test_conformer_battery.py` among it; `mxtaltools/common/sym_utils.py` in the sibling repository; `configs/prod_sep20/` and `configs/prod_sep12/` as written in the tree at that commit; the canonical config's evaluation and occupancy blocks; `docs/reading_runs.md` section 8; `configs/prod_sep02/analysis/low_util_cancellation/REPORT.md` for the two tagged calibrations. Memory files located the code and were not used as evidence: project_cluster_push_and_submit_workflow, feedback_live_log_looks_like_a_dead_job, project_low_util_kill_is_node_contention_gpu_busy_constant, project_prod_sep02_battery, project_prod_sep12_phase2_from_mle09_best, feedback_cluster_eval_fig_periods, project_epochs_is_absolute_and_resumes_can_start_past_it.
