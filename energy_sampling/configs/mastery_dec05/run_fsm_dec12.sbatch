#!/bin/bash
#SBATCH --time=10:00:00
#SBATCH --array=0-5
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=96G
#SBATCH --cpus-per-task=20
#SBATCH --tasks-per-node=1
#SBATCH --account=torch_pr_226_chemistry
#SBATCH --job-name=fsm12
#SBATCH --output=/scratch/mk8347/projects/gfn_cond/gfn-diffusion/energy_sampling/configs/mastery_dec05/%x_%A_%a.out

# fsm_dec12 (owner 2026-12-12: "Let's try it again, directly, on this core fitting issue"): force (score) matching on
# the STORED rows only, on rcp_dec11's crystal-like iso-kick baseline B, whose stored-row backward error went to ~0
# while 63 of 72 H3-24 basins starved (cores pinned, soft-axis widths unsupervised). Arms: B0 (B again, control), Huber
# norm at force_w_tb 0.3 / 1 / 3 / 10, Huber 1 on 256 rows, Huber 1 on stored + fresh rows, Huber 1 with an MLE force
# term too (its own MLE start), metric norm (true basin widths: oracle diagnostic) at 1. force_rows stored, force_n 64
# unless named. Other levers: tempered fresh draws (q^0.5 / q^0.2 by resampling q's own draws, 25%), reward tempering
# (beta 0.5 -> 1 over 4,500 TB steps), MC-chained store (Metropolis at kT; x1 / x4 refresh), band anchors (Rprop descent
# states; own MLE start) alone and with force matching, and all three free levers combined. Every arm logs the
# starved-anchor sensor. H3-24 and H5, seeds 0-1: 17 configs, 68 runs, index ${TOY_ROOT}/zoo13/index.jsonl (generator:
# D:/crystal_datasets/local_runs/toy_ladder_fsm_dec12/make_index.py). MLE untouched: every arm loads B's shared MLE
# start, copied by globus into ${TOY_ROOT}/zoo13/starts/ from rcp_dec11 BEFORE submitting (zoo.start_path hashes the
# force keys only under an MLE force term), so every run is TB only.
# Termination: a task launches nothing after ZOO_HOURS (4 h); every run stops at its max_minutes (300), so every task
# ends by 4 h + 5 h = 9 h, inside --time 10 h. Resubmitting resumes.
#   cd /scratch/mk8347/projects/gfn_cond/gfn-diffusion && git pull && sbatch energy_sampling/configs/mastery_dec05/run_fsm_dec12.sbatch
#
# mastery_dec05 (owner, 2026-12-04): zoo level 11 (analysis/toy_ladder/zoo.py), "unconditional mastery": a designed TB
# battery on the current best recipe (TB LR 1e-4: 500-step ramp, hold, cosine to 0.1x over the last 1500 of 6000 TB
# steps; adaptive grad clip 2x; live MLE kicks; 2 flow blocks; SOAP, power step + QR refresh every 50, 1-D params on
# Adam). Regular problems U-Base, U-Many, U-Str, U-Dim8, U-Mixed (baseline z000, 2 seeds); hard problems (U-Rot,
# U-RotMany, U-Many64, U-Dim12, U-Dim16, U-Narrow, H1-H4) run when a config line names them in `problems`.
# Configs are queued by hand: lines in ${TOY_ROOT}/zoo11/index.jsonl, written BEFORE submitting (a task reads the
# index once, at its start; lines appended later run on the next submission). If the file is absent, task 0 writes the
# baseline line.
# The array shares one index (ZOO_ARRAY_N = number of tasks): task k launches the queue items at positions i with
# i % n == k (each task prints the index's fingerprint: it must match across tasks). Bounds: no launch after ZOO_HOURS,
# counted from the task's start (a wait for task 0's index counts against it); each run stops itself at its config's
# max_minutes (120-240 min by problem; ZOO_MAX_MIN overrides). So every task ends by ZOO_HOURS + the longest
# max_minutes (19.5 h + 4 h) inside --time; level 12's 18k-step H2 run (L1) is bounded at 7 h, so submit level 12
# with ZOO_HOURS <= 16. Resubmitting resumes: runs with a summary are skipped, including runs that
# stopped at their time bound (delete such a run's directory to rerun it).
# Memory: per-run caps (mem_frac) from zoo.py's formula (2-block runs ~4.5 GB, 12-D / 16-D and hierarchical 6.4-9.1 GB);
# ZOO_MEM_BUDGET = the fraction of the card the running runs' caps may sum to (in queue order: the next run waits
# until its cap fits). Caps are limits, not use: each run's summary.json records peak_mem_gb; resize from it.
# Outputs: ${TOY_ROOT}/zoo11/ (data.json from task 0 every 10 min).
#   cd /scratch/mk8347/projects/gfn_cond/gfn-diffusion && git pull && sbatch energy_sampling/configs/mastery_dec05/run_mastery.sbatch
# Level 12 (owner 2026-12-06; index ${TOY_ROOT}/zoo12/index.jsonl copied up first):
#   cd /scratch/mk8347/projects/gfn_cond/gfn-diffusion && git pull && ZOO_LEVEL=12 ZOO_HOURS=10 sbatch energy_sampling/configs/mastery_dec05/run_mastery.sbatch
module purge 2>/dev/null

IMAGE=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
OVERLAY=/scratch/mk8347/venvs/mxt_container/overlay-50G-10M-copy.ext3
PROJECT_ROOT=/scratch/mk8347/projects/gfn_cond
PYLIBS=/scratch/mk8347/pylibs
WORKDIR=${PROJECT_ROOT}/gfn-diffusion/energy_sampling
BATTERY=${WORKDIR}/configs/mastery_dec05
TOY_ROOT=/scratch/mk8347/data/toy_ladder_fsm_dec12   # fsm_dec12: 68 runs above; ZOO_LEVEL=13; own root; index and starts copied up by globus BEFORE submitting
LOGS=${BATTERY}/joblogs
WORKERS=${WORKERS:-16}
ZOO_HOURS=${ZOO_HOURS:-4}   # no launch after 4 h; runs bounded at 300 min -> every task ends by 9 h < --time 10 h
ZOO_MEM_BUDGET=${ZOO_MEM_BUDGET:-0.95}
ZOO_MAX_MIN=${ZOO_MAX_MIN:-}
LEVEL=${ZOO_LEVEL:-13}   # 12 (owner 2026-12-06): level 11's problems read on averaged weights, isolated evals
A=${SLURM_ARRAY_TASK_ID:-0}
N_TASKS=${SLURM_ARRAY_TASK_COUNT:-6}

for F in analysis/toy_ladder/zoo.py analysis/toy_ladder/zoo_data.py analysis/toy_ladder/run.py analysis/toy_ladder/target.py analysis/toy_ladder/soap.py; do
    if [ ! -f ${WORKDIR}/${F} ]; then echo "FATAL: ${WORKDIR}/${F} is missing -- git pull gfn-diffusion" >&2; exit 1; fi
done
if ! grep -q "if LEVEL in (11, 12, 13, 14):" ${WORKDIR}/analysis/toy_ladder/zoo.py || ! grep -q "ZOO_MEM_BUDGET" ${WORKDIR}/analysis/toy_ladder/zoo.py; then
    echo "FATAL: zoo.py has no level 11/12 / shared array index -- git pull gfn-diffusion" >&2; exit 1
fi
if ! grep -q "final_eval_samples" ${WORKDIR}/analysis/toy_ladder/run.py; then
    echo "FATAL: run.py predates level 12 -- git pull gfn-diffusion" >&2; exit 1
fi
if ! grep -q "def _fresh_level" ${WORKDIR}/analysis/toy_ladder/run.py || ! grep -q "tb_reuse_cap" ${WORKDIR}/analysis/toy_ladder/run.py; then
    echo "FATAL: run.py predates the fresh-only level (a902aa11) / the reuse cap -- git pull gfn-diffusion" >&2; exit 1
fi
if ! grep -q "def _ovf_control" ${WORKDIR}/analysis/toy_ladder/run.py || ! grep -q "parents of the appended rows" ${WORKDIR}/analysis/toy_ladder/run.py; then
    echo "FATAL: run.py predates the store-overfit controller (b3f389d5) -- git pull gfn-diffusion" >&2; exit 1
fi
if ! grep -q "replay_max_age" ${WORKDIR}/analysis/toy_ladder/run.py || ! grep -q "rp_gap_floor" ${WORKDIR}/analysis/toy_ladder/run.py; then
    echo "FATAL: run.py predates the replay age ceiling / replay-gap tether -- git pull gfn-diffusion" >&2; exit 1
fi
if ! grep -q "ovf_target_rel" ${WORKDIR}/analysis/toy_ladder/run.py || ! grep -q "replay_cap_auto" ${WORKDIR}/analysis/toy_ladder/run.py || ! grep -q "ovf_sensor_every" ${WORKDIR}/analysis/toy_ladder/run.py; then
    echo "FATAL: run.py predates the relative thresholds / auto replay store / sensor subsample (8ec6d47f) -- git pull gfn-diffusion" >&2; exit 1
fi
if ! grep -q "wide_frac" ${WORKDIR}/analysis/toy_ladder/run.py || ! grep -q "tb_beta0" ${WORKDIR}/analysis/toy_ladder/run.py || ! grep -q "store_chain" ${WORKDIR}/analysis/toy_ladder/run.py || ! grep -q "anchor_sensor" ${WORKDIR}/analysis/toy_ladder/run.py || ! grep -q "anchor_src" ${WORKDIR}/analysis/toy_ladder/run.py; then
    echo "FATAL: run.py predates the dec12 levers (tempered draws, reward tempering, chained store, anchor sensor, band anchors) -- git pull gfn-diffusion" >&2; exit 1
fi
if ! grep -q "a TB-only force setting shares the start" ${WORKDIR}/analysis/toy_ladder/zoo.py; then
    echo "FATAL: zoo.py predates the TB-only force start sharing -- git pull gfn-diffusion" >&2; exit 1
fi
for S in 88543a33f51c 54fe5b25232a 75bf64f0d00c 302bde8a5b7a; do
    if [ ! -f ${TOY_ROOT}/zoo13/starts/${S}.pt ]; then
        echo "FATAL: ${TOY_ROOT}/zoo13/starts/${S}.pt is missing (rcp_dec11 B's MLE start, copied up by globus before submitting)" >&2; exit 1
    fi
done
if [ ! -f ${TOY_ROOT}/zoo${LEVEL:-13}/index.jsonl ]; then
    echo "FATAL: ${TOY_ROOT}/zoo13/index.jsonl is missing (copied up by globus before submitting)" >&2; exit 1
fi
mkdir -p ${LOGS} ${TOY_ROOT}
J=${LOGS}/mastery_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID}}_${A}

export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_pipe_${SLURM_JOB_ID}
export CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log_${SLURM_JOB_ID}
mkdir -p ${CUDA_MPS_PIPE_DIRECTORY} ${CUDA_MPS_LOG_DIRECTORY}
if command -v nvidia-cuda-mps-control >/dev/null 2>&1 && nvidia-cuda-mps-control -d; then MPS=on; else
    MPS=off; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; fi
GPU_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | awk '{printf "%.1f", $1 / 1024}')
{ nvidia-smi -L; echo "zoo level ${LEVEL}  array task ${A} of ${N_TASKS}  MPS: ${MPS}  workers ${WORKERS}  summed caps <= ${ZOO_MEM_BUDGET} of the card  card ${GPU_GB} GB  stop launching after ${ZOO_HOURS} h  per-run bound ${ZOO_MAX_MIN:-config}"
  echo "gfn-diffusion $(git -C ${PROJECT_ROOT}/gfn-diffusion rev-parse HEAD 2>&1)"
} > ${J}.info 2>&1
epilogue() { if [ "${MPS}" = "on" ]; then echo quit | nvidia-cuda-mps-control 2>/dev/null; fi; }
trap epilogue EXIT TERM

INNER=${J}_inner.sh
{
    echo 'source /ext3/env.sh'
    echo "export PYTHONPATH=${WORKDIR}:${PROJECT_ROOT}/gfn-diffusion:${PYLIBS}:\$PYTHONPATH"
    echo "export TOY_ROOT=${TOY_ROOT} ZOO_LEVEL=${LEVEL} ZOO_ARRAY=${A} ZOO_ARRAY_N=${N_TASKS} ZOO_HOURS=${ZOO_HOURS} ZOO_GPU_GB=${GPU_GB} ZOO_MEM_BUDGET=${ZOO_MEM_BUDGET} ZOO_MAX_MIN=${ZOO_MAX_MIN} ZOO_FAST=${ZOO_FAST:-0} ZOO_SHARE_MLE=${ZOO_SHARE_MLE:-1} ZOO_OMP=1 PYTHONUNBUFFERED=1"
    echo "cd ${WORKDIR}/analysis/toy_ladder"
    # every import the runs need, before any work: a missing package costs seconds and names itself
    echo "python -c 'import torch, numpy, zoo, zoo_data, run, soap; assert torch.cuda.is_available()' || { echo 'FATAL: an import fails in this container' >&2; exit 1; }"
    echo "nvidia-smi dmon -s um -d 60 > ${J}_dmon.log 2>&1 & DMON_PID=\$!"
    # the dashboard's data (the shared index), from task 0 only, every 10 min and once at the end
    echo "DATA_PID=; if [ ${A} -eq 0 ]; then ( while true; do sleep 600; CUDA_VISIBLE_DEVICES=-1 python zoo_data.py --out ${TOY_ROOT}/zoo${LEVEL}/data.json > ${J}_data.log 2>&1; done ) & DATA_PID=\$!; fi"
    echo "python -u zoo.py run --jobs ${WORKERS}; RC=\$?"
    echo "kill \${DATA_PID} \${DMON_PID} 2>/dev/null"
    echo "if [ ${A} -eq 0 ]; then CUDA_VISIBLE_DEVICES=-1 python zoo_data.py --out ${TOY_ROOT}/zoo${LEVEL}/data.json; fi"
    echo 'exit ${RC}'
} > ${INNER}

set -o pipefail
srun singularity exec --nv \
    --overlay ${OVERLAY}:ro \
    --bind ${PROJECT_ROOT}:${PROJECT_ROOT} \
    --bind /scratch/mk8347/data:/scratch/mk8347/data \
    --bind ${PYLIBS}:${PYLIBS} \
    --bind /tmp:/tmp \
    --pwd ${WORKDIR} \
    ${IMAGE} \
    /bin/bash ${INNER} 2>&1 | tee ${J}.log
