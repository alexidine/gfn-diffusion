# Clari-H, and the missing Clari-M draws, on cluster CPU

Draws, relaxes and scores Clari-H on the 36 scoreable small-tier molecules, and Clari-M on wehyak, yapmei and zasguy (owner,
2026-12-21). `run.sbatch` says what each task does. It uses the CrystAF kit's environment and `../relax_score_cluster/`.

1. Globus, from `D:/crystal_datasets/globus_outbox/clari_dec21/`:
   `clari-huge.ckpt` (3.07 GB) to `/scratch/mk8347/data/day_bench_gen/crystaf/ckpt/`, `benzen_clari-m_z8_local.tar` to
   `/scratch/mk8347/data/crystal_datasets/day_bench/clari_dec21/`.
2. Login node:

```
cd /scratch/mk8347/projects/gfn_cond/gfn-diffusion && git pull && J=$(sbatch --parsable --time=01:00:00 energy_sampling/eval/day_bench/clari_cluster/run.sbatch) && sbatch --dependency=afterok:$J --kill-on-invalid-dep=yes --array=0-35 energy_sampling/eval/day_bench/clari_cluster/run.sbatch
```

3. Verdicts: `clari_dec21/results/<mol>.check.txt`. Local: fetch the archives, then
   `python -m eval.day_bench.relax_score_cluster.merge_back RESULTS RUN --depths 0,500 --tag clari_dec21`.

Time: Clari-H took about 2 h per molecule for 500 draws on 3 local threads (Dec 15 panel); tasks here use 8.
