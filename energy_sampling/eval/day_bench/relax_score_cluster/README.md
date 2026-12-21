# Relaxing and scoring the published samplers' draws on cluster CPU

Kit for the Day benchmark's small tier (owner, 2026-12-20: this work moves off the local machine). It relaxes the raw
draws CrystAF-UMA, MolCrystalFlow, Packora-L and SALA left on Torch and scores them, with the Clari-M draws already
relaxed locally, against the same reference minima and with the same settings as the local run. 36 molecules: the 38 of
`panel/small_random_set.csv` without ethlen and kemzil, whose reference minima do not rebuild.

| file | what it does |
|---|---|
| `pack.py` | local: writes `inputs.tar` (reference conformers as JSON, relaxed reference minima, relaxations already finished) |
| `run.sbatch` | one CPU job per molecule (8 CPUs, 48 GB, 4 h limit); without an array index it is the smoke |
| `molecule.sh` | one molecule: collect, relax the four samplers at once (2 threads each, two attempts), score, pack |
| `merge_back.py` | local: unpacks the results and merges the scores into the run, keeping the old score file |

The cluster has no CSD licence, so `day_landscape.load_reference` accepts `saved:<json>`, a reference conformer saved
where the CSD is (`save_reference`). Nothing else in the protocol differs.

## Run

1. Local: `python -m eval.day_bench.relax_score_cluster.pack RUN D:/crystal_datasets/globus_outbox/relax_score_dec20/inputs.tar`,
   then Globus to `/scratch/mk8347/data/crystal_datasets/day_bench/relax_score_dec20/inputs.tar`.
2. Login node:

```
cd /scratch/mk8347/projects/gfn_cond/gfn-diffusion && git pull && git -C ../MXtalTools pull && J=$(sbatch --parsable energy_sampling/eval/day_bench/relax_score_cluster/run.sbatch) && sbatch --dependency=afterok:$J --kill-on-invalid-dep=yes --array=0-35 energy_sampling/eval/day_bench/relax_score_cluster/run.sbatch
```

   The smoke is the first molecule in full, after relaxing 24 draws the local run also relaxed: raw energies must agree to
   0.01 kJ/mol and relaxed ones to 0.05 kJ/mol (medians). If it fails, the array is cancelled.
3. Verdicts: `results/<mol>.check.txt` (first word PASS or FAIL). Resubmitting the array redoes only molecules without PASS.
4. Local: fetch `results/*.tar.gz` by Globus, then `python -m eval.day_bench.relax_score_cluster.merge_back RESULTS RUN`.
