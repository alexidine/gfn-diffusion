# Published-generator drivers for the Day benchmark

What made each sampler's 500 draws per molecule in the panel run of 15-16 Dec 2026. The drivers and run scripts were
copied here from the gitignored pilot folder (`artifacts/generator_scouting_oct19/pilot_dec15/`) on 16 Dec 2026.
The only change: driver paths in `runs_dec15/gpu2.sh` and `runs_dec15/crystaf.sh` point at this folder.
Every path in `runs_dec15/env.sh` is a local Windows path (venvs, clones, checkpoints), so the scripts are a record
of the commands, not a portable launcher.

## Per generator

Caption: how each sampler was run, as the run scripts in `runs_dec15/` call it. "Cell plan" is how the 500 draws per
molecule are split: P1 generators by molecules per cell (2/4/8 = 142/328/30 draws, CSD frequency, from
`protocol_p1gen`); space-group samplers over P-1/P2_1/c/P2_1 2_1 2_1/Pbca (101/248/119/32, CSD weights). "Fit" is
whether Day's rigid conformer is fitted onto the generator's heavy atoms (`eval/day_bench/conformer_fit.py`) before
relaxation; otherwise `protocol_refine` substitutes the conformer itself.

| sampler | driver | settings | cell plan | fit | script |
|---|---|---|---|---|---|
| ours (long_f30) | `eval/day_bench/protocol_model.py` | T 2.5, CSD space-group weights | space groups | no | `gpu.sh`, `many.sh` |
| Clari-M, Clari-H | `clari` CLI from the Clari venv | batch 25, CPU, 3 threads, seed 1000 z | P1, 2/4/8 | no | `clari.sh` |
| MolCrystalFlow | `molcrystalflow_gen.packing_gen` | `--axis_flip`, omc25-mcf checkpoint, GPU | P1, 2/4/8 | no | `gpu.sh` |
| CrystAF-UMA | `crystaf_run.py` | NFE 32, interval flow-map sampler, FP32, EMA, no correctors, batch 50 | P1, 2/4/8 | no | `crystaf.sh` |
| PackFlow | `packflow predict` CLI | packflow-pa, 100 steps, temperature 1.0, CPU | P1, 2/4/8 | yes | `packflow.sh` |
| SALA | `sala_run.py` | Flow-2M, 24 steps, Z' = 1, GPU | space groups | yes | `gpu2.sh` |
| Packora-L | `packora_run.py` | README API defaults: EMA, EDM-Heun 200 steps, one sample per call | P1, 2/4/8 | no | `gpu2.sh` |
| random search | `eval/day_bench/protocol_random.py` | four groups, same split as ours | space groups | no | earlier per-molecule pilot run (`<mol>.log` in the pilot folder), not in `runs_dec15` |
| OXtal | `../oxtal/` (cluster kit) | 200 steps, 30 copies per cluster, one sample per seed | cluster, no cell | planned | `../oxtal/smoke.sbatch` |

## Windows notes

`packora_run.py` carries three runtime fixes for Windows (no Triton kernels; a temp-file handle; openbabel dropped).
Its NOTES are in the pilot folder (`smoke_packora/NOTES.md`). A Linux install needs none of them.
