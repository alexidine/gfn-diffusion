"""The generator inputs of every small-tier molecule in one tracked folder, for runs off this PC (the Torch cluster):
``eval/day_bench/panel/small_inputs/<mol>/`` holds what ``protocol_p1gen prep`` writes (smiles.txt, conformer.xyz,
clari_{2,4,8}.json, z_plan.json) for Day's own rigid conformer (``day_landscape.day_conformer_spec``: the lowest
FIT+DMA structure, the conformer the local run's ``ref_all/conformer.txt`` names), and ``molecules.txt`` lists the
molecules in ``small_random_set.csv`` order (array index = line number - 1).

usage (licensed CSD Python API): python -m eval.day_bench.panel.make_small_inputs FITDMA_DIR
"""
import csv
import os
import subprocess
import sys

from eval.day_bench.day_landscape import day_conformer_spec, landscape

HERE = os.path.dirname(os.path.abspath(__file__))


def main(fitdma):
    out = os.path.join(HERE, 'small_inputs')
    mols = [r['refcode'] for r in csv.DictReader(open(os.path.join(HERE, 'small_random_set.csv')))]
    os.makedirs(out, exist_ok=True)
    for m in mols:
        d = os.path.join(out, m)
        if os.path.exists(os.path.join(d, 'smiles.txt')):
            continue
        spec = day_conformer_spec(landscape(os.path.join(fitdma, m)))
        r = subprocess.run([sys.executable, '-m', 'eval.day_bench.protocol_p1gen', 'prep', d, m.upper(), spec],
                           capture_output=True, text=True)
        print(m, 'exit', r.returncode, (r.stdout.strip().splitlines() or [''])[-1][:150], flush=True)
        if r.returncode:
            print(r.stderr[-1500:], flush=True)
    with open(os.path.join(out, 'molecules.txt'), 'w', newline='\n') as fh:
        fh.write('\n'.join(mols) + '\n')


if __name__ == '__main__':
    main(sys.argv[1])
