"""acr_nov29: unconditional acridine (P2_1/c, Z' = 1) under five MLIPs, one arm per model, on one recipe: acr_nov25's
arm (configs/acr_nov25/make.py arm()) with

  prior     rebuilt with nothing held out (build_noised_prior.heldout_frac_default: 0 for one condition; owner
            2026-11-27). acr_nov25's draw held out a ~0 kT minimum in every prior. Same band sets, same build flags
            (build_prior.sbatch, written here from acr_nov25's).
  recipe    acr_nov25's biglr_macecspl for every model: the larger flow (BIG_NF) and every LR schedule level x LR_FACTOR
            (MLE schedule and the TB stage's ramp). At global step 100k it led plain MACE-CSP on excess energy (mean
            8.8 vs 9.5 nats, P99 37 vs 57) and forward TB error (11.3 vs 14.1); one seed, two changes at once.
  screen    energy_config.mlip_min_contact CONTACT: a cell whose closest intermolecular atom pair is nearer than it is
            scored as a clash instead of by the MLIP. acr_nov25's MACE runs found interpenetrated cells (closest pair
            0.21-0.57 A) that MACE scores -150 to -999 kJ/mol per molecule; real rows sit at 1.50 A and up.
  steps     MLE_STEPS then TB_STEPS in one run (~4,000 steps/h for MACE-CSP and the UMA-s models with merged experts:
            two 2-day legs); the second leg is <model>_resume.yaml (its own running checkpoint; stage settings now
            survive a resume, GFN 5b74c46d).
  smoke     smoke_<model>: the arm, `smoke: true`, a25.SMOKE_MLE_STEPS MLE then a25.SMOKE_TB_STEPS TB steps, on
            acr_nov25's priors (they test the code path while the new priors build).

usage: python configs/acr_nov29/make.py"""
import copy
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('acr_nov25', HERE.parent / 'acr_nov25' / 'make.py')
a25 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a25)
p4 = a25.p4

TAG = 'acr_nov29'
PRIOR_DIR = f'{a25.DATA}/priors/{TAG}'
CONTACT = 1.0                          # A; holes 0.21-0.57, real states 1.50 and up
MLE_STEPS, TB_STEPS = 50000, 150000    # acr_nov25's MACE arms had not reached their floors at 100k TB steps


def arm(model, files):
    cfg = a25.arm(model, files, mle_steps=MLE_STEPS, tb_steps=TB_STEPS)
    cfg['tag'] = TAG
    cfg['energy_config']['mlip_min_contact'] = CONTACT
    cfg['model']['nf'].update(a25.BIG_NF)
    cfg['lr_control']['schedule'] = a25.scaled_schedule(cfg['lr_control']['schedule'], a25.LR_FACTOR)
    tb = p4._tb(cfg)
    tb['lr_schedule'] = a25.scaled_schedule(tb['lr_schedule'], a25.LR_FACTOR)
    cfg.update(eval_period=a25.MLE_EVAL_PERIOD, eval_num_samples=a25.MLE_EVAL_SAMPLES,
               test_eval_num_samples=min(a25.MLE_EVAL_SAMPLES, cfg['test_eval_num_samples']))
    assert p4._mle(cfg)['max_steps'] == MLE_STEPS and tb['max_steps'] == TB_STEPS
    return cfg


def smoke(cfg):
    cfg = a25.smoke(cfg)
    cfg.update(eval_period=100, eval_num_samples=500, test_eval_num_samples=500)
    return cfg


def build_sbatch():
    """acr_nov25's build_prior.sbatch, writing to PRIOR_DIR from this battery's arm configs, with nothing held out and
    UMA-s 1.1 on fairchem 2.16 (its arm merges the experts, which needs 2.16)."""
    text = (HERE.parent / 'acr_nov25' / 'build_prior.sbatch').read_text(encoding='utf-8')
    swaps = [
        ('# acr_nov25 priors (make.py)', '# acr_nov29 priors (make.py; acr_nov25\'s build with nothing held out)'),
        ('held-out crystals by descent group\n#                  (the builder\'s default 0.05; a state and its C2 image '
         'share their group).',
         'nothing held out\n#                  (the builder\'s default for one condition, heldout_frac_default).'),
        ('OUT=/scratch/mk8347/data/crystal_datasets/acridine/priors/acr_nov25', f'OUT={PRIOR_DIR}'),
        ('    umas1p2)  PYEXTRA=/scratch/mk8347/pylibs_fc216 ;;',
         '    umas1p1|umas1p2)  PYEXTRA=/scratch/mk8347/pylibs_fc216 ;;'),
        ('#SBATCH --job-name=acrprior', '#SBATCH --job-name=acrprior29'),
    ]
    for old, new in swaps:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    n = text.count('configs/acr_nov25/')
    assert n == 3, n
    text = text.replace('configs/acr_nov25/', 'configs/acr_nov29/').replace('acr_nov25 prior ${MODEL}',
                                                                          'acr_nov29 prior ${MODEL}')
    return text


if __name__ == '__main__':
    arms, legs, smokes = [], [], []
    for m in a25.MODELS:
        c = arm(m, a25.prior_files(m, PRIOR_DIR))
        a25.write(m, c, HERE)
        a25.write(f'{m}_resume', a25.resume(c), HERE)
        a25.write(f'smoke_{m}', smoke(arm(m, a25.prior_files(m))), HERE)   # acr_nov25's priors
        arms.append(m)
        legs.append(f'{m}_resume')
        smokes.append(f'smoke_{m}')
    (HERE / 'build_prior.sbatch').write_text(build_sbatch(), encoding='utf-8', newline='\n')
    print(HERE / 'build_prior.sbatch', ': indices', ', '.join(f'{i} {m}' for i, m in enumerate(a25.MODELS)))
    for name, group in ((f'{TAG}_smoke', smokes), (TAG, arms), (f'{TAG}_resume', legs)):
        (HERE / f'submit_{name}.sbatch').write_text(a25.sbatch(group, tag=TAG), encoding='utf-8', newline='\n')
        print(HERE / f'submit_{name}.sbatch', ': indices', ', '.join(f'{i} {a}' for i, a in enumerate(group)))
