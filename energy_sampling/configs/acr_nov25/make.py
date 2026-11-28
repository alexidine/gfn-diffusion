"""acr_nov25: unconditional acridine (P2_1/c, Z' = 1) on the unified store route under an MLIP, one arm per model.

  base      pool4_nov24's base (the committed mk_dev through unified_nov23: store on, MLE on the live physical kernel
            over anchors, then fused TB with bwd and replay 50:50 and the forward sidecar), with the problem set to one
            molecule and one space group: energy_function and mlip_path from MODELS, the MACE route's D3 where the
            model needs it (energy_config.mlip_dispersion), space_groups [14], no held-out molecule file, no Z(sg)
            panel (one group). The TB stage's LR ramps over RAMP_STEPS (owner rule 2026-11-25).
  prior     PRIORS[model]: the model's band set (MXtalTools configs/crystal_searches/acr_mlip_nov19/band.py: states
            within 10 kT of the lowest minimum, 0.1 A ball net, with each state's image under the molecule's C2),
            built by data_processing/build_noised_prior.py --basins with no kicked children (--k 0), each anchor again
            as its own radius-0 child (--self_children: the TB stage draws its backward rows from children), at the
            energies the search recorded (--stored_energies: no MLIP pass; no forces) (build_prior.sbatch); its
            conditions file is the lowest training anchor (molecule_split_files.py).
  smoke     `smoke: true`, SMOKE_MLE_STEPS MLE then SMOKE_TB_STEPS TB steps.
  sbatch    submit_acr_nov25.sbatch: one arm per array index, the smokes first (0-4), then the full arms (5-9).
  mle_*     the MLE stage alone (owner 2026-11-26): MLE_ONLY_STEPS steps on the live kernel, then snapshot phase1_exit
            and stop; evaluations every MLE_EVAL_PERIOD steps on MLE_EVAL_SAMPLES draws (the only MLIP calls of an
            MLE stage), so the compute goes to MLE steps. submit_acr_nov25_mle.sbatch: indices 0-4 in MODELS order.
  tb_*      the TB stage alone (phase 2), weights-only from mle_<model>'s phase1_exit, the full arm's TB settings,
            evaluations as mle_*'s. submit_acr_nov25_tb.sbatch: indices 0-4 in MODELS order. Each has a next leg,
            tb_<model>_resume.yaml (its own running checkpoint), run by submit_acr_nov25_tb_resume.sbatch, same indices.

usage: python configs/acr_nov25/make.py                       (cluster arms and the sbatch file)
       python configs/acr_nov25/make.py --local DIR --prior P --conditions C [--model M]
                                                              (a dev-box config: build test or local smoke)"""
import argparse
import copy
import importlib.util
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('pool4_nov24', HERE.parent / 'pool4_nov24' / 'make.py')
p4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p4)
uni = p4.uni

TAG = 'acr_nov25'
DATA = '/scratch/mk8347/data/crystal_datasets/acridine'
PRIOR_DIR = f'{DATA}/priors/{TAG}'
MODELS = {   # energy_function, cluster mlip_path, dev-box mlip_path, energy_config.mlip_dispersion
    'macecspl': ('mace', '/scratch/mk8347/models/day_models/mace_csp_25.2_large.model',
                 'D:/crystal_datasets/day_models/mace_csp_25.2_large.model', {'xc': 'pbe', 'damping': 'bj'}),
    'maceoff24m': ('mace', '/scratch/mk8347/models/MACE-OFF24_medium.model',
                   'D:/crystal_datasets/MACE-OFF24_medium.model', None),
    'umas1p1': ('uma', '/scratch/mk8347/models/uma/uma-s-1p1.pt', 'D:/crystal_datasets/uma-s-1p1.pt', None),
    'umas1p2': ('uma', '/scratch/mk8347/models/uma/uma-s-1p2p1.pt', 'D:/crystal_datasets/uma-s-1p2p1.pt', None),
    'esens': ('uma', '/scratch/mk8347/models/uma/esen_s.pt', 'D:/crystal_datasets/esen_s.pt', None),
}
#: the models with a mixture of experts (UMA-s), run with energy_config.mlip_merge_mole: eSEN-S has none
MERGE_MOLE = ('umas1p1', 'umas1p2')
RAM_GB, MEM_GB = 64, 128      # buffers.store.ram_gb (one molecule: a 0.45M-row prior and its replay) and #SBATCH --mem
#: PYTHONPATH first: torch-dftd for MACE-CSP's D3; fairchem 2.16 for UMA-s 1.2 (the container's 2.13 cannot build it)
#: and for UMA-s 1.1 (its merged experts, energy_config.mlip_merge_mole, need 2.16's lazy init: 2026-11-28)
PYEXTRA = {'macecspl': '/scratch/mk8347/pylibs_dftd', 'umas1p2': '/scratch/mk8347/pylibs_fc216',
           'umas1p1': '/scratch/mk8347/pylibs_fc216'}
#: the MLIP density guard (energy_config.mlip_max_packing_coeff, read with implausible_energy_below), every arm: a cell
#: denser than MACE_MAX_PACKING is not handed to the MLIP and is scored |CLASH_BELOW| kJ/mol per molecule. An early
#: policy draws cells at packing ~2.4 whose MACE energy (~6e9) moves by ~4e4 with the batch it is scored in, and under
#: UMA-s 1.1 one such rollout asked 11 GB for one crystal (local smokes, 2026-11-25); the prior's rows lie in packing
#: 0.55-0.95
MACE_MAX_PACKING, CLASH_BELOW = 1.0, -1000.0
MLE_STEPS, TB_STEPS = 50000, 100000      # not calibrated for one molecule: the smoke and the first run's curves decide
SMOKE_MLE_STEPS, SMOKE_TB_STEPS = 300, 600
MLE_ONLY_STEPS, MLE_EVAL_PERIOD, MLE_EVAL_SAMPLES = 50000, 5000, 2000
RAMP_STEPS = p4.RAMP_STEPS


def prior_files(model, prior_dir=PRIOR_DIR):
    return {'prior': f'{prior_dir}/acr_{model}_k0.pt', 'conditions': f'{prior_dir}/acr_{model}_k0_conditions.pt'}


def arm(model, files, mle_steps=MLE_STEPS, tb_steps=TB_STEPS, local=False):
    ef, path, local_path, disp = MODELS[model]
    cfg = p4.base(tb_steps=tb_steps, mle_steps=mle_steps)
    assert cfg['energy_function'] == 'elj' and cfg['mlip_path'] is None, (cfg['energy_function'], cfg['mlip_path'])
    assert 'mlip_dispersion' in cfg['energy_config'], 'the committed mk_dev lacks energy_config.mlip_dispersion'
    cfg.update(tag=TAG, run_name=model, energy_function=ef, mlip_path=local_path if local else path,
               prior_path=files['prior'], molecules_path=files['conditions'], test_molecules_path=None,
               space_groups=[14])
    cfg['energy_config']['mlip_dispersion'] = copy.deepcopy(disp)
    cfg['buffers']['store']['ram_gb'] = RAM_GB
    cfg['energy_config'].update(mlip_max_packing_coeff=MACE_MAX_PACKING, implausible_energy_below=CLASH_BELOW)
    if ef == 'uma':   # on, the backward through UMA raises CheckpointError: the prior build's forces (2026-11-25), as
        cfg['energy_config']['mlip_activation_checkpointing'] = False   # the searches' relaxations (oct27)
    if model in MERGE_MOLE:   # one composition (acridine, Z 4): the experts merged once (2026-11-28; ~16x per call)
        cfg['energy_config']['mlip_merge_mole'] = True
    cfg['zsg_panel'] = {'enabled': False, 'molecules': 64}
    tb = p4._tb(cfg)
    assert tb['lr_schedule'] == [{'to': 0.2, 'steps': 0, 'kind': 'hold'}], tb['lr_schedule']
    tb['lr_schedule'] = p4.ramp(0.2, RAMP_STEPS)
    return cfg


def smoke(cfg):
    cfg = copy.deepcopy(cfg)
    cfg.update(run_name=f"smoke_{cfg['run_name']}", smoke=True, eval_period=100, archive_period=10 ** 6,
               epochs=SMOKE_MLE_STEPS + SMOKE_TB_STEPS + uni.LOOP_MARGIN)
    p4._mle(cfg)['max_steps'] = SMOKE_MLE_STEPS
    p4._tb(cfg)['max_steps'] = SMOKE_TB_STEPS
    return cfg


def mle_arm(model, files, steps=MLE_ONLY_STEPS, local=False):
    """arm() with the MLE stage alone: it ends at phase1_exit and stops; evaluations every MLE_EVAL_PERIOD steps on
    MLE_EVAL_SAMPLES draws."""
    cfg = arm(model, files, mle_steps=steps, local=local)
    mle = p4._mle(cfg)
    mle.update(max_steps=steps, on_exit=['snapshot:phase1_exit', 'stop'])
    cfg['protocols'][uni.PROTOCOL]['stages'] = [mle]
    cfg.update(run_name=f'mle_{model}', epochs=steps + uni.LOOP_MARGIN, eval_period=MLE_EVAL_PERIOD,
               eval_num_samples=MLE_EVAL_SAMPLES, test_eval_num_samples=min(MLE_EVAL_SAMPLES,
                                                                            cfg['test_eval_num_samples']))
    return cfg


EXT_STEPS = 100000          # TB steps an extension adds (owner 2026-11-28: the MACE arms had not reached their floors)
EXT_MODELS = ('macecspl', 'maceoff24m')
BIG_NF = dict(tf_width=768, tf_layers=12)   # pool4_nov26 cap_policy's flow (tf 512 x 8 here)
LR_FACTOR = 2.0             # the big arm's LR: every schedule level (MLE and TB) times this


def extend(cfg, n, steps=EXT_STEPS):
    """The n-th extension of a finished TB-only arm: the same run (its run_name, its own running checkpoint, store and
    replay), the TB stage's cap and the loop's cap raised by `steps`. A run that ended at its cap with on_exit 'stop'
    resumes: the stop request is not checkpointed."""
    cfg = resume(cfg)
    tb = p4._tb(cfg)
    tb['max_steps'] = int(tb['max_steps']) + n * steps
    cfg['epochs'] = int(cfg['epochs']) + n * steps
    return cfg


def scaled_schedule(schedule, factor):
    return [dict(seg, to=float(seg['to']) * factor) for seg in schedule]


def big_lr_arm(model='macecspl', files=None):
    """MLE then TB from scratch (arm()) with a larger flow (BIG_NF) and every LR schedule level x LR_FACTOR (the run's
    MLE schedule and the TB stage's ramp; same shapes, so the LR still ramps); evaluations as the MLE and TB arms'."""
    cfg = arm(model, files or prior_files(model))
    cfg['model']['nf'].update(BIG_NF)
    cfg['lr_control']['schedule'] = scaled_schedule(cfg['lr_control']['schedule'], LR_FACTOR)
    tb = p4._tb(cfg)
    tb['lr_schedule'] = scaled_schedule(tb['lr_schedule'], LR_FACTOR)
    cfg.update(run_name=f'biglr_{model}', eval_period=MLE_EVAL_PERIOD, eval_num_samples=MLE_EVAL_SAMPLES,
               test_eval_num_samples=min(MLE_EVAL_SAMPLES, cfg['test_eval_num_samples']))
    return cfg


def problem_slug(yaml_path):
    """The trainer's problem slug for a written arm yaml (the stem of its checkpoint names: checkpointing.path_for)."""
    import sys
    for p in (str(HERE.parent.parent.parent), str(HERE.parent.parent)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import utils
    a = utils.resolve_derived_config(utils.preflight_config(utils.dict2namespace(utils.load_yaml(str(yaml_path)))))
    return utils.problem_slug(a, utils.get_problem_definition(a))


def tb_arm(model, files, slug):
    """arm()'s TB stage alone, weights-only from mle_<model>'s phase1_exit snapshot (the MLE stage's skip_if
    weights_loaded skips it; step_offset continues the curves from the source's step); evaluations as the MLE arm's."""
    cfg = arm(model, files)
    assert p4._mle(cfg).get('skip_if') == 'weights_loaded'
    cfg.update(run_name=f'tb_{model}', checkpoint_name=f'{TAG}_mle_{model}_{slug}_phase1_exit.pt',
               load_weights_only=True, eval_period=MLE_EVAL_PERIOD,   # epochs: the full arm's (the invariant counts
               # the skipped MLE stage's cap); the TB stage's max_steps ends the run
               eval_num_samples=MLE_EVAL_SAMPLES, test_eval_num_samples=min(MLE_EVAL_SAMPLES,
                                                                            cfg['test_eval_num_samples']))
    return cfg


def resume(cfg):
    """the next leg of a run: its own running checkpoint, not its source weights"""
    cfg = copy.deepcopy(cfg)
    cfg.update(continue_from_checkpoint=True, checkpoint_name=None, load_weights_only=False)
    return cfg


def sbatch(arms, tag=TAG):
    """submit_acr_nov25.sbatch from unified_nov23's template: one arm per array index (smokes first), no held-out
    molecule file, an arm's model's extra PYTHONPATH (PYEXTRA: torch-dftd for MACE-CSP, fairchem 2.16 for UMA-s 1.2)."""
    text = (HERE.parent / 'unified_nov23' / 'submit_template.sbatch').read_text(encoding='utf-8')
    text = (text.replace('@TAG@', tag).replace('@ARMS@', ' '.join(arms)).replace('@NARMS@', str(len(arms) - 1))
            .replace('@RAM_GB@', str(MEM_GB)))
    old = '    for KEY in prior_path molecules_path test_molecules_path; do'
    assert text.count(old) == 1
    text = text.replace(old, '    for KEY in prior_path molecules_path; do')
    old = 'GROUP="${ARM_LIST[${SLURM_ARRAY_TASK_ID:?array task id}]}"'
    assert text.count(old) == 1
    cases = ''.join(f'    *{m}*) PYEXTRA={p} ;;\n' for m, p in PYEXTRA.items())   # *: tb_<model>_resume
    text = text.replace(old, old + "\ncase ${GROUP} in   # the model's extra PYTHONPATH (make.py PYEXTRA)\n" + cases
                        + '    *) PYEXTRA= ;;\nesac')
    old = 'export PYTHONPATH=${PROJECT_ROOT}/MXtalTools'
    assert text.count(old) == 1
    text = text.replace(old, 'export PYTHONPATH=${PYEXTRA:+${PYEXTRA}:}${PROJECT_ROOT}/MXtalTools')
    return text


def write(name, cfg, out=HERE):
    (Path(out) / f'{name}.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8', newline='\n')
    print(Path(out) / f'{name}.yaml')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--local', default=None, help='write one dev-box config into this directory')
    ap.add_argument('--prior', default=None)
    ap.add_argument('--conditions', default=None)
    ap.add_argument('--model', default='macecspl', choices=list(MODELS))
    ap.add_argument('--ckdir', default=None)
    ap.add_argument('--mle', action='store_true', help='local: the MLE-only arm, SMOKE_MLE_STEPS steps')
    a = ap.parse_args()
    if a.local:
        out = Path(a.local)
        out.mkdir(parents=True, exist_ok=True)
        files = {'prior': a.prior, 'conditions': a.conditions}
        c = (mle_arm(a.model, files, steps=SMOKE_MLE_STEPS, local=True) if a.mle
             else smoke(arm(a.model, files, local=True)))
        uni.localize(c, a.ckdir or str(out / 'checkpoints'), eval_samples=500, eval_period=100)
        c['zsg_panel'] = {'enabled': False, 'molecules': 8}
        write(f'local_{a.model}', c, out)
    else:
        for m in MODELS:
            write(m, arm(m, prior_files(m)))
            write(f'smoke_{m}', smoke(arm(m, prior_files(m))))
        arms = [f'smoke_{m}' for m in MODELS] + list(MODELS)
        (HERE / f'submit_{TAG}.sbatch').write_text(sbatch(arms), encoding='utf-8', newline='\n')
        print(HERE / f'submit_{TAG}.sbatch', ': indices', ', '.join(f'{i} {a}' for i, a in enumerate(arms)))
        for m in MODELS:
            write(f'mle_{m}', mle_arm(m, prior_files(m)))
        mle_arms = [f'mle_{m}' for m in MODELS]
        (HERE / f'submit_{TAG}_mle.sbatch').write_text(sbatch(mle_arms), encoding='utf-8', newline='\n')
        print(HERE / f'submit_{TAG}_mle.sbatch', ': indices', ', '.join(f'{i} {a}' for i, a in enumerate(mle_arms)))
        tb_arms = []
        for m in MODELS:
            slug = problem_slug(HERE / f'mle_{m}.yaml')
            c = tb_arm(m, prior_files(m), slug)
            write(f'tb_{m}', c)
            assert problem_slug(HERE / f'tb_{m}.yaml') == slug, m   # the TB arm is the MLE arm's problem
            write(f'tb_{m}_resume', resume(c))
            tb_arms.append(f'tb_{m}')
        for name, arms in ((f'{TAG}_tb', tb_arms), (f'{TAG}_tb_resume', [f'{a}_resume' for a in tb_arms])):
            (HERE / f'submit_{name}.sbatch').write_text(sbatch(arms), encoding='utf-8', newline='\n')
            print(HERE / f'submit_{name}.sbatch', ': indices', ', '.join(f'{i} {a}' for i, a in enumerate(arms)))
        # second round (owner 2026-11-28): +EXT_STEPS TB steps for the MACE arms, and one MACE-CSP arm with a larger
        # flow and a higher LR from scratch, with its resume leg
        ext = []
        for m in EXT_MODELS:
            c = tb_arm(m, prior_files(m), problem_slug(HERE / f'mle_{m}.yaml'))
            write(f'tb_{m}_ext1', extend(c, 1))
            ext.append(f'tb_{m}_ext1')
        big = big_lr_arm()
        write('biglr_macecspl', big)
        write('biglr_macecspl_resume', resume(big))
        for name, arms in ((f'{TAG}_ext1', ext + ['biglr_macecspl']), (f'{TAG}_biglr_resume', ['biglr_macecspl_resume'])):
            (HERE / f'submit_{name}.sbatch').write_text(sbatch(arms), encoding='utf-8', newline='\n')
            print(HERE / f'submit_{name}.sbatch', ': indices', ', '.join(f'{i} {a}' for i, a in enumerate(arms)))
