"""exp6_dec11: crystal training on the exp-6 prior store (pool8x6_dec03 store_dec04), store route.

  mle   unified_nov23's model, prior handling and MLE stage on the exp-6 store, then stop:
        energy        exp6 (tuned_v2, MMFF charges from SMILES via energy_config.exp6_smiles)
        data          store_train.pt (91.24M rows, 67,449 molecules), conditions.pt, test_no_stereo_leak.pt (test.pt
                      without OTLOLMBVTOTLKH-VBGIBJMNNA-N, a stereoisomer of 6 training molecules: 499 molecules)
        groups        P-1, P2_1/c, P2_12_12_1, Pbca (2, 14, 19, 61), every training molecule in all four
        flow          N_BLOCKS blocks, prefix row tokens on every chart-order block (merge 2c2c85ca)
        MLE           live physical kicks of the anchors, log-uniform radius 10^[-2.0, -0.375] A
                      (owner 2026-12-11: isotropic A kicks), MLE_STEPS steps
        store         ram_gb RAM_GB (also #SBATCH --mem)
  The TB stage follows once its ports land (weight averaging, relative clip, SOAP).

The base is the committed mk_dev (git show HEAD) through unified_nov23/make.py, whatever the working tree holds.

usage: python configs/exp6_dec11/make.py                (mle.yaml, submit_exp6_dec11.sbatch: cluster)
       python configs/exp6_dec11/make.py --local DIR --ckdir CK --molecules N --batch B --mle-steps M
                                         [--ram-gb G] [--eval-period P] [--smoke]
                                         (a local run on N molecules of the pulled store)"""
import argparse
import importlib.util
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('unified_nov23', HERE.parent / 'unified_nov23' / 'make.py')
uni = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(uni)

TAG = 'exp6_dec11'
ARM = 'mle'
N_BLOCKS = 3
MLE_STEPS = 150000
# GiB, #SBATCH --mem and buffers.store.ram_gb. Store slots are 2 x (4 d + 43) + 20 B (config_invariants.py
# row-store capacity), about 202 B at d 12, and take ram_frac 0.5 of ram_gb: 96 GiB holds ~255M slots against
# 182.5M for the 91.24M anchors and their self-children, leaving ~70M for kept rollouts and growth kicks. The
# other 48 GiB is the file read and load transient. The cluster smoke records the peak; resize from it.
RAM_GB = 96
STORE = '/scratch/mk8347/data/crystal_datasets/conditional/pool8x6_dec03/store_dec04/store'
SMILES = '/scratch/mk8347/data/crystal_datasets/conditional/pool8_nov09/mols/pool8_mols.tsv'
LOCAL_STORE = 'D:/crystal_datasets/conditional/pool8x6_dec03_pull/store_dec04'
LOCAL_SMILES = 'D:/crystal_datasets/conditional/pool8_nov09/mols/pool8_mols.tsv'
LOCAL_RUNS = uni.LOCAL_RUNS


def files(store):
    return {'prior': f'{store}/store_train.pt', 'conditions': f'{store}/conditions.pt', 'test': f'{store}/test_no_stereo_leak.pt'}


def mle(store, smiles, batch=uni.BATCH, mle_steps=MLE_STEPS, ram_gb=RAM_GB):
    cfg = uni.unified(files(store), batch=batch, mle_steps=mle_steps, tb_steps=0, ram_gb=ram_gb)
    assert cfg['energy_function'] == 'elj', cfg['energy_function']
    assert cfg['energy_config'].get('exp6_smiles') is None, cfg['energy_config'].get('exp6_smiles')
    assert cfg['energy_config']['exp6_kwargs']['params'].endswith('tuned_v2.json'), cfg['energy_config']['exp6_kwargs']
    assert cfg['energy_config']['exp6_kwargs']['charges'] == 'mmff', cfg['energy_config']['exp6_kwargs']
    cfg['energy_function'] = 'exp6'
    cfg['energy_config']['exp6_smiles'] = smiles

    nf = cfg['model']['nf']
    assert nf['n_blocks'] == 1 and nf['row_tokens'] == 'prefix' and nf['block_orders'] == 'auto', nf
    nf['n_blocks'] = N_BLOCKS

    np_cfg = cfg['noised_prior']
    assert np_cfg['live_kernel'] == 'physical' and np_cfg['live_log_range'] == [-2.0, -0.375], np_cfg

    stages = cfg['protocols'][cfg['protocol']]['stages']
    assert [s['name'] for s in stages] == ['train_prior', 'tb'], [s['name'] for s in stages]
    first = stages[0]
    first['on_exit'] = ['snapshot:phase1_exit', 'stop']
    cfg['protocols'][cfg['protocol']]['stages'] = [first]
    cfg.update(tag=TAG, run_name=ARM, epochs=mle_steps + uni.LOOP_MARGIN)
    return cfg


def localize(cfg, ckdir, molecules, eval_period, smoke):
    cfg = uni.localize(cfg, ckdir, eval_samples=10 * cfg['batch_size'], eval_period=eval_period)
    cfg['tag'] = f'{TAG}_local'
    cfg['noised_prior']['train_molecules'] = molecules
    cfg['smoke'] = smoke
    return cfg


def write(cfg, out=HERE, name=ARM):
    (out / f'{name}.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8', newline='\n')


def sbatch():
    text = (uni.HERE / 'submit_template.sbatch').read_text(encoding='utf-8')
    return (text.replace('@TAG@', TAG).replace('@ARMS@', ARM).replace('@NARMS@', '0')
            .replace('@RAM_GB@', str(RAM_GB)))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--local', default=None, help='write a local config into this directory')
    p.add_argument('--ckdir', default=None, help='local: checkpoints directory')
    p.add_argument('--molecules', type=int, default=None, help='local: noised_prior.train_molecules')
    p.add_argument('--batch', type=int, default=None, help='local: batch size')
    p.add_argument('--mle-steps', type=int, default=None, help='local: MLE stage steps')
    p.add_argument('--ram-gb', type=float, default=8.0, help='local: buffers.store.ram_gb')
    p.add_argument('--eval-period', type=int, default=None, help='local: eval_period (default a quarter of the steps)')
    p.add_argument('--name', default='mle_local', help='local: run_name and file name')
    p.add_argument('--smoke', action='store_true', help='local: smoke true (wandb tag smoke)')
    a = p.parse_args()
    if a.local:
        assert a.ckdir and a.molecules and a.batch and a.mle_steps, '--local needs --ckdir, --molecules, --batch, --mle-steps'
        for path in (a.local, a.ckdir):    # on D: only under LOCAL_RUNS, never beside data (owner, 2026-11-30)
            p_ = path.replace('\\', '/').upper()
            if p_.startswith(('D:', '/D/')):
                assert p_.replace('/D/', 'D:/', 1).startswith(LOCAL_RUNS.upper() + '/'), \
                    f'local outputs on D: go under {LOCAL_RUNS}/ ({path})'
        out = Path(a.local)
        out.mkdir(parents=True, exist_ok=True)
        c = mle(LOCAL_STORE, LOCAL_SMILES, batch=a.batch, mle_steps=a.mle_steps, ram_gb=a.ram_gb)
        c = localize(c, a.ckdir, a.molecules, a.eval_period or max(10, a.mle_steps // 4), a.smoke)
        c['run_name'] = a.name
        write(c, out, a.name)
        print(f'{out / (a.name + ".yaml")}: {a.molecules} molecules, batch {a.batch}, MLE {a.mle_steps}, '
              f'ram_gb {a.ram_gb}, smoke {a.smoke}')
    else:
        write(mle(STORE, SMILES))
        (HERE / f'submit_{TAG}.sbatch').write_text(sbatch(), encoding='utf-8', newline='\n')
        print(f'{ARM}.yaml and submit_{TAG}.sbatch in {HERE}')
