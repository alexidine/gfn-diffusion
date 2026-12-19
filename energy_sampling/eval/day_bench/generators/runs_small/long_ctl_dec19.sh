# Our model from long_ctl step 385000 (owner 2026-12-19: rerun from the latest cluster checkpoint, long_ctl not long_f30),
# replacing the long_f30 draws in every molecule's scores. Molecules already on the current scorer first; the 24 being
# rescored (rescore_dec19.sh) after, their appends waiting for that rescore.
export PATH=/usr/bin:/mingw64/bin:$PATH
export LAB=long_ctl NEWCK=D:/crystal_datasets/cluster_pull_dec19/exp6_dec11_long_ctl_exp6-store_train_framefix-T2.5-a858dc_step385000.pt
export NEWCFG=configs/exp6_dec11/long_ctl.yaml DROP=long_f30
export MOLS="pinxal dikpip gesnib hiqjoj jedvet nicrew pymdon sucanh tetraz tetzol vobjeb wehyak yapmei zasguy benzen bnzqui boxgea cimnuh civxio cukciu cychex cyhexo dhurac dufbov ethlen facfaq fajgus furane glutim imazol jonsio kemzil meoxal pahyon trizin uracil xuldud zzzsae"
bash "$(dirname "$0")/sampler_append.sh"
