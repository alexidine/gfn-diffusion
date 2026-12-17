#!/bin/bash
# OXtal (github.com/OXtal/OXtal) one-time environment build on Torch. Run on a LOGIN node: it needs internet, no GPU,
# and compiles nothing. Rerunning is safe: finished steps are skipped and every check runs again.
#   bash energy_sampling/eval/day_bench/oxtal/setup.sh   (from the gfn-diffusion checkout)
# Everything lands under BASE:
#   tools/uv          uv UV_VERSION (Astral's standalone installer)
#   cache/python      uv-managed CPython PYTHON_VERSION
#   cache/uv          uv package cache (hard-linked into the venv: same filesystem, no second copy)
#   OXtal/            clone at OXTAL_COMMIT; OXtal/.venv is the environment, installed from OXtal's own uv.lock
#   hf_home/          Hugging Face cache with OXtal-v1.1.pt (1.08 GB) at HF_REVISION
#   setup.log, env_freeze.txt, setup.done (written last, read by smoke.sbatch)
set -euo pipefail

BASE=/scratch/mk8347/projects/gfn_cond/oxtal
OXTAL_COMMIT=ca982aeb7ccd2d87a6df03e8d0475c9f2e685f3b   # OXtal/OXtal main HEAD (2026-06-23), read 2026-12-15
HF_REPO=OXtal-CSP/OXtal
HF_FILE=OXtal-v1.1.pt                                  # the repo and file runner/inference.py hard-codes
HF_REVISION=d3fb1e6ff2061ed0dfb963d2e6f56b7212c4d6df    # OXtal-CSP/OXtal main (2026-06-24), read 2026-12-15
UV_VERSION=0.13.16                                     # newest on PyPI 2026-12-15; OXtal pins no uv version
PYTHON_VERSION=3.11                                    # README: developed with Python 3.11; pyproject >=3.11,<3.13

mkdir -p ${BASE}/tools ${BASE}/cache/uv ${BASE}/cache/python ${BASE}/hf_home
exec > >(tee -a ${BASE}/setup.log) 2>&1
echo "=== setup start $(date -Is) on $(hostname)"

export UV_CACHE_DIR=${BASE}/cache/uv
export UV_PYTHON_INSTALL_DIR=${BASE}/cache/python
export UV_LINK_MODE=hardlink
export HF_HOME=${BASE}/hf_home
unset LAYERNORM_TYPE HF_HUB_OFFLINE PYTHONPATH PYTHONHOME HF_HUB_CACHE HUGGINGFACE_HUB_CACHE   # login-profile leaks
UV=${BASE}/tools/uv
OX=${BASE}/OXtal
PY=${OX}/.venv/bin/python

# 1. uv
if ! { [ -x ${UV} ] && ${UV} --version | grep -q " ${UV_VERSION}"; }; then
    curl -LsSf https://astral.sh/uv/${UV_VERSION}/install.sh | env UV_INSTALL_DIR=${BASE}/tools UV_NO_MODIFY_PATH=1 sh
fi
${UV} --version

# 2. code, pinned
[ -d ${OX}/.git ] || git clone https://github.com/OXtal/OXtal.git ${OX}
git -C ${OX} fetch --quiet origin
git -C ${OX} checkout --quiet --detach ${OXTAL_COMMIT}
git -C ${OX} diff --quiet HEAD \
    || { echo "FATAL: local changes in ${OX}; runs must use the pinned commit"; git -C ${OX} status --short; exit 1; }
echo "OXtal at $(git -C ${OX} rev-parse HEAD)"

# 3. environment = OXtal's uv.lock exactly (--frozen: no re-resolve, lock is the source of truth). pyproject.toml gives
# mostly lower bounds (torch>=2.5, numpy<2, biopython==1.83, biotite==1.4.0, freesasa==2.2.1, ...); the lock pins them
# (torch 2.10.0+cu128 from download.pytorch.org/whl/cu128, numpy 1.26.4, ...). The lock also lists deepspeed>=0.18.3
# as a dependency of oxtal-env although pyproject.toml does not; deepspeed serves only the optional EvoformerAttention
# kernel (needs CUTLASS), which the run turns off, so it is skipped here. prody and freesasa have no CPython 3.11
# Linux wheel in the lock and no OXtal file imports them (review 2026-12-16), so they are skipped too. ihm and crcmod
# are source-only (Torch login nodes have no gcc) and come in only through modelcif and tos, which no OXtal .py file
# imports (all 103 grepped at the pinned commit, 2026-12-16), so those four are skipped as well.
${UV} python install ${PYTHON_VERSION}
( cd ${OX} && ${UV} sync --frozen --python ${PYTHON_VERSION} --no-install-package deepspeed --no-install-package prody --no-install-package freesasa \
    --no-install-package modelcif --no-install-package ihm --no-install-package tos --no-install-package crcmod )

# 4. every installed package must carry a version the lock lists
${PY} - ${OX}/uv.lock <<'PY'
import re, sys, tomllib
from importlib import metadata
norm = lambda n: re.sub(r"[-_.]+", "-", n).lower()
locked = {}
for p in tomllib.load(open(sys.argv[1], "rb"))["package"]:
    locked.setdefault(norm(p["name"]), set()).add(p.get("version"))
installed = {norm(d.metadata["Name"]): d.version for d in metadata.distributions()}
bad = [(n, v, sorted(map(str, locked[n]))) for n, v in sorted(installed.items()) if n in locked and v not in locked[n]]
extra = sorted(n for n in installed if n not in locked)
print(f"lock check: {len(installed)} installed, {len(bad)} with a version the lock does not list, not in lock: {extra}")
for n, v, lv in bad:
    print(f"  MISMATCH {n}: installed {v}, lock {lv}")
for n in ["torch", "numpy", "biotite", "biopython", "gemmi", "rdkit", "huggingface-hub", "lightning", "hydra-core",
          "transformers", "freesasa"]:
    print(f"  {n:16s} {installed.get(n, 'ABSENT')}")
sys.exit(1 if bad or extra or "deepspeed" in installed else 0)
PY

# 5. imports (CPU only; runner.inference pulls in the model, data pipeline and dumper)
( cd ${OX} && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=${OX} ${PY} -c "
import torch, rdkit, biotite, gemmi, hydra, lightning, huggingface_hub
print('torch', torch.__version__, 'built for CUDA', torch.version.cuda)
import runner.inference
print('runner.inference imports OK')
" )

# 6. weights: fetched as runner/inference.py fetches them (revision main), so the job finds them offline; refuse if HF
# main has moved off the pinned revision; load them with the same torch.load call the runner makes
${PY} - <<PY
import hashlib, os, torch
from huggingface_hub import hf_hub_download
p = hf_hub_download("${HF_REPO}", "${HF_FILE}")
print("weights", p, os.path.getsize(p), "bytes")
if "/snapshots/${HF_REVISION}/" not in p:
    raise SystemExit("FATAL: ${HF_REPO} main is no longer ${HF_REVISION}: " + p)
h = hashlib.sha256()
with open(p, "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""):
        h.update(b)
print("sha256", h.hexdigest())
if h.hexdigest() != "cbcabca5b08306f6c1e95cb4fcbae948ede5b5003c5521fa64e0085c165fe681":   # HF API, read 2026-12-16
    raise SystemExit("FATAL: OXtal-v1.1.pt sha256 differs from the pinned revision's")
ck = torch.load(p, "cpu")
assert "model" in ck, f"no 'model' key in checkpoint: {list(ck)[:10]}"
print("checkpoint loads:", len(ck["model"]), "entries under 'model'")
PY

# 7. record
${UV} pip freeze --python ${PY} > ${BASE}/env_freeze.txt
du -sh ${OX}/.venv ${BASE}/cache ${BASE}/hf_home || true
echo "oxtal=${OXTAL_COMMIT} hf=${HF_REVISION} uv=${UV_VERSION} $(${PY} -V 2>&1) $(date -Is)" > ${BASE}/setup.done
echo "=== setup OK $(date -Is)"
