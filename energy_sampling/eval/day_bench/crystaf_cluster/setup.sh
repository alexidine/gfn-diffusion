#!/bin/bash
# CrystAF-UMA one-time environment build on Torch for the day_bench small tier (prepared 2026-12-17). Run on a LOGIN
# node: it needs internet (PyPI and download.pytorch.org wheels only), no GPU, and compiles nothing (every pinned
# package has a manylinux x86_64 cp311 or pure-Python wheel; bibtexparser 1.4.4 is a pure-Python sdist, built with
# setuptools, no compiler). Rerunning is safe: finished steps are skipped and every check runs again.
#   bash energy_sampling/eval/day_bench/crystaf_cluster/setup.sh   (from the gfn-diffusion checkout)
# Nothing is downloaded from Hugging Face or GitHub: code and weights are the LOCAL files, Globus-transferred to GEN
# before this runs (README.md lists them). Everything built lands under BASE:
#   tools/uv          uv UV_VERSION (Astral's standalone installer, as the OXtal kit)
#   cache/python      uv-managed CPython PYTHON_VERSION (the local venv's exact version)
#   cache/uv          uv package cache (hard-linked into the venv)
#   venv/             the environment = local venv C:/Users/mikem/venvs/crystaf, adapted for Linux + CUDA
#   setup.log, env_freeze.txt, setup.done (written last, read by run.sbatch)
set -euo pipefail

BASE=/scratch/mk8347/projects/gfn_cond/crystaf
GEN=/scratch/mk8347/data/day_bench_gen/crystaf            # Globus destination of the local clone and checkpoints
CLONE=${GEN}/CrystAF                                       # HaCTang/CrystAF @ d63350b1 + clari submodule @ ae1b21ff (patched)
CLARI_MED_CKPT=${GEN}/ckpt/clari-med.ckpt
CRYSTAF_CKPT=${GEN}/ckpt/crystaf-uma-rl-seed929-epoch6.pt
CLARI_MED_SHA=14a3922529221d51357a8d6cd46f87ce3076d664a8f9f17363c8445fddd78467   # local HF cache file, 2026-12-17
CRYSTAF_SHA=0d7c382f148836f732bb5062d158faad50f67ef562d36928ca689ad530de8f04     # local file (= HF LFS oid), 2026-12-17
SRC_TREE_SHA=b20f1080e42918f73a19bdbb4e086659f14812f5b5c5e050e4be4420ba662c4e    # 103 source files, see step 6
UV_VERSION=0.13.16                                         # the OXtal kit's uv
PYTHON_VERSION=3.11.9                                      # local venv: Python 3.11.9
TORCH=torch==2.8.0+cu128                                   # local venv: torch 2.8.0+cu128

mkdir -p ${BASE}/tools ${BASE}/cache/uv ${BASE}/cache/python ${BASE}/hf_home
exec > >(tee -a ${BASE}/setup.log) 2>&1
echo "=== setup start $(date -Is) on $(hostname)"

export UV_CACHE_DIR=${BASE}/cache/uv
export UV_PYTHON_INSTALL_DIR=${BASE}/cache/python
export UV_LINK_MODE=hardlink
unset PYTHONPATH PYTHONHOME HF_HUB_OFFLINE HF_HUB_CACHE HUGGINGFACE_HUB_CACHE HF_HOME LAYERNORM_TYPE   # login-profile leaks
UV=${BASE}/tools/uv
VENV=${BASE}/venv
PY=${VENV}/bin/python

# 0. transferred files: present, and the checkpoints byte-identical to the local ones
for f in ${CLARI_MED_CKPT} ${CRYSTAF_CKPT} ${CLONE}/pyproject.toml ${CLONE}/src/crystal_nft/meanflow/adapter.py \
         ${CLONE}/CrystalGenModel/clari/pyproject.toml ${CLONE}/CrystalGenModel/clari/clari/inference/core.py; do
    [ -f ${f} ] || { echo "FATAL: ${f} missing -- Globus-transfer the files in README.md first"; exit 1; }
done
echo "${CLARI_MED_SHA}  ${CLARI_MED_CKPT}
${CRYSTAF_SHA}  ${CRYSTAF_CKPT}" | sha256sum -c - || { echo "FATAL: checkpoint sha256 differs from the local file"; exit 1; }

# 1. uv
if ! { [ -x ${UV} ] && ${UV} --version | grep -q " ${UV_VERSION}"; }; then
    curl -LsSf https://astral.sh/uv/${UV_VERSION}/install.sh | env UV_INSTALL_DIR=${BASE}/tools UV_NO_MODIFY_PATH=1 sh
fi
${UV} --version

# 2. python + venv
${UV} python install ${PYTHON_VERSION}
[ -x ${PY} ] || ${UV} venv --python ${PYTHON_VERSION} ${VENV}
${PY} -V

# 3. torch from the CUDA 12.8 wheel index, no deps (its Linux deps are pinned in step 4, from torch's own metadata)
${UV} pip install --python ${PY} --no-deps --index-url https://download.pytorch.org/whl/cu128 "${TORCH}"

# 4. every other package at the local venv's version (pip freeze of C:/Users/mikem/venvs/crystaf, 2026-12-17), --no-deps,
# so this list is the whole environment. Changes for Linux: colorama dropped (only tqdm/typer pull it, on Windows only);
# added: torch 2.8.0+cu128's Linux-only requirements at the exact versions its metadata pins (14 nvidia-* and triton
# 3.4.0) and setuptools 65.5.0 (the local venv's; triton requires setuptools; pip freeze hides it).
PINS=${BASE}/pins_pypi.txt
cat > ${PINS} <<'EOF'
aiohappyeyeballs==2.7.1
aiohttp==3.14.5
aiosignal==1.4.0
annotated-doc==0.0.7
annotated-types==0.8.0
anyio==4.16.0
ase==3.28.0
attrs==26.1.0
average-minimum-distance==1.6.1
bibtexparser==1.4.4
certifi==2026.11.20
charset-normalizer==3.5.3
cloudpickle==3.1.3
contourpy==1.3.3
cycler==0.12.1
einops==0.8.2
filelock==4.2.4
fonttools==4.69.1
frozenlist==1.8.0
fsspec==2026.9.0
gemmi==0.7.5
h11==0.16.0
hf-xet==1.8.2
httpcore==1.0.9
httpx==0.29.0
huggingface_hub==1.14.0
idna==3.22
Jinja2==3.1.6
joblib==1.6.0
jsonargparse==4.54.0
kiwisolver==1.5.1
lightning==2.6.1
lightning-utilities==0.15.3
llvmlite==0.50.0
lxml==6.2.1
markdown-it-py==4.3.0
MarkupSafe==3.0.3
matplotlib==3.11.2
mdurl==0.1.2
monty==2026.10.21
mpmath==1.3.0
multidict==7.3.0
narwhals==2.31.0
networkx==3.6.1
numba==0.68.1
numpy==2.4.4
orjson==3.13.0
packaging==26.4
palettable==3.3.3
pandas==3.1.2
pillow==13.0.0
plotly==7.2.0
polars==1.40.1
polars-runtime-32==1.40.1
propcache==0.5.4
psutil==7.2.2
pydantic==2.14.4
pydantic_core==2.50.5
Pygments==2.21.0
pymatgen==2026.5.4
pymatgen-core==2026.10.31
pyparsing==3.3.4
python-dateutil==4.0.0
pytorch-lightning==2.6.6
PyYAML==6.0.5
rdkit==2026.3.1
requests==2.34.2
rich==15.0.0
ruamel.yaml==0.19.1
scikit-learn==1.9.1
scipy==1.17.1
shellingham==1.5.4
spglib==2.8.0
sympy==1.14.0
tabulate==0.10.0
threadpoolctl==3.8.0
torch-geometric==2.7.0
torchmetrics==1.9.0
tqdm==4.70.2
typer==0.29.3
typing-inspection==0.4.5
typing_extensions==4.16.0
tzdata==2026.6
uncertainties==3.2.3
urllib3==2.8.1
xxhash==4.1.0
yarl==1.25.1
setuptools==65.5.0
nvidia-cuda-nvrtc-cu12==12.8.93
nvidia-cuda-runtime-cu12==12.8.90
nvidia-cuda-cupti-cu12==12.8.90
nvidia-cudnn-cu12==9.10.2.21
nvidia-cublas-cu12==12.8.4.1
nvidia-cufft-cu12==11.3.3.83
nvidia-curand-cu12==10.3.9.90
nvidia-cusolver-cu12==11.7.3.90
nvidia-cusparse-cu12==12.5.8.93
nvidia-cusparselt-cu12==0.7.1
nvidia-nccl-cu12==2.27.3
nvidia-nvtx-cu12==12.8.90
nvidia-nvjitlink-cu12==12.8.93
nvidia-cufile-cu12==1.13.1.3
triton==3.4.0
EOF
${UV} pip install --python ${PY} --no-deps -r ${PINS}

# 5. clari 0.1.10 and crystal-nft 1.0.0, editable from the transferred clone, no deps (as the local venv)
${UV} pip install --python ${PY} --no-deps -e ${CLONE}/CrystalGenModel/clari -e ${CLONE}

# 6. the transferred source is the local source: sha256 over (file sha256, path) of every .py file under
# src/crystal_nft and CrystalGenModel/clari/clari plus both pyproject.toml files, computed locally 2026-12-17.
# Content, not git status: the Windows checkout has CRLF endings (core.autocrlf=true) and the clari submodule carries
# CrystAF's patches/clari.patch, applied locally (evaluation/{sample,compack}.py, not on the inference path).
${PY} - ${CLONE} ${SRC_TREE_SHA} <<'PY'
import hashlib, os, sys
root, want = sys.argv[1], sys.argv[2]
files = ["pyproject.toml", "CrystalGenModel/clari/pyproject.toml"]
for sub in ("src/crystal_nft", "CrystalGenModel/clari/clari"):
    for d, dirs, fs in os.walk(os.path.join(root, sub)):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        files += [os.path.relpath(os.path.join(d, f), root).replace(os.sep, "/") for f in fs if f.endswith(".py")]
lines = "".join(f"{hashlib.sha256(open(os.path.join(root, f), 'rb').read()).hexdigest()}  {f}\n" for f in sorted(files))
got = hashlib.sha256(lines.encode()).hexdigest()
print(f"source tree: {len(files)} files, sha256 {got}")
sys.exit(0 if got == want else "FATAL: transferred CrystAF/Clari source differs from the local clone")
PY

# 7. the environment is exactly the pin list (+ torch, clari, crystal-nft), and consistent
${UV} pip check --python ${PY}
${PY} - ${PINS} <<'PY'
import re, sys
from importlib import metadata
norm = lambda n: re.sub(r"[-_.]+", "-", n).lower()
want = {norm(l.split("==")[0]): l.strip().split("==")[1] for l in open(sys.argv[1]) if "==" in l}
want.update({"torch": "2.8.0+cu128", "clari": "0.1.10", "crystal-nft": "1.0.0"})
have = {norm(d.metadata["Name"]): d.version for d in metadata.distributions()}
bad = {n: (v, have.get(n)) for n, v in want.items() if have.get(n) != v}
extra = sorted(set(have) - set(want))
print(f"pin check: {len(have)} installed, {len(want)} pinned, mismatched {bad}, not pinned {extra}")
sys.exit(1 if bad or extra else 0)
PY

# 8. imports and the checkpoints open (CPU, memory-mapped: no full load on the login node)
CUDA_VISIBLE_DEVICES=-1 ${PY} - ${CLARI_MED_CKPT} ${CRYSTAF_CKPT} <<'PY'
import sys, torch
import clari.inference.core, clari.inference.sample
from crystal_nft.meanflow.adapter import apply_meanflow_checkpoint_to_lit
print("torch", torch.__version__, "built for CUDA", torch.version.cuda)   # arch list needs a GPU; smoke prints the device
assert torch.version.cuda == "12.8", "expected the cu128 torch build"
def load(p):  # memory-mapped if the file is in torch's zip format, else a plain load (< 1 GB each)
    try:
        return torch.load(p, map_location="cpu", weights_only=False, mmap=True)
    except RuntimeError:
        return torch.load(p, map_location="cpu", weights_only=False)
ck = load(sys.argv[1])
assert "hyper_parameters" in ck and "state_dict" in ck, f"clari-med.ckpt keys: {list(ck)[:10]}"
print("clari-med.ckpt opens:", len(ck["state_dict"]), "state_dict entries, ema:", "ema" in ck)
ck = load(sys.argv[2])
print("crystaf checkpoint opens, top-level keys:", list(ck)[:10] if isinstance(ck, dict) else type(ck))
PY

# 9. record
${UV} pip freeze --python ${PY} > ${BASE}/env_freeze.txt
du -sh ${VENV} ${BASE}/cache || true
echo "crystaf src=${SRC_TREE_SHA} uv=${UV_VERSION} $(${PY} -V 2>&1) ${TORCH} $(date -Is)" > ${BASE}/setup.done
echo "=== setup OK $(date -Is)"
