#!/bin/bash
# SALA (github.com/WENDI-CAI/SALA) one-time environment build on Torch, for the day_bench small tier (dec17). Run on a
# LOGIN node: it needs internet for PyPI and the PyTorch wheel index, no GPU, and compiles nothing (every package with C
# code has a manylinux cp311 x86_64 wheel at its pinned version, checked against PyPI 2026-12-17; the only two sdists,
# antlr4-python3-runtime 4.9.3 and bibtexparser 1.4.4, are pure Python and build without gcc). Rerunning is safe:
# finished steps are skipped and every check runs again.
#   bash energy_sampling/eval/day_bench/sala_cluster/setup.sh   (from the gfn-diffusion checkout)
# Code and weights are NOT fetched here: they are Globus-transferred from the local PC beforehand into GEN (README).
# Everything built lands under BASE:
#   tools/uv          uv UV_VERSION (Astral's standalone installer)
#   cache/python      uv-managed CPython PYTHON_VERSION (the local venv's interpreter is 3.11.9)
#   cache/uv          uv package cache (hard-linked into the venv)
#   venv/             the environment: the local venv's pip freeze, Linux wheels, torch from the cu128 index
#   requirements_linux.txt, setup.log, env_freeze.txt, setup.done (written last, read by run.sbatch)
set -euo pipefail

BASE=/scratch/mk8347/projects/gfn_cond/sala
GEN=/scratch/mk8347/data/day_bench_gen/sala
CLONE=${GEN}/SALA                                   # local C:/Users/mikem/Projects/mxt_gfn/external_generators/SALA
CKPT=${GEN}/sala_ckpt/sala_ema.ckpt                 # local .../external_generators/sala_ckpt/sala_ema.ckpt
SALA_COMMIT=9caf868aae426cdcc417d16fe389fa4878d3ff73   # the local clone's HEAD ("Pin the published EMA checkpoint revision")
CKPT_SHA256=453db9f2dc8af7047d117b156ff3e8568789fbff349f2f3063577620b290804f   # sha256sum of the local file, 2026-12-17
CKPT_BYTES=1945255862
UV_VERSION=0.13.16                                     # as the OXtal kit
PYTHON_VERSION=3.11.9                                  # local venv C:/Users/mikem/venvs/sala: Python 3.11.9
TORCH_INDEX=https://download.pytorch.org/whl/cu128     # local torch 2.11.0+cu128; the Linux wheel is manylinux_2_28
VENV=${BASE}/venv
PY=${VENV}/bin/python

mkdir -p ${BASE}/tools ${BASE}/cache/uv ${BASE}/cache/python
exec > >(tee -a ${BASE}/setup.log) 2>&1
echo "=== setup start $(date -Is) on $(hostname)"

export UV_CACHE_DIR=${BASE}/cache/uv
export UV_PYTHON_INSTALL_DIR=${BASE}/cache/python
export UV_LINK_MODE=hardlink
unset PYTHONPATH PYTHONHOME HF_HOME HF_HUB_OFFLINE HF_HUB_CACHE HUGGINGFACE_HUB_CACHE LAYERNORM_TYPE   # login-profile leaks
UV=${BASE}/tools/uv

# 0. the transferred code and checkpoint. The clone came from Windows with core.autocrlf=true, so its working tree has
# CRLF line ends; core.autocrlf=true here makes git compare content, not line ends, against the pinned commit.
[ -d ${CLONE}/.git ] || { echo "FATAL: ${CLONE}/.git missing -- Globus-transfer the SALA clone first (README)"; exit 1; }
[ "$(git -C ${CLONE} rev-parse HEAD)" = "${SALA_COMMIT}" ] || { echo "FATAL: ${CLONE} is not at ${SALA_COMMIT}"; exit 1; }
DIRTY=$(git -c core.autocrlf=true -C ${CLONE} status --porcelain --untracked-files=no)
[ -z "${DIRTY}" ] || { echo "FATAL: tracked files in ${CLONE} differ from ${SALA_COMMIT}:"; echo "${DIRTY}"; exit 1; }
echo "SALA clone at ${SALA_COMMIT}, tracked files match"
grep -q "MODEL_SHA256 = \"${CKPT_SHA256}\"" ${CLONE}/sala/predict.py \
    || { echo "FATAL: sala/predict.py pins a different checkpoint sha256"; exit 1; }
[ -f ${CKPT} ] || { echo "FATAL: ${CKPT} missing -- Globus-transfer sala_ckpt first (README)"; exit 1; }
[ "$(stat -c %s ${CKPT})" = "${CKPT_BYTES}" ] || { echo "FATAL: ${CKPT} is $(stat -c %s ${CKPT}) bytes, expected ${CKPT_BYTES}"; exit 1; }
GOT=$(sha256sum ${CKPT} | cut -d' ' -f1)
[ "${GOT}" = "${CKPT_SHA256}" ] || { echo "FATAL: ${CKPT} sha256 ${GOT}, expected ${CKPT_SHA256}"; exit 1; }
echo "checkpoint sha256 OK (${CKPT_BYTES} bytes)"

# 1. uv
if ! { [ -x ${UV} ] && ${UV} --version | grep -q " ${UV_VERSION}"; }; then
    curl -LsSf https://astral.sh/uv/${UV_VERSION}/install.sh | env UV_INSTALL_DIR=${BASE}/tools UV_NO_MODIFY_PATH=1 sh
fi
${UV} --version

# 2. interpreter and venv
${UV} python install ${PYTHON_VERSION}
[ -x ${PY} ] || ${UV} venv --python ${PYTHON_VERSION} ${VENV}
${PY} -V

# 3. packages: `pip freeze` of the local venv C:/Users/mikem/venvs/sala (2026-12-17), adapted for Linux: dropped
# colorama (Windows-only dependency of click/tqdm) and the editable SALA line (the clone goes on PYTHONPATH in the job,
# as OXtal's does); torch pinned to the same 2.11.0+cu128 build from the PyTorch index. torch's own Linux dependencies
# (nvidia-* CUDA 12.8 libraries, triton) come in at the exact versions the torch wheel pins.
cat > ${BASE}/requirements_linux.txt <<'REQ'
torch==2.11.0+cu128
absl-py==2.5.1
aiohappyeyeballs==2.7.1
aiohttp==3.14.5
aiosignal==1.4.0
antlr4-python3-runtime==4.9.3
anyio==4.16.0
attrs==26.1.0
bibtexparser==1.4.4
certifi==2026.11.20
charset-normalizer==3.5.3
click==8.5.1
cloudpickle==3.1.3
contourpy==1.3.3
cycler==0.12.1
filelock==4.2.4
fonttools==4.69.1
frozenlist==1.8.0
fsspec==2026.9.0
grpcio==1.86.1
h11==0.16.0
hf-xet==1.8.2
httpcore2==2.18.1
httpx2==2.18.1
huggingface_hub==2.7.0
hydra-core==1.3.8
idna==3.22
Jinja2==3.1.6
joblib==1.6.0
kiwisolver==1.5.1
lightning-utilities==0.15.3
lxml==6.2.1
Markdown==3.11.4
MarkupSafe==3.0.3
matplotlib==3.11.2
monty==2026.10.21
mpmath==1.3.0
multidict==7.3.0
narwhals==2.31.0
networkx==3.6.1
numpy==2.4.6
omegaconf==2.3.1
orjson==3.13.0
packaging==26.4
palettable==3.3.3
pandas==3.1.2
pillow==13.0.0
plotly==7.2.0
propcache==0.5.4
protobuf==7.37.0
pymatgen==2026.10.24
pymatgen-core==2026.10.31
pyparsing==3.3.4
python-dateutil==4.0.0
pytorch-lightning==2.6.6
PyYAML==6.0.5
rdkit==2026.9.3
requests==2.34.2
ruamel.yaml==0.19.1
scipy==1.17.1
spglib==2.8.0
sympy==1.14.0
tabulate==0.10.0
tensorboard==2.22.0
tensorboard-data-server==0.7.2
torchmetrics==1.9.0
tqdm==4.70.2
truststore==0.10.5
typing_extensions==4.16.0
tzdata==2026.6
uncertainties==3.2.3
urllib3==2.8.1
Werkzeug==3.1.9
yarl==1.25.1
REQ
# unsafe-best-match: every pin is exact, so each package comes from whichever index carries that version (torch+cu128
# only from the PyTorch index); the default first-index rule would take numpy etc. from the PyTorch mirror and fail.
${UV} pip install --python ${PY} -r ${BASE}/requirements_linux.txt \
    --extra-index-url ${TORCH_INDEX} --index-strategy unsafe-best-match

# 4. every pinned package installed at its pin (fatal otherwise); unpinned extras are listed, expected = torch's CUDA deps
${PY} - ${BASE}/requirements_linux.txt <<'PY'
import re, sys
from importlib import metadata
norm = lambda n: re.sub(r"[-_.]+", "-", n).lower()
pins = {norm(l.split("==")[0]): l.split("==")[1].strip() for l in open(sys.argv[1]) if "==" in l}
installed = {norm(d.metadata["Name"]): d.version for d in metadata.distributions()}
bad = [(n, v, installed.get(n, "ABSENT")) for n, v in sorted(pins.items()) if installed.get(n) != v]
extra = sorted(f"{n}=={v}" for n, v in installed.items() if n not in pins)
unexpected = [e for e in extra if not re.match(r"(nvidia-|triton|setuptools|pip==|cuda-)", e)]
print(f"pin check: {len(pins)} pinned, {len(bad)} not at their pin; unpinned packages added: {extra}")
for n, v, got in bad:
    print(f"  MISMATCH {n}: pinned {v}, installed {got}")
if unexpected:
    print(f"  WARNING extra packages that are not torch CUDA dependencies (not fatal; check env_freeze.txt): {unexpected}")
sys.exit(1 if bad else 0)
PY

# 5. imports on CPU, and SALA's own SMILES conditioning (RDKit + spglib) on a test molecule; the model is loaded by
# the smoke job on a GPU node, not here
( cd ${BASE} && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=${CLONE} ${PY} -c "
import torch, numpy, rdkit, spglib, pymatgen.core, hydra, omegaconf, pytorch_lightning
print('torch', torch.__version__, 'built for CUDA', torch.version.cuda, '| numpy', numpy.__version__, '| rdkit', rdkit.__version__)
import sala, sala.predict
from sala.generation.cli import load_checkpoint, generate_for_targets, _seed_generation_rngs
from sala.inputs import prepare_smiles
assert sala.__file__.startswith('${CLONE}/'), sala.__file__
asu, meta = prepare_smiles('c1ccccc1', spacegroup=14, hall_number=None, copies=1, seed=14000, target_id='t')
print('sala imports OK from', sala.__file__, '| benzene in P2_1/c: full-cell heavy atoms', int(asu.n_full_atoms.item()))
" )

# 6. record
${UV} pip freeze --python ${PY} > ${BASE}/env_freeze.txt
du -sh ${VENV} ${BASE}/cache || true
echo "sala=${SALA_COMMIT} ckpt=${CKPT_SHA256} uv=${UV_VERSION} $(${PY} -V 2>&1) $(date -Is)" > ${BASE}/setup.done
echo "=== setup OK $(date -Is)"
