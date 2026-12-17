#!/bin/bash
# Packora-L (github.com/nayoung10/packora) one-time environment build on Torch, for the day_bench small tier (dec17).
# Run on a LOGIN node: it needs internet (PyPI, download.pytorch.org), no GPU, and compiles nothing (every package has a
# Linux CPython 3.11 wheel except antlr4-python3-runtime and pandarallel, both pure-Python sdists that build without
# gcc). Rerunning is safe: the environment is synced to the same lock and every check runs again.
#   bash energy_sampling/eval/day_bench/packora_cluster/setup.sh   (from the gfn-diffusion checkout)
# Needs the Globus transfer in README.md first (clone, checkpoints, data root, featurization cache under GEN).
# Everything built lands under BASE:
#   tools/uv          uv UV_VERSION
#   cache/python      uv-managed CPython PYTHON_VERSION (the local venv's version)
#   cache/uv          uv package cache (hard-linked into the venv)
#   .venv/            the environment, synced to lock_linux.txt (written below)
#   setup.log, env_freeze.txt, setup.done (written last, read by run.sbatch)
set -euo pipefail

BASE=/scratch/mk8347/projects/gfn_cond/packora
GEN=/scratch/mk8347/data/day_bench_gen/packora          # Globus destination of the local folders
CLONE=${GEN}/packora
CKPT=${GEN}/packora_ckpt
DATA=${GEN}/packora_data
CACHE_PKL=${GEN}/featurized/small_dec17.pkl
REPO=/scratch/mk8347/projects/gfn_cond/gfn-diffusion
INPUTS=${REPO}/energy_sampling/eval/day_bench/panel/small_inputs
DRIVER=${REPO}/energy_sampling/eval/day_bench/packora_cluster/packora_cluster.py
PACKORA_COMMIT=81679f891c72fb22f857ebbc91f71d248aca524c   # the local clone (C:/Users/mikem/Projects/mxt_gfn/external_generators/packora)
CODE_DIGEST="227 7fb3d0939780ea430961d083c67fc419a296217642d4084cd8a6c5203070df3f"   # src/ + configs/ bytes, local 2026-12-17
UV_VERSION=0.13.16                                      # as the OXtal kit
PYTHON_VERSION=3.11.9                                   # local venv C:/Users/mikem/venvs/packora: CPython 3.11.9

mkdir -p ${BASE}/tools ${BASE}/cache/uv ${BASE}/cache/python
exec > >(tee -a ${BASE}/setup.log) 2>&1
echo "=== setup start $(date -Is) on $(hostname)"

export UV_CACHE_DIR=${BASE}/cache/uv
export UV_PYTHON_INSTALL_DIR=${BASE}/cache/python
export UV_LINK_MODE=hardlink
unset PYTHONPATH PYTHONHOME HF_HUB_CACHE HUGGINGFACE_HUB_CACHE HF_HUB_OFFLINE LAYERNORM_TYPE   # login-profile leaks
unset PACKORA_MAX_ATOMS PACKORA_NUM_STEPS PACKORA_MODEL_MANIFEST PACKORA_GPU_DEVICE PACKORA_M_CHECKPOINT PACKORA_L_CHECKPOINT
UV=${BASE}/tools/uv
PY=${BASE}/.venv/bin/python

# 1. transferred files: present, and byte-identical to the local ones (sha256 computed from the local files 2026-12-17;
# the checkpoint hash is also the one in the HF repo's SHA256SUMS)
fail=0
while read -r sum f; do
    if [ ! -f "${GEN}/${f}" ]; then echo "MISSING ${GEN}/${f}"; fail=1; continue; fi
    got=$(sha256sum "${GEN}/${f}" | cut -d' ' -f1)
    [ "${got}" = "${sum}" ] && echo "ok  ${f}" || { echo "SHA MISMATCH ${f}: ${got}"; fail=1; }
done <<'SUMS'
6c38c9d88b416c4131a6a97e719baf300627fe841155bf40debfe9d0df71cff4 packora_ckpt/packora-l/checkpoints/packora-l.ckpt
8a2a78ec74b58198c677e32421c7804dd959fce8fb11fbca5b1e9ba322693f04 packora_ckpt/packora-l/.hydra/config.yaml
c03789ce7a42b5bdee327a46e09762907e91e1d57da8c506a949378c2ea2d9e9 packora_ckpt/model_manifest.json
49e47630365eaf7b474e0754d9a32420142cf7beaedc7535d32250b219a45c9b packora_ckpt/z_distribution.json
696a3f6c93fa120160a4dc25abcf9fac3829a614860a79f25e99a92b3babb989 packora_data/csd_clari/dataset_stats.json
SUMS
for f in ${CLONE}/.project-root ${CACHE_PKL} ${CACHE_PKL}.sha256 ${INPUTS}/molecules.txt; do
    [ -f ${f} ] || { echo "MISSING ${f}"; fail=1; }
done
[ ${fail} -eq 0 ] || { echo "FATAL: transfer incomplete or damaged (see README.md, Globus transfer list)"; exit 1; }
head=$(git -c safe.directory='*' -C ${CLONE} rev-parse HEAD 2>/dev/null || cat ${CLONE}/.git/HEAD)
[ "${head}" = "${PACKORA_COMMIT}" ] || { echo "FATAL: clone HEAD ${head}, expected ${PACKORA_COMMIT}"; exit 1; }
echo "clone at ${head}"

# 2. uv and Python
if ! { [ -x ${UV} ] && ${UV} --version | grep -q " ${UV_VERSION}"; }; then
    curl -LsSf https://astral.sh/uv/${UV_VERSION}/install.sh | env UV_INSTALL_DIR=${BASE}/tools UV_NO_MODIFY_PATH=1 sh
fi
${UV} --version
${UV} python install ${PYTHON_VERSION}
[ -x ${PY} ] || ${UV} venv --python ${PYTHON_VERSION} ${BASE}/.venv
${PY} -V | grep -q "Python ${PYTHON_VERSION}$" || { echo "FATAL: venv is $(${PY} -V), expected ${PYTHON_VERSION}"; exit 1; }

# 3. environment = lock_linux.txt exactly (uv pip sync removes anything else). The lock is the local venv's pip freeze
# (C:/Users/mikem/venvs/packora, 2026-12-17) resolved for x86_64-manylinux_2_28 / CPython 3.11.9 with uv 0.13.16:
# every one of the local pins resolves to the same version. Changes from the local list:
#   torch/torchvision/torchaudio 2.10.0/0.25.0/2.10.0 +cu130 -> +cu128 (CUDA 12.8 wheels, the build OXtal runs on these
#     A100 nodes; +cu130 needs a newer driver than we have evidence for);
#   dropped: csd-python-api (licensed Windows wheel; replaced by the featurization cache, see packora_cluster.py),
#     pywinpty (Windows only), xformers (Packora-L's config sets attention_impl: pytorch, so it is never called; its
#     wheels pin their own torch build), nglview (notebook viewer, no Packora import, sdist only), the editable packora
#     (the clone is run from its own directory, as locally);
#   added by Linux markers: nvidia-* CUDA 12.8 libraries, triton 3.6.0, cuda-bindings, cuda-pathfinder, pexpect,
#     ptyprocess, hf-xet, setuptools.
tr ' ' '\n' > ${BASE}/lock_linux.txt <<'LOCK'
absl-py==2.5.1 aiohappyeyeballs==2.7.1 aiohttp==3.14.5 aiosignal==1.4.0 alembic==1.20.1 altair==6.4.0
annotated-types==0.8.0 antlr4-python3-runtime==4.9.3 anyio==4.16.0 argon2-cffi==25.1.0 argon2-cffi-bindings==26.2.0
arrow==1.4.0 ase==3.30.0 asttokens==3.0.2 async-lru==2.5.0 attrs==26.1.0 autopage==0.6.0 babel==2.19.0
beautifulsoup4==4.15.0 certifi==2026.11.20 cffi==2.1.1 cfgv==3.5.0 charset-normalizer==3.5.3 click==8.5.1
cliff==4.17.0 cloudpickle==3.1.3 cmaes==0.13.1 cmd2==4.4.5 colorama==0.4.6 colorlog==6.12.0 comm==0.2.3
contourpy==1.3.3 cuda-bindings==12.9.4 cuda-pathfinder==1.10.0 cwevals==0.0.1b3 cycler==0.12.1 defusedxml==0.7.1
dill==0.4.1 distlib==0.4.5 distro==1.9.0 dnspython==2.9.2 einops==0.8.0 einx==0.3.0 executing==2.3.0
fastjsonschema==2.22.3 filelock==4.2.4 flow-matching==1.0.10 fonttools==4.69.1 fqdn==1.6.0 frozendict==2.5.1
frozenlist==1.8.0 fsspec==2026.9.0 grpcio==1.86.1 h11==0.16.0 hf-xet==1.8.2 httpcore==1.0.9 httpx==0.29.0
huggingface-hub==0.36.2 hydra-colorlog==1.2.0 hydra-core==1.3.2 hydra-optuna-sweeper==1.2.0 identify==2.6.20
idna==3.22 iniconfig==2.3.1 ipykernel==5.5.6 ipython==9.19.1 ipython-genutils==0.2.0 ipython-pygments-lexers==1.2.0
ipywidgets==8.1.1 isoduration==20.11.0 itsdangerous==2.2.0 jaxtyping==0.3.11 jedi==0.20.2 jinja2==3.1.6 joblib==1.6.0
json5==0.17.3 jsonpointer==3.12 jsonschema==4.26.0 jsonschema-specifications==2025.9.1 jupyter-client==8.10.0
jupyter-core==5.9.1 jupyter-events==0.12.1 jupyter-lsp==2.3.1 jupyter-server==2.21.2 jupyter-server-terminals==0.5.4
jupyterlab==4.0.10 jupyterlab-pygments==0.3.0 jupyterlab-server==2.29.0 jupyterlab-widgets==3.0.17 kiwisolver==1.5.1
lark==1.3.1 latexcodec==3.0.1 lightning==2.5.4 lightning-utilities==0.15.3 lmdb==3.0.0 mako==1.4.3 markdown==3.11.4
markdown-it-py==4.3.0 markupsafe==3.0.3 matminer==0.9.3 matplotlib==3.11.2 matplotlib-inline==0.2.2 mdurl==0.1.2
mistune==3.4.0 monty==2026.10.21 mpmath==1.3.0 multidict==7.3.0 multiprocess==0.70.19 narwhals==2.31.0
nbclient==0.11.0 nbconvert==7.18.0 nbformat==5.11.1 networkx==3.6.1 nodeenv==1.12.0 notebook==7.0.6
notebook-shim==0.2.4 numpy==2.2.6 nvidia-cublas-cu12==12.8.4.1 nvidia-cuda-cupti-cu12==12.8.90
nvidia-cuda-nvrtc-cu12==12.8.93 nvidia-cuda-runtime-cu12==12.8.90 nvidia-cudnn-cu12==9.10.2.21
nvidia-cufft-cu12==11.3.3.83 nvidia-cufile-cu12==1.13.1.3 nvidia-curand-cu12==10.3.9.90
nvidia-cusolver-cu12==11.7.3.90 nvidia-cusparse-cu12==12.5.8.93 nvidia-cusparselt-cu12==0.7.1
nvidia-nccl-cu12==2.27.5 nvidia-nvjitlink-cu12==12.8.93 nvidia-nvshmem-cu12==3.4.5 nvidia-nvtx-cu12==12.8.90
omegaconf==2.3.1 opentelemetry-api==1.46.1 opentelemetry-exporter-otlp-proto-common==1.46.1
opentelemetry-proto==1.46.1 opentelemetry-sdk==1.46.1 opentelemetry-semantic-conventions==0.67b1 optuna==2.10.1
overrides==7.7.0 packaging==26.4 palettable==3.3.3 pandarallel==1.6.5 pandas==2.2.3 pandocfilters==1.5.1 parso==0.8.8
pathos==0.3.5 pebble==5.2.3 pexpect==4.9.0 pillow==10.4.0 platformdirs==4.15.1 plotly==7.2.0 pluggy==1.7.0 pox==0.3.7
ppft==1.7.8 pre-commit==4.7.0 prettytable==3.19.0 prometheus-client==0.27.0 prompt-toolkit==3.0.53 propcache==0.5.4
protobuf==7.37.0 psutil==7.2.2 ptyprocess==0.7.0 pure-eval==0.2.4 py3dmol==3.0.0 pyarrow==26.0.1 pybtex==0.26.1
pycparser==3.12 pydantic==2.14.4 pydantic-core==2.50.5 pydeck==0.9.4 pygments==2.21.0 pymatgen==2024.10.22
pymongo==4.20.3 pyparsing==3.3.4 pyperclip==1.11.0 pytest==9.2.0 python-dateutil==4.0.0 python-discovery==1.9.14
python-dotenv==1.2.4 python-json-logger==4.2.0 python-multipart==0.0.34 pytorch-lightning==2.6.6 pytz==2026.6
pyyaml==6.0.5 pyzmq==27.3.0 rdkit==2025.3.3 referencing==0.37.0 regex==2026.12.10 requests==2.34.2
rfc3339-validator==0.1.4 rfc3986-validator==0.1.1 rfc3987-syntax==1.1.0 rich==15.0.0 rich-argparse==1.8.0
rootutils==1.0.7 rpds-py==2026.9.1 ruamel-yaml==0.19.1 safetensors==0.8.0 scikit-learn==1.5.2 scipy==1.14.1
seaborn==0.13.2 send2trash==2.2.0 setuptools==84.2.1 six==1.17.0 smact==3.2.0 sniffio==1.3.1 soupsieve==4.1.5
spglib==2.8.0 sqlalchemy==2.1.10 stack-data==0.6.3 starlette==1.10.0 stevedore==5.10.0 streamlit==1.68.0
sympy==1.14.0 tabulate==0.10.0 tensorboard==2.22.0 tensorboard-data-server==0.7.2 terminado==0.19.0
threadpoolctl==3.8.0 tokenizers==0.22.2 torch==2.10.0+cu128 torch-tb-profiler==0.4.3 torchaudio==2.10.0+cu128
torchdiffeq==0.2.5 torchmetrics==1.9.0 torchvision==0.25.0+cu128 tornado==6.6.2 tqdm==4.70.2 traitlets==5.16.1
transformers==4.57.6 triton==3.6.0 turbohtml==1.17.3 typing-extensions==4.16.0 typing-inspection==0.4.5
tzdata==2026.6 uncertainties==3.2.3 uri-template==1.3.0 urllib3==2.8.1 uvicorn==0.57.0 virtualenv==21.18.1
wadler-lindig==0.1.8 wandb==0.31.3 watchdog==7.1.1 wcwidth==0.9.6 webcolors==25.10.0 websocket-client==1.9.2
websockets==17.4 werkzeug==3.1.9 widgetsnbextension==4.0.16 xgboost==2.1.4 xxhash==4.1.0 yarl==1.25.1
LOCK
sed -i '/^$/d' ${BASE}/lock_linux.txt
[ "$(wc -l < ${BASE}/lock_linux.txt)" -eq 253 ] || { echo "FATAL: lock has $(wc -l < ${BASE}/lock_linux.txt) lines, expected 253"; exit 1; }
${UV} pip sync --python ${PY} ${BASE}/lock_linux.txt \
    --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu128 \
    --index-strategy unsafe-best-match

# 4. every installed package carries exactly the lock's version, and nothing else is installed
${PY} - ${BASE}/lock_linux.txt <<'PY'
import re, sys
from importlib import metadata
norm = lambda n: re.sub(r"[-_.]+", "-", n).lower()
locked = dict(l.strip().split("==", 1) for l in open(sys.argv[1]) if "==" in l)
locked = {norm(k): v for k, v in locked.items()}
installed = {norm(d.metadata["Name"]): d.version for d in metadata.distributions()}
bad = [(n, installed.get(n), v) for n, v in sorted(locked.items()) if installed.get(n) != v]
extra = sorted(n for n in installed if n not in locked)
print(f"lock check: {len(installed)} installed, {len(locked)} locked, {len(bad)} differ, not in lock: {extra}")
for n, i, v in bad:
    print(f"  MISMATCH {n}: installed {i}, lock {v}")
for n in ["torch", "triton", "numpy", "rdkit", "lightning", "hydra-core", "omegaconf", "einops", "flow-matching"]:
    print(f"  {n:14s} {installed.get(n, 'ABSENT')}")
sys.exit(1 if bad or extra else 0)
PY

# 5. code bytes equal the local clone's; imports on CPU through the cluster path (ccdc stubbed, as in run.sbatch); the
# featurization cache covers every molecule of molecules.txt with the SMILES of its smiles.txt
got=$(cd ${CLONE} && ${PY} ${DRIVER} digest --clone .)
[ "${got}" = "${CODE_DIGEST}" ] || { echo "FATAL: clone src/+configs/ digest '${got}', expected '${CODE_DIGEST}'"; exit 1; }
echo "clone code digest OK (${got})"
( cd ${CLONE} && CUDA_VISIBLE_DEVICES=-1 PACKORA_DATA_ROOT=${DATA} ${PY} - ${DRIVER} <<'PY'
import os, sys
sys.path.insert(0, os.path.dirname(sys.argv[1])); sys.path.insert(0, os.getcwd())
import torch
print("torch", torch.__version__, "built for CUDA", torch.version.cuda)
assert torch.version.cuda == "12.8", torch.version.cuda
import packora_cluster as pc
pc._stub_ccdc()
import src.prediction.api as api
from src.prediction.api import PackoraPredictor
import src.models.components.kernels.transition, src.models.components.kernels.triangle   # real triton imports here
print("src.prediction.api imports OK (ccdc stubbed); featurize_request is", api.featurize_request.__module__)
PY
)
( cd ${CLONE} && ${PY} ${DRIVER} verify_cache --cache ${CACHE_PKL} --inputs ${INPUTS} )   # unpickling imports Packora classes from the clone

# 6. record
${UV} pip freeze --python ${PY} > ${BASE}/env_freeze.txt
du -sh ${BASE}/.venv ${BASE}/cache || true
echo "packora=${PACKORA_COMMIT} uv=${UV_VERSION} $(${PY} -V 2>&1) cache=$(cut -d' ' -f1 ${CACHE_PKL}.sha256) $(date -Is)" \
    > ${BASE}/setup.done
echo "=== setup OK $(date -Is)"
