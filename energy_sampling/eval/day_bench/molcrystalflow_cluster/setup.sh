#!/bin/bash
# MolCrystalFlow one-time environment build on Torch, for the day_bench small tier (38 molecules, raw draws only).
# Run on a LOGIN node: it needs internet (PyPI, download.pytorch.org, data.pyg.org), no GPU, and compiles nothing
# (every compiled package has a manylinux cp311 wheel; the four sdists are pure Python). Rerunning is safe: finished
# steps are skipped and every check runs again.
#   bash energy_sampling/eval/day_bench/molcrystalflow_cluster/setup.sh   (from the gfn-diffusion checkout)
# Code and weights are NOT fetched here: they are the exact local files, Globus-transferred to SRC beforehand
# (README.md lists them). This script refuses to continue unless they are there and hash-identical.
# Everything built lands under BASE:
#   tools/uv          uv UV_VERSION (Astral's standalone installer)
#   cache/python      uv-managed CPython PYTHON_VERSION (the local venv's version)
#   cache/uv          uv package cache (hard-linked into the venv)
#   venv/             the environment: the local venv's `pip freeze`, Linux wheels (torch cu128 for Linux)
#   requirements-linux.txt, setup.log, env_freeze.txt, setup.done (written last, read by run.sbatch)
set -euo pipefail

BASE=/scratch/mk8347/projects/gfn_cond/molcrystalflow
SRC=/scratch/mk8347/data/day_bench_gen/molcrystalflow        # Globus destination (README.md "Transfer")
CLONE=${SRC}/MolCrystalFlow                                  # local C:/Users/mikem/Projects/mxt_gfn/external_generators/MolCrystalFlow
CKDIR=${SRC}/omc25-mcf                                       # local .../molcrystalflow_ckpt/model-checkpoints/omc25-mcf
MCF_COMMIT=3c493f8ddcfe8f3ea2d1e9bdba82c26b0f43516e          # local clone HEAD (Liu-Group-UF/MolCrystalFlow main), read 2026-12-17
SRC_MANIFEST=2a73845a3122ba7e4c8bb855a56a500dd96da2cba67acc3423702ea39c0b6288   # sha256 of the sorted `sha256sum -b` list of the 91 .py files below, local bytes (CRLF), 2026-12-17
CKPT_SHA=c607fee8eef6821dcc25bb37bbc2a0e5a43dcc1427d06544ef316ec1fafb7d85     # best.ckpt, 55358655 bytes, local, 2026-12-17
CFG_SHA=2992423a26a1a14c26724dc7aa6de391154c197e5edf03282cd3d7e14745ea78      # config.yaml (load_model reads it beside the ckpt), 3243 bytes
UV_VERSION=0.13.16                                           # same uv as the OXtal kit
PYTHON_VERSION=3.11.9                                        # local venv C:/Users/mikem/venvs/molcrystalflow: Python 3.11.9
VENV=${BASE}/venv
PY=${VENV}/bin/python

mkdir -p ${BASE}/tools ${BASE}/cache/uv ${BASE}/cache/python
exec > >(tee -a ${BASE}/setup.log) 2>&1
echo "=== setup start $(date -Is) on $(hostname)"

export UV_CACHE_DIR=${BASE}/cache/uv
export UV_PYTHON_INSTALL_DIR=${BASE}/cache/python
export UV_PYTHON_PREFERENCE=only-managed
export UV_LINK_MODE=hardlink
export PYTHONDONTWRITEBYTECODE=1    # keep the transferred clone byte-identical (no __pycache__ in it)
unset PYTHONPATH PYTHONHOME HF_HUB_OFFLINE HF_HUB_CACHE HUGGINGFACE_HUB_CACHE LAYERNORM_TYPE VIRTUAL_ENV   # login-profile leaks
UV=${BASE}/tools/uv

# 1. transferred code and weights: present and byte-identical to the local files the dec15 runs used
[ -d ${CLONE}/.git ] && [ -f ${CLONE}/csp-pipeline/molcrystalflow_gen/packing_gen.py ] \
    || { echo "FATAL: ${CLONE} missing or incomplete -- Globus-transfer the local clone first (README.md)"; exit 1; }
[ -f ${CKDIR}/best.ckpt ] && [ -f ${CKDIR}/config.yaml ] \
    || { echo "FATAL: ${CKDIR}/{best.ckpt,config.yaml} missing -- Globus-transfer the checkpoint folder first (README.md)"; exit 1; }
HEAD=$(git -C ${CLONE} rev-parse HEAD 2>/dev/null || echo none)
[ "${HEAD}" = "${MCF_COMMIT}" ] || { echo "FATAL: ${CLONE} HEAD is ${HEAD}, expected ${MCF_COMMIT}"; exit 1; }
MAN=$(cd ${CLONE} && find molcrystalflow csp-pipeline/molcrystalflow_gen data-preprocess/thurlemann23 -name '*.py' -type f \
      | LC_ALL=C sort | xargs sha256sum -b | sha256sum -b | cut -c1-64)
NPY=$(cd ${CLONE} && find molcrystalflow csp-pipeline/molcrystalflow_gen data-preprocess/thurlemann23 -name '*.py' -type f | wc -l)
[ "${MAN}" = "${SRC_MANIFEST}" ] \
    || { echo "FATAL: source manifest ${MAN} over ${NPY} .py files differs from the local ${SRC_MANIFEST} (91 files)"; exit 1; }
[ "$(sha256sum ${CKDIR}/best.ckpt | cut -c1-64)" = "${CKPT_SHA}" ] || { echo "FATAL: best.ckpt sha256 differs from local"; exit 1; }
[ "$(sha256sum ${CKDIR}/config.yaml | cut -c1-64)" = "${CFG_SHA}" ] || { echo "FATAL: config.yaml sha256 differs from local"; exit 1; }
echo "transfers OK: clone ${HEAD}, ${NPY} .py files match, best.ckpt and config.yaml sha256 match"

# 2. uv
if ! { [ -x ${UV} ] && ${UV} --version | grep -q " ${UV_VERSION}"; }; then
    curl -LsSf https://astral.sh/uv/${UV_VERSION}/install.sh | env UV_INSTALL_DIR=${BASE}/tools UV_NO_MODIFY_PATH=1 sh
fi
${UV} --version

# 3. python + venv
${UV} python install ${PYTHON_VERSION}
[ -x ${PY} ] || ${UV} venv --python ${PYTHON_VERSION} ${VENV}
${PY} -V

# 4. packages = the local venv's `pip freeze` (C:/Users/mikem/venvs/molcrystalflow, read 2026-12-17), every version pinned.
# Linux changes only: torch, torch-scatter, torch-cluster come as the Linux builds of the same versions (direct wheel URLs:
# the cu128 torch index and PyG's torch-2.7.0+cu128 page, which the local install used); torch's Linux wheel adds its
# pinned nvidia-* CUDA libraries and triton (with setuptools), which the Windows wheel bundles. Dropped: the editable
# `molcrystalflow` line (packing_gen.py puts the clone root on sys.path itself, so the import is the same files).
# No Windows-only package is in the freeze. Sdists (antlr4-python3-runtime, bibtexparser, GPUtil, p_tqdm) are pure Python.
cat > ${BASE}/requirements-linux.txt <<'REQ'
torch @ https://download-r2.pytorch.org/whl/cu128/torch-2.7.1%2Bcu128-cp311-cp311-manylinux_2_28_x86_64.whl
torch-scatter @ https://data.pyg.org/whl/torch-2.7.0%2Bcu128/torch_scatter-2.1.2%2Bpt27cu128-cp311-cp311-linux_x86_64.whl
torch-cluster @ https://data.pyg.org/whl/torch-2.7.0%2Bcu128/torch_cluster-1.6.3%2Bpt27cu128-cp311-cp311-linux_x86_64.whl
aiohappyeyeballs==2.7.1
aiohttp==3.14.5
aiosignal==1.4.0
annotated-types==0.8.0
antlr4-python3-runtime==4.9.3
anyio==4.15.1
ase==3.29.0
attrs==26.1.0
bibtexparser==1.4.4
certifi==2026.10.19
charset-normalizer==3.5.2
click==8.5.0
cloudpickle==3.1.2
colorama==0.4.6
contourpy==1.3.3
cwevals==0.0.1b1
cycler==0.12.1
dill==0.4.1
distro==1.9.0
filelock==3.32.3
fonttools==4.67.0
frozenlist==1.8.0
fsspec==2026.7.0
googleapis-common-protos==1.75.5
GPUtil==1.4.0
h11==0.16.0
h5py==3.16.0
httpcore==1.0.9
httpx==0.28.1
hydra-core==1.3.7
idna==3.20
Jinja2==3.1.6
joblib==1.6.0
kiwisolver==1.5.1
lightning-utilities==0.15.3
lxml==6.1.3
markdown-it-py==4.2.0
MarkupSafe==3.0.3
matplotlib==3.11.2
mdurl==0.1.2
monty==2026.10.21
mpmath==1.3.0
multidict==7.1.0
multiprocess==0.70.19
narwhals==2.27.1
networkx==3.6.1
numpy==2.4.6
omegaconf==2.3.1
openbabel-wheel==3.1.1.23
opentelemetry-api==1.45.1
opentelemetry-exporter-http-transport==0.66b1
opentelemetry-exporter-otlp-common==0.66b1
opentelemetry-exporter-otlp-proto-common==1.45.1
opentelemetry-exporter-otlp-proto-http==1.45.1
opentelemetry-proto==1.45.1
opentelemetry-sdk==1.45.1
opentelemetry-semantic-conventions==0.66b1
orjson==3.13.0
p_tqdm==1.4.2
packaging==26.3
palettable==3.3.3
pandas==3.1.0
pathos==0.3.5
pillow==13.0.0
platformdirs==4.13.5
plotly==7.1.0
pox==0.3.7
ppft==1.7.8
propcache==0.5.4
protobuf==7.36.2
psutil==7.2.2
pydantic==2.14.1
pydantic_core==2.50.1
Pygments==2.21.0
pymatgen==2026.9.24
pymatgen-core==2026.10.16
pyparsing==3.3.3
python-dateutil==3.0.0
pytorch-lightning==2.6.6
PyYAML==6.0.3
rdkit==2026.9.1
requests==2.34.2
rich==15.0.0
ruamel.yaml==0.19.1
scipy==1.17.1
seaborn==0.13.2
six==1.17.0
sniffio==1.3.1
spglib==2.8.0
sympy==1.14.0
tabulate==0.10.0
torch-geometric==2.6.1
torchmetrics==1.9.0
tqdm==4.70.1
typing-inspection==0.4.4
typing_extensions==4.16.0
tzdata==2026.5
uncertainties==3.2.3
urllib3==2.8.0
wandb==0.31.0
xxhash==4.0.2
yarl==1.25.1
REQ
${UV} pip install --python ${PY} -r ${BASE}/requirements-linux.txt

# 5. every pinned package installed at its pin; anything extra must be a torch-Linux dependency
${PY} - ${BASE}/requirements-linux.txt <<'PY'
import re, sys
from importlib import metadata
norm = lambda n: re.sub(r"[-_.]+", "-", n).lower()
want = {}
for line in open(sys.argv[1]):
    line = line.strip()
    if "==" in line:
        n, v = line.split("==")
        want[norm(n)] = v
    elif " @ " in line:
        n, url = line.split(" @ ")
        want[norm(n)] = re.search(r"/[a-z_]+-([^-]+)-cp311", url.replace("%2B", "+")).group(1)
inst = {norm(d.metadata["Name"]): d.version for d in metadata.distributions()}
bad = [(n, inst.get(n, "ABSENT"), v) for n, v in sorted(want.items()) if inst.get(n) != v]
extra = sorted(n for n in inst if n not in want)
allowed = [n for n in extra if n.startswith("nvidia-") or n in ("triton", "setuptools", "pip")]
print(f"pin check: {len(want)} pinned, {len(bad)} not at their pin, {len(extra)} extra ({len(allowed)} torch-Linux deps)")
for n, got, v in bad:
    print(f"  MISMATCH {n}: installed {got}, pinned {v}")
print("  extra:", ", ".join(f"{n} {inst[n]}" for n in extra))
sys.exit(1 if bad or set(extra) - set(allowed) else 0)
PY

# 6. CPU check of the exact code path the job runs: imports from the clone (cwd csp-pipeline, as `python -m` runs it),
# auxiliary features through `obabel` (the venv's openbabel-wheel console script; without it MolCrystalFlow silently
# zeroes the basic and chemical features), checkpoint load, and two draws at Z=2 on CPU
( cd ${CLONE}/csp-pipeline && CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 PATH=${VENV}/bin:${PATH} ${PY} - ${CLONE} ${CKDIR}/best.ckpt <<'PY' )
import os, shutil, sys
import torch
torch.set_num_threads(2)
clone, ckpt = sys.argv[1], sys.argv[2]
import molcrystalflow_gen.packing_gen as pg
import molcrystalflow
print("torch", torch.__version__, "built for CUDA", torch.version.cuda)
print("molcrystalflow from", molcrystalflow.__file__)
assert os.path.realpath(molcrystalflow.__file__).startswith(os.path.realpath(clone)), "molcrystalflow not imported from the clone"
assert pg._HAS_PREPROCESS_SCRIPTS, "data-preprocess/thurlemann23 helpers did not import: features would take the fallback path"
print("obabel", shutil.which("obabel"))
assert shutil.which("obabel"), "obabel not on PATH"
from ase import Atoms
mol = Atoms("CH2O", positions=[[0, 0, 0], [0.94, 0.58, 0], [-0.94, 0.58, 0], [0, -1.21, 0]])   # formaldehyde
f = pg.extract_molecule_features(mol, compute_aux_features=True, verbose=True)
assert f["basic_features"][0].item() == 2, f"num_heavy_atoms feature {f['basic_features'][0].item()} != 2: obabel/RDKit path failed"
model, cfg = pg.load_model(ckpt, device="cpu")
print("checkpoint loads:", sum(p.numel() for p in model.parameters()), "parameters")
s = pg.run_inference(model, f, z_value=2, num_samples=2, has_axis_flip=True, device="cpu", seed=0)
assert len(s) == 2 and all(len(a) == 8 and "bb_indices" in a.arrays for a in s), "CPU draw check failed"
print("two CPU draws at Z=2 OK, cell volumes", [round(float(a.get_volume()), 1) for a in s])
PY

# 7. record
${UV} pip freeze --python ${PY} > ${BASE}/env_freeze.txt
du -sh ${VENV} ${BASE}/cache || true
echo "mcf=${MCF_COMMIT} ckpt=${CKPT_SHA} uv=${UV_VERSION} $(${PY} -V 2>&1) $(date -Is)" > ${BASE}/setup.done
echo "=== setup OK $(date -Is)"
