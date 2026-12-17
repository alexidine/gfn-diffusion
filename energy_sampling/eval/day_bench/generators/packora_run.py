"""Packora-L smoke run: N samples of one SMILES at fixed Z through the published PackoraPredictor API.

Run from the Packora clone (so `src` imports) with the packora venv:
  cd C:/Users/mikem/Projects/mxt_gfn/external_generators/packora
  PACKORA_DATA_ROOT=C:/Users/mikem/Projects/mxt_gfn/external_generators/packora_data \
  OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 \
  C:/Users/mikem/venvs/packora/Scripts/python.exe <this file> --out <smoke>/samples --n 20 --z 4
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

torch.set_num_threads(3)


def _patch_windows_sdf_tempfile():
    """Windows-only fix, applied at runtime (the clone is untouched).

    Packora's src.data.preprocess.utils.rdkit._mol_from_sdf writes the SDF into a TemporaryDirectory and parses it
    with Chem.SDMolSupplier; on Windows the supplier still holds the file open when the directory is removed, so
    cleanup raises PermissionError [WinError 32]. This copy is the same code (same file, same supplier options) with
    the supplier released before the directory is deleted.
    """
    from pathlib import Path as _P
    from tempfile import TemporaryDirectory

    import src.data.preprocess.utils.rdkit as R

    def _mol_from_sdf(sdf_block):
        from rdkit import Chem

        block_logs = R._block_rdkit_logs()
        with TemporaryDirectory() as tmp_dir:
            sdf_path = _P(tmp_dir) / "component.sdf"
            sdf_path.write_text(sdf_block)
            supplier = None
            try:
                supplier = Chem.SDMolSupplier(str(sdf_path), sanitize=True, removeHs=False, strictParsing=True)
                mol = supplier[0] if len(supplier) > 0 else None
            except (RuntimeError, ValueError, OSError) as exc:
                raise R.RDKitConformerError("rdkit_sdf_parse_failed", str(exc)) from exc
            finally:
                del block_logs
                del supplier  # release the file handle before TemporaryDirectory cleanup
        if mol is None:
            raise R.RDKitConformerError("rdkit_sdf_parse_failed", "RDKit returned None.")
        return mol

    R._mol_from_sdf = _mol_from_sdf


def _import_kernels_without_triton():
    """Windows-only shim, applied at runtime (the clone is untouched).

    src/models/components/pairmixer.py imports the optional Triton kernels (kernels/transition.py, kernels/triangle.py)
    at module level; they run only when a block has use_triton=True (default False; the Packora-L run config does not
    set it). Triton is not a dependency of the Windows torch wheel, so the import fails. The kernel modules use triton
    only through @triton.jit and deferred annotations at import, so we import them against a stub whose jit-wrapped
    kernels raise if ever launched, then remove the stub from sys.modules so torch never sees a fake triton.
    `_assert_no_triton_path` checks after loading that no module took the Triton path.
    """
    import types

    if "triton" in sys.modules:
        return
    tri = types.ModuleType("triton")
    lang = types.ModuleType("triton.language")

    def jit(fn=None, **kw):
        def wrap(f):
            def _never(*a, **k):
                raise RuntimeError(f"Triton kernel {f.__name__} launched under the no-triton shim")
            _never.__name__ = f.__name__
            return _never
        return wrap(fn) if fn is not None else wrap

    tri.jit = jit
    def _lang_attr(name):
        if name.startswith("__"):
            raise AttributeError(name)
        return object()

    lang.__getattr__ = _lang_attr
    tri.language = lang
    sys.modules["triton"], sys.modules["triton.language"] = tri, lang
    try:
        import src.models.components.kernels.transition  # noqa: F401
        import src.models.components.kernels.triangle  # noqa: F401
    finally:
        del sys.modules["triton"], sys.modules["triton.language"]


def _assert_no_triton_path(predictor):
    n = 0
    for loaded in predictor.backend._loaded.values():
        for m in loaded.model.modules():
            if getattr(m, "use_triton", False):
                raise RuntimeError(f"{type(m).__name__} has use_triton=True: the shim is not valid")
            n += hasattr(m, "use_triton")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smiles", default="C=C1CC(=O)OC1=O")
    ap.add_argument("--name", default="MEXCUP")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--z", type=int, default=4, help="0 = use Packora's own Z prior")
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--model", default="packora-l")
    ap.add_argument("--mem_frac", type=float, default=0.3)
    ap.add_argument("--ckpt_root", default="C:/Users/mikem/Projects/mxt_gfn/external_generators/packora_ckpt")
    args = ap.parse_args()

    torch.cuda.set_per_process_memory_fraction(args.mem_frac, 0)

    sys.path.insert(0, os.getcwd())
    _patch_windows_sdf_tempfile()
    _import_kernels_without_triton()
    from src.prediction.api import PackoraPredictor

    root = Path(args.ckpt_root)
    out = Path(args.out)
    (out / "cifs").mkdir(parents=True, exist_ok=True)
    (out / "json").mkdir(parents=True, exist_ok=True)

    predictor = PackoraPredictor(
        model_manifest_path=root / "model_manifest.json",
        z_prior_path=root / "z_distribution.json",
    )
    request = {"model": args.model, "components": [{"smiles": args.smiles, "ratio": 1}]}
    if args.z > 0:
        request["z"] = args.z

    log = []
    for i in range(args.n):
        seed = args.seed0 + i
        torch.cuda.reset_peak_memory_stats(0)
        t0 = time.perf_counter()
        res = predictor.predict(request, seed=seed)
        dt = time.perf_counter() - t0
        stem = f"{args.name}_packora_l_seed{seed}"
        paths = res.write(out / "cifs", stem=stem, overwrite=True)
        # keep only CIFs in cifs/; move the provenance JSON beside
        jp = Path(paths.json)
        jp.replace(out / "json" / jp.name)
        rec = {
            "seed": seed,
            "wall_s": round(dt, 2),
            "peak_alloc_MiB": round(torch.cuda.max_memory_allocated(0) / 2**20, 1),
            "peak_reserved_MiB": round(torch.cuda.max_memory_reserved(0) / 2**20, 1),
            "z": res.summary.get("z"),
            "z_source": res.summary.get("z_source"),
            "n_atoms": int(len(res.atomic_numbers)),
        }
        if i == 0:
            rec["blocks_checked_use_triton_false"] = _assert_no_triton_path(predictor)
            rec["model_load_included"] = True
        log.append(rec)
        print(json.dumps(rec), flush=True)
    (out / "timing.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
