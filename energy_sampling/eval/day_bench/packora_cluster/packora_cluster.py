"""Packora-L on the Torch cluster: the local driver (`../generators/packora_run.py`) split in two.

Packora's prediction API featurizes each SMILES through the licensed CSD Python API (`ccdc`), which the cluster does
not have. That step does not depend on the sample seed when Z is given: the RDKit template is embedded with fixed seeds
(123 + component index, and `RDKitTemplateConfig(random_seed=123)`), and the seed only draws Z from the prior when Z is
omitted. So the featurized input is a pure function of (SMILES, Z), computed once here on Windows and shipped.

  featurize  LOCAL, packora venv, real ccdc, CPU. For every molecule in <inputs>/molecules.txt and Z in 2/4/8, calls
             Packora's own `featurize_request` exactly as `PackoraPredictor.predict` does (max_atoms 512, the API
             default; seed z*100000, the run's first seed), checks the result is identical for a second seed, and
             pickles {molecule: {smiles, Z: FeaturizedInput}}.
  sample     CLUSTER, Linux venv, no ccdc. Same loop, same request, same seeds, same file names as packora_run.py;
             the only difference is that `featurize_request` returns the cached input (after checking SMILES, Z,
             model and max_atoms match) instead of recomputing it. Sampling (`ModelRegistry.predict`: EMA weights,
             L.seed_everything(seed), EDM-Heun 200 steps, bf16 autocast, one sample per call) is Packora's code.
             The three Windows fixes in packora_run.py are dropped; the no-Triton check is kept.
  check      CLUSTER. Counts and validates one molecule's outputs, merges the per-worker timing files into
             z<Z>/timing.json (the local layout), prints a labelled table; first line PASS or FAIL.

Run `featurize` and `sample` from the Packora clone (its `src` package is imported from the working directory).
"""
import argparse
import dataclasses
import glob
import hashlib
import io
import json
import math
import os
import pickle
import sys
import time
import types
from pathlib import Path

import numpy as np

MODEL = "packora-l"
MAX_ATOMS = 512                    # PredictionSettings default (PACKORA_MAX_ATOMS unset in the local runs)
PLAN = {2: 142, 4: 328, 8: 30}     # Z -> draws, as gpu2.sh (CSD frequency split, protocol_p1gen)
SEED0 = {z: z * 100000 for z in PLAN}  # gpu2.sh: --seed0 $((z * 100000))


def _request(smiles, z):
    return {"model": MODEL, "components": [{"smiles": smiles, "ratio": 1}], "z": int(z)}


def _same(a, b, path="featurized"):
    """Exact structural equality of two featurized inputs (dataclasses, dicts, sequences, numpy arrays)."""
    if dataclasses.is_dataclass(a):
        if type(a) is not type(b):
            return f"{path}: type {type(a).__name__} vs {type(b).__name__}"
        for f in dataclasses.fields(a):
            d = _same(getattr(a, f.name), getattr(b, f.name), f"{path}.{f.name}")
            if d:
                return d
        return ""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        ok = a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=a.dtype.kind == "f")
        return "" if ok else f"{path}: arrays differ"
    if isinstance(a, dict):
        if set(a) != set(b):
            return f"{path}: keys differ"
        for k in a:
            d = _same(a[k], b[k], f"{path}[{k!r}]")
            if d:
                return d
        return ""
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return f"{path}: length differs"
        for i, (x, y) in enumerate(zip(a, b)):
            d = _same(x, y, f"{path}[{i}]")
            if d:
                return d
        return ""
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return ""
    return "" if a == b else f"{path}: {a!r} vs {b!r}"


class _NoCcdcUnpickler(pickle.Unpickler):
    """Refuse any ccdc object in the cache: the cluster has no ccdc, and the cache must not need it."""

    def find_class(self, module, name):
        if module == "ccdc" or module.startswith("ccdc."):
            raise pickle.UnpicklingError(f"featurization cache holds a ccdc object: {module}.{name}")
        return super().find_class(module, name)


def _stub_ccdc():
    """Make `from ccdc.molecule import Molecule` (chemistry.py, module level) importable without ccdc. The stub class
    raises if instantiated or used, so any code path that would really need ccdc fails loudly."""
    if "ccdc" in sys.modules and not getattr(sys.modules["ccdc"], "_packora_cluster_stub", False):
        return  # a real ccdc is installed: leave it alone (the patched featurize_request never calls it)

    class _Absent:
        def __init__(self, *a, **k):
            raise RuntimeError("ccdc is not available on the cluster; this code path needs the featurization cache")

        @classmethod
        def from_string(cls, *a, **k):
            cls()

    for name in ["ccdc", "ccdc.molecule", "ccdc.crystal", "ccdc.entry", "ccdc.io", "ccdc.utilities"]:
        m = types.ModuleType(name)
        m._packora_cluster_stub = True
        for attr in ["Molecule", "Atom", "Bond", "Crystal", "Entry", "EntryReader", "Resources"]:
            setattr(m, attr, _Absent)
        sys.modules[name] = m


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------------------ featurize
def cmd_featurize(args):
    sys.path.insert(0, os.getcwd())
    if os.name == "nt":   # the local driver's SDF temp-file fix (featurization path); same function, imported
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "generators"))
        from packora_run import _patch_windows_sdf_tempfile
        _patch_windows_sdf_tempfile()
    from src.prediction.api import PredictionRequest
    from src.prediction.api.chemistry import featurize_request

    inputs = Path(args.inputs)
    mols = [m.strip() for m in (inputs / "molecules.txt").read_text().splitlines() if m.strip()]
    if args.mols:
        keep = args.mols.split(",")
        mols = [m for m in mols if m in keep]
    cache = {"format": 1, "model": MODEL, "max_atoms": MAX_ATOMS, "plan": PLAN, "seed0": SEED0,
             "packora_commit": args.packora_commit, "molecules": {}}
    t0 = time.time()
    for m in mols:
        smi = (inputs / m / "smiles.txt").read_text().strip().splitlines()[0].strip()
        entry = {"smiles": smi, "z": {}}
        for z in PLAN:
            req = PredictionRequest.model_validate(_request(smi, z))
            f1 = featurize_request(request=req, prior=None, max_atoms=MAX_ATOMS, seed=SEED0[z])
            f2 = featurize_request(request=req, prior=None, max_atoms=MAX_ATOMS, seed=SEED0[z] + PLAN[z] - 1)
            diff = _same(f1, f2)
            if diff:
                raise SystemExit(f"FATAL {m} z{z}: featurization depends on the seed ({diff}); a cache is not valid")
            assert f1.z_value == z and f1.z_source == "explicit" and f1.total_atom_count == z * f1.formula_atom_count
            entry["z"][z] = f1
        cache["molecules"][m] = entry
        f = entry["z"][2]
        print(f"{m:8s} {smi:40s} atoms/molecule {f.formula_atom_count:3d}  ccdc smiles "
              f"{f.components[0].canonical_smiles}", flush=True)
    blob = pickle.dumps(cache, protocol=4)
    back = _NoCcdcUnpickler(io.BytesIO(blob)).load()   # the cluster-side loader must accept it
    for m in mols:
        for z in PLAN:
            d = _same(cache["molecules"][m]["z"][z], back["molecules"][m]["z"][z])
            if d:
                raise SystemExit(f"FATAL {m} z{z}: pickle round trip changed the input ({d})")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(blob)
    Path(str(out) + ".sha256").write_text(f"{_sha256(out)}  {out.name}\n")
    print(f"wrote {out} ({len(mols)} molecules x Z {sorted(PLAN)}, {len(blob)} bytes, sha256 {_sha256(out)}) "
          f"in {time.time() - t0:.0f} s")


# --------------------------------------------------------------------------------------------------------------- sample
def _load_cache(path):
    """Unpickling imports Packora's classes (src.prediction.api.chemistry, which imports ccdc at module level): run from
    the Packora clone, as every cluster call does; ccdc is stubbed unless a real one was already imported."""
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    _stub_ccdc()
    with open(path, "rb") as f:
        return _NoCcdcUnpickler(f).load()


def cmd_sample(args):
    import torch

    torch.set_num_threads(args.threads)
    torch.cuda.set_per_process_memory_fraction(args.mem_frac, 0)
    sys.path.insert(0, os.getcwd())
    _stub_ccdc()
    import src.prediction.api as api
    from src.prediction.api import PackoraPredictor

    cache = _load_cache(args.cache)
    assert cache["model"] == MODEL and cache["max_atoms"] == MAX_ATOMS, "cache built for other settings"
    entry = cache["molecules"][args.mol.lower()]
    smiles = Path(args.smiles_file).read_text().strip().splitlines()[0].strip()
    if smiles != entry["smiles"]:
        raise SystemExit(f"FATAL: {args.smiles_file} says {smiles!r}, the cache was built for {entry['smiles']!r}")

    def cached_featurize(request, prior, max_atoms, seed):
        comps = [(c.smiles, int(c.ratio)) for c in request.components]
        if comps != [(entry["smiles"], 1)] or request.model != MODEL or max_atoms != cache["max_atoms"]:
            raise RuntimeError(f"request {comps} {request.model} max_atoms {max_atoms} does not match the cache")
        if request.z is None or int(request.z) not in entry["z"]:
            raise RuntimeError(f"no cached featurization for z={request.z}")
        return entry["z"][int(request.z)]

    api.featurize_request = cached_featurize   # PackoraPredictor.predict looks the name up in this module

    root = Path(args.ckpt_root)
    predictor = PackoraPredictor(model_manifest_path=root / "model_manifest.json",
                                 z_prior_path=root / "z_distribution.json")
    assert predictor.settings.max_atoms == cache["max_atoms"], "PACKORA_MAX_ATOMS is set: unset it"
    assert predictor.settings.num_steps == 200, "PACKORA_NUM_STEPS is set: unset it (published default 200)"
    out_root = Path(args.out_root)
    first = True
    for item in args.plan.split(","):
        z, seed0, n = (int(v) for v in item.split(":"))
        out = out_root / f"z{z}"
        (out / "cifs").mkdir(parents=True, exist_ok=True)
        (out / "json").mkdir(parents=True, exist_ok=True)
        request = _request(smiles, z)
        log = []
        for i in range(n):
            seed = seed0 + i
            torch.cuda.reset_peak_memory_stats(0)
            t0 = time.perf_counter()
            res = predictor.predict(request, seed=seed)
            dt = time.perf_counter() - t0
            stem = f"{args.mol.upper()}_packora_l_seed{seed}"
            paths = res.write(out / "cifs", stem=stem, overwrite=True)
            jp = Path(paths.json)
            jp.replace(out / "json" / jp.name)
            rec = {"seed": seed, "wall_s": round(dt, 2),
                   "peak_alloc_MiB": round(torch.cuda.max_memory_allocated(0) / 2**20, 1),
                   "peak_reserved_MiB": round(torch.cuda.max_memory_reserved(0) / 2**20, 1),
                   "z": res.summary.get("z"), "z_source": res.summary.get("z_source"),
                   "n_atoms": int(len(res.atomic_numbers)), "worker": args.tag}
            if first:
                n_blocks = 0
                for loaded in predictor.backend._loaded.values():
                    for mod in loaded.model.modules():
                        if getattr(mod, "use_triton", False):
                            raise RuntimeError(f"{type(mod).__name__} has use_triton=True: not the local code path")
                        n_blocks += hasattr(mod, "use_triton")
                rec["blocks_checked_use_triton_false"] = n_blocks
                rec["model_load_included"] = True
                first = False
            log.append(rec)
            print(json.dumps(rec), flush=True)
        (out / f"timing_{args.tag}_seed{seed0}.json").write_text(json.dumps(log, indent=1))


# ---------------------------------------------------------------------------------------------------------------- check
def cmd_check(args):
    cache = _load_cache(args.cache)
    entry = cache["molecules"][args.mol.lower()]
    per_mol = entry["z"][2].formula_atom_count
    plan = {int(k): int(v) for k, v in (p.split(":") for p in args.plan.split(","))}
    root = Path(args.out_root)
    rows, ok_all, n_total, n_exp = [], True, 0, 0
    for z, n in plan.items():
        out = root / f"z{z}"
        want = {f"{args.mol.upper()}_packora_l_seed{SEED0[z] + i}" for i in range(n)}
        cifs = {Path(p).stem for p in glob.glob(str(out / "cifs" / "*.cif"))}
        jsons = {Path(p).stem for p in glob.glob(str(out / "json" / "*.json"))}
        good, vols, bad_atoms = 0, [], 0
        for stem in sorted(want & jsons):
            try:
                d = json.load(open(out / "json" / f"{stem}.json"))
                s, cell = d["summary"], np.asarray(d["structure"]["cell"], float)
                n_at = len(d["structure"]["atomic_numbers"])
                v = abs(float(np.linalg.det(cell)))
                fine = (s["z"] == z and s["z_source"] == "explicit" and s["model"] == MODEL and n_at == z * per_mol
                        and np.isfinite(cell).all() and v > 1e-3 and stem in cifs
                        and os.path.getsize(out / "cifs" / f"{stem}.cif") > 0)
                bad_atoms += n_at != z * per_mol
            except Exception:
                fine = False
            good += fine
            if fine:
                vols.append(v / z)
        timing = []
        for t in sorted(glob.glob(str(out / "timing_*.json"))):
            timing += json.load(open(t))
        timing.sort(key=lambda r: r["seed"])
        if timing:
            (out / "timing.json").write_text(json.dumps(timing, indent=1))
        walls = [r["wall_s"] for r in timing if not r.get("model_load_included")]
        extra = len(cifs - want)
        ok = good == n and len(want & cifs) == n and extra == 0
        ok_all &= ok
        n_total += good
        n_exp += n
        rows.append((z, n, len(want & cifs), len(want & jsons), good, extra, z * per_mol,
                     f"{np.median(vols):.1f}" if vols else "-", f"{np.median(walls):.2f}" if walls else "-"))
    lines = [("PASS" if ok_all else "FAIL") + f": {args.mol} {n_total} of {n_exp} Packora-L draws valid",
             f"Packora-L draws for {args.mol} ({entry['smiles']}, {per_mol} atoms per molecule incl. H), per Z "
             f"(molecules per P1 cell). 'valid' = CIF and JSON present, JSON summary has this Z, explicit Z, model "
             f"{MODEL}, atoms = Z x {per_mol}, finite non-singular cell. 'stray' = CIFs whose seed is outside the "
             f"plan (expected 0). Volume per molecule is a sanity read only: a packed crystal of a <=8-heavy-atom "
             f"molecule sits near 60-200 A^3; far above means expanded cells. Wall per draw excludes each worker's "
             f"first draw (model load); local reference on a shared RTX 5080: 6-9 s.",
             f"{'Z':>3s} {'draws planned':>14s} {'CIFs':>6s} {'JSONs':>6s} {'valid':>6s} {'stray':>6s} "
             f"{'atoms/cell':>11s} {'median vol/mol (A^3)':>21s} {'median wall/draw (s)':>21s}"]
    for r in rows:
        lines.append(f"{r[0]:3d} {r[1]:14d} {r[2]:6d} {r[3]:6d} {r[4]:6d} {r[5]:6d} {r[6]:11d} {r[7]:>21s} {r[8]:>21s}")
    text = "\n".join(lines)
    print(text)
    (root.parent.parent / "check.txt").write_text(text + "\n")
    sys.exit(0 if ok_all else 1)


def cmd_verify_cache(args):
    """Cluster setup: the cache matches its .sha256 sidecar and covers every molecule of molecules.txt, with the SMILES
    of <mol>/smiles.txt and every Z of the plan."""
    sha = Path(args.cache + ".sha256").read_text().split()[0]
    if _sha256(args.cache) != sha:
        raise SystemExit(f"FATAL: {args.cache} does not match its .sha256 sidecar (transfer damaged or stale)")
    cache = _load_cache(args.cache)
    inputs = Path(args.inputs)
    mols = [m.strip() for m in (inputs / "molecules.txt").read_text().splitlines() if m.strip()]
    bad = []
    for m in mols:
        smi = (inputs / m / "smiles.txt").read_text().strip().splitlines()[0].strip()
        e = cache["molecules"].get(m)
        if e is None or e["smiles"] != smi or sorted(e["z"]) != sorted(PLAN):
            bad.append(m)
    print(f"featurization cache {args.cache}: sha256 {sha}, {len(cache['molecules'])} molecules, "
          f"{len(mols)} in molecules.txt, mismatched or missing: {bad}")
    sys.exit(1 if bad or not mols else 0)


def cmd_digest(args):
    """sha256 over 'sha256  path' lines of every file under src/ and configs/ of the Packora clone (no caches)."""
    lines = []
    for top in ["src", "configs"]:
        for d, ds, fs in os.walk(os.path.join(args.clone, top)):
            ds[:] = sorted(x for x in ds if x != "__pycache__")
            for f in sorted(fs):
                if f.endswith(".pyc"):
                    continue
                p = os.path.join(d, f)
                lines.append(f"{_sha256(p)}  {os.path.relpath(p, args.clone).replace(os.sep, '/')}")
    lines.sort(key=lambda line: line.split("  ", 1)[1])
    print(len(lines), hashlib.sha256("\n".join(lines).encode()).hexdigest())


def cmd_plan(args):
    """Split the molecule's draws (Z order, seed order) into NPROC contiguous blocks; print one plan per worker."""
    plan = [(int(k), int(v)) for k, v in (p.split(":") for p in args.plan.split(","))]
    draws = [(z, SEED0[z] + i) for z, n in plan for i in range(n)]
    k = max(1, min(args.nproc, len(draws)))
    bounds = [round(j * len(draws) / k) for j in range(k + 1)]
    for j in range(k):
        block, items = draws[bounds[j]:bounds[j + 1]], []
        for z, s in block:
            if items and items[-1][0] == z and items[-1][1] + items[-1][2] == s:
                items[-1][2] += 1
            else:
                items.append([z, s, 1])
        print(",".join(f"{z}:{s}:{n}" for z, s, n in items))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("featurize")
    f.add_argument("--inputs", required=True, help="panel/small_inputs (molecules.txt, <mol>/smiles.txt)")
    f.add_argument("--out", required=True)
    f.add_argument("--mols", default="", help="comma list; default all of molecules.txt")
    f.add_argument("--packora_commit", default="")
    s = sub.add_parser("sample")
    s.add_argument("--cache", required=True)
    s.add_argument("--mol", required=True)
    s.add_argument("--smiles_file", required=True)
    s.add_argument("--plan", required=True, help="z:seed0:n[,z:seed0:n...]")
    s.add_argument("--out_root", required=True, help=".../<mol>/p1gen/raw_packora")
    s.add_argument("--ckpt_root", required=True)
    s.add_argument("--tag", default="w0")
    s.add_argument("--threads", type=int, default=2)
    s.add_argument("--mem_frac", type=float, default=0.2)
    c = sub.add_parser("check")
    c.add_argument("--cache", required=True)
    c.add_argument("--mol", required=True)
    c.add_argument("--out_root", required=True)
    c.add_argument("--plan", default=",".join(f"{z}:{n}" for z, n in PLAN.items()))
    v = sub.add_parser("verify_cache")
    v.add_argument("--cache", required=True)
    v.add_argument("--inputs", required=True)
    g = sub.add_parser("digest")
    g.add_argument("--clone", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--plan", default=",".join(f"{z}:{n}" for z, n in PLAN.items()))
    p.add_argument("--nproc", type=int, default=4)
    args = ap.parse_args()
    {"featurize": cmd_featurize, "sample": cmd_sample, "check": cmd_check, "plan": cmd_plan,
     "verify_cache": cmd_verify_cache, "digest": cmd_digest}[args.cmd](args)


if __name__ == "__main__":
    main()
