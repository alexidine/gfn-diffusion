"""Linux entry for ../generators/crystaf_run.py (CrystAF-UMA through Clari's SMILES path).

Runs that driver's own main() unchanged, with the same arguments, after replacing its two hard-coded Windows checkpoint
paths (CLARI_MED, CRYSTAF_CKPT) by the paths in the environment variables CLARI_MED_CKPT and CRYSTAF_CKPT. Both are
read at call time inside main(), so every sampling setting (interval sampler, power schedule, rho, EMA, FP32, no
correctors, HF offline) stays the local driver's. The local driver file is not modified.

Usage (as crystaf_run.py):
  CLARI_MED_CKPT=... CRYSTAF_CKPT=... python crystaf_run_linux.py REQUEST_JSON OUT_DIR [crystaf_run.py options]
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "generators"))
import crystaf_run as cr  # noqa: E402

for var, attr in (("CLARI_MED_CKPT", "CLARI_MED"), ("CRYSTAF_CKPT", "CRYSTAF_CKPT")):
    path = os.environ.get(var, "")
    if not os.path.isfile(path):
        raise SystemExit(f"FATAL: {var}={path!r} is not a file")
    setattr(cr, attr, path)
print(f"[crystaf-linux] clari-med={cr.CLARI_MED} crystaf={cr.CRYSTAF_CKPT}", file=sys.stderr)

if __name__ == "__main__":
    raise SystemExit(cr.main())
