"""Small-tier Day-benchmark set, random version (owner 2026-12-16: small tier only; a random subset differentiated only
by whether a model trained on the molecule). Not frozen until committed with its hash.

Run (CPU only): python select_small_random.py
Eligibility = select_combined.py's rules E1, E2 (20..500 window minima), E3, E3b, E4, heavy atoms <= 8.
U = every eligible molecule unseen by the Clari line or by OXtal (molecule level); all are taken, since they are scarce.
S = a seeded uniform random draw of len(U) molecules from the eligible molecules seen by both (no matching).
PackFlow's own seen / unseen split falls where it falls and is analysed per generator.
"""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 20261216
HERE = Path(__file__).resolve().parent
D1 = ["dihixl", "dunven", "fowbau", "lijfug", "mexcup", "xdhurc", "segcai", "xerbeb"]
d = pd.read_csv(HERE / "day_census.csv")
d = d[d.n_heavy.notna()].copy()
w = d.n_win8_consensus
sib = d.day_skeleton_siblings.fillna("")
dupof = sib.str.extract(r"(\w+)\(same molecule\)")[0]
ok = (~d.refcode.eq("sacbaa")) & w.between(20, 500) & ~sib.str.contains("stereo") \
     & ~(sib.str.contains("same molecule") & (dupof < d.refcode)) & ~d.refcode.isin(D1) & (d.n_heavy <= 8)
e = d[ok].sort_values("refcode")
seen_both = e.leak_stratum.eq("seen by Clari and OXtal")
U = e[~seen_both]
pool = e[seen_both]
rng = np.random.default_rng(SEED)
S = pool.iloc[np.sort(rng.choice(len(pool), size=len(U), replace=False))]
cols = ["refcode", "n_heavy", "n_win8_consensus", "share_win8_consensus_our4", "leak_stratum", "seen_packflow",
        "designed_holdout", "deltaml_coverage", "s3_best_rank", "s3_primary_sg", "est_ref_refine_cpu_min", "smiles"]
out = pd.concat([U[cols + ["seen_clari", "seen_oxtal", "sala", "molcrystalflow"]].assign(stratum="unseen"),
                 S[cols + ["seen_clari", "seen_oxtal", "sala", "molcrystalflow"]].assign(stratum="seen")])
# per-generator training flags (molecule level): yes / no, or unknown where no list is public
yn = lambda s: np.where(s.astype(bool), "yes", "no")
out["trained_clari_line"] = yn(out.seen_clari)      # Clari-M, Clari-H, Packora-L; CrystAF-UMA inferred
out["trained_oxtal"] = yn(out.seen_oxtal)
out["trained_packflow"] = yn(out.seen_packflow)
out["trained_sala"] = "unknown"
out["trained_molcrystalflow"] = "unknown"
out["trained_ours"] = "no"                          # no Day skeleton is in pool v1 or pool8 (census)
out = out.drop(columns=["seen_clari", "seen_oxtal", "seen_packflow", "sala", "molcrystalflow"])
out.to_csv(HERE / "small_random_set.csv", index=False)
h = hashlib.sha256((HERE / "small_random_set.csv").read_bytes()).hexdigest()
(HERE / "small_random_set.sha256").write_text(f"{h}  small_random_set.csv\n")
print(f"eligible small molecules {len(e)}: unseen by Clari or OXtal {len(U)}, seen by both {len(pool)}; seed {SEED}")
print("sha256", h)
print(out.groupby("stratum").agg(n=("refcode", "size"), heavy_median=("n_heavy", "median"),
      window_median=("n_win8_consensus", "median"), share_mean=("share_win8_consensus_our4", "mean"),
      packflow_unseen=("trained_packflow", lambda s: int((s == "no").sum())),
      ref_cpu_min=("est_ref_refine_cpu_min", "sum")).round(3).to_string())
print(out[["stratum", "refcode", "trained_clari_line", "trained_oxtal", "trained_packflow"]].to_string(index=False))
print("unseen counts per generator:", {g: int((out[g] == "no").sum()) for g in ["trained_clari_line", "trained_oxtal", "trained_packflow"]})
