"""Markdown tables for the battery record docs/results/nsde-half-bridge-toys-2026-12-03.md, printed from the run
jsons under SCRATCH/nsde_toys/out (no hand transcription).

Usage: python record_tables.py            prints every table, one section per key
       python record_tables.py --json     the same as a json dict {key: markdown or value}, used to fill the record
"""
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = "C:/Users/mikem/Projects/mxt_gfn/gfn_diffusion/energy_sampling/SCRATCH/nsde_toys/out"
BAT = "C:/Users/mikem/Projects/mxt_gfn/gfn_diffusion/energy_sampling/analysis/nsde_toys/batteries"
WAVES = ["w1_dec02", "w2_dec02", "w3_dec02", "w4_dec02", "w5_dec02", "w6_dec02", "w7_2d_dec02", "w8_dec03", "w9_nd_dec03"]


def load(w):
    runs = {}
    for p in glob.glob(os.path.join(ROOT, w, "*_s*.json")):
        arm, s = os.path.basename(p)[:-5].rsplit("_s", 1)
        d = json.load(open(p))
        if "final" in d:
            runs.setdefault(arm, {})[int(s)] = d
    return runs


def passes(d):
    """O1 criteria as scorecard.py scores them: B, IS, SPR, KL."""
    f, g = d["final"], d["grid"]
    fl = d.get("floor_a1", {})
    pB = abs(f["B_frac"] - g["piB"]) <= 2 * f["B_frac_se"]
    pI = abs(f["IS_pTB"] - g["pTB"]) <= 2 * f["IS_pTB_se"]
    pS = f["logw_spread"] <= 2 * fl.get("logw_spread", float("nan"))
    pK = f["KL_to_target"] <= 0.05
    return pB, pI, pS, pK


def flags_of(w):
    B = json.load(open(os.path.join(BAT, f"{w}.json")))
    return {a["name"]: a["flags"] for a in B["arms"]}, B["seeds"]


def table(w):
    runs = load(w)
    fl, seeds = flags_of(w)
    out = ["| arm | flags beyond the wave's common flags | seeds run | B fraction per seed (π(B) = 0.0852 unless noted) | "
           "KL to exact drift per seed (nats) | helper error per seed (nats) | training force calls | runs passing B / IS / SPR / KL |",
           "|---|---|---|---|---|---|---|---|"]
    for arm, flags in fl.items():
        short = (flags or "(none)").replace(ROOT + "/", "")
        r = runs.get(arm, {})
        if not r:
            out.append(f"| {arm} | `{short}` | 0 of {len(seeds)} (no final json) | – | – | – | – | – |")
            continue
        ss = sorted(r)
        Bs = " / ".join(f"{r[s]['final']['B_frac']:.4f}" for s in ss)
        piB = r[ss[0]]["grid"]["piB"]
        if abs(piB - 0.0852) > 5e-4:
            Bs += f" (π(B) {piB:.4f})"
        Ks = " / ".join(f"{r[s]['final']['KL_to_target']:.3f}" for s in ss)
        Hs = " / ".join(f"{r[s]['final'].get('helper_err', float('nan')):.3f}" for s in ss)
        P = np.array([passes(r[s]) for s in ss]).sum(0)
        calls = np.mean([r[s]["calls_train"] for s in ss])
        miss = [s for s in seeds if s not in r]
        sr = f"{len(ss)} of {len(seeds)}" + (f" (seed {', '.join(map(str, miss))}: no final json)" if miss else "")
        out.append(f"| {arm} | `{short}` | {sr} | {Bs} | {Ks} | {Hs} | {calls:.2e} | "
                   f"{P[0]} / {P[1]} / {P[2]} / {P[3]} |")
    return "\n".join(out)


def dir_table(w):
    """Direction readouts per run; columns that are n/a in every row are dropped."""
    runs = load(w)
    fl, seeds = flags_of(w)
    nan = float("nan")
    cols = [("arm", None), ("seed", None), ("d", None),
            ("share of \\|u\\|² off e (exact u*: 0)", lambda f: f"{f['orth_frac']:.4f}"),
            ("in-plane principal axis (deg; exact u*: 30)", lambda f: f"{f['angle_deg']:.2f}"),
            ("\\|cos\\| of the d-dim principal axis with e (exact u*: 1)", lambda f: f"{f.get('axis_cos', nan):.4f}"),
            ("RMS of u per extra component x3..xd (x per unit time; exact u*: ~3e-8)", lambda f: f"{f.get('u_extra_rms', nan):.3f}"),
            ("helper error along e (nats)", lambda f: f"{f.get('helper_err_e', nan):.3f}"),
            ("helper error on the d − 1 complement directions (nats)", lambda f: f"{f.get('helper_err_perp', nan):.3f}")]
    rows = []
    for arm in fl:
        for s in sorted(runs.get(arm, {})):
            d = runs[arm][s]
            rows.append([arm, str(s), str(d["args"].get("dim", 2))] + [c[1](d["final"]) for c in cols[3:]])
    keep = [i for i in range(len(cols)) if i < 3 or any(r[i] != "nan" for r in rows)]
    out = ["| " + " | ".join(cols[i][0] for i in keep) + " |", "|" + "---|" * len(keep)]
    for r in rows:
        out.append("| " + " | ".join(r[i].replace("nan", "n/a") for i in keep) + " |")
    return "\n".join(out)


POOL_LEARNED = [f"w3_dec02/cert_ou_s{s}" for s in (0, 1)] + [f"w5_dec02/R2_s{s}" for s in (2, 3)] + \
    [f"w8_dec03/R2_s{s}" for s in range(4, 12)]
POOL_EXACT = [f"w3_dec02/cert_exact_s{s}" for s in (0, 1)] + [f"w8_dec03/R2_exact_s{s}" for s in range(4, 12)]
POOL_FIT4X = [f"w8_dec03/R2_fit4x_s{s}" for s in range(4, 12)]


def _logB(stem):
    d = json.load(open(os.path.join(ROOT, stem + ".json")))
    return math.log(d["final"]["B_frac"] / d["grid"]["piB"]), d["final"]["KL_to_target"], passes(d)


def bias_table():
    out = ["| helper (OU-pin certificate recipe, base grid) | runs | training force calls per run | mean log(B fraction / π(B)) ± SE over runs | SD of log(B fraction / π(B)) over runs | "
           "mean KL to exact drift (nats) | runs passing IS |",
           "|---|---|---|---|---|---|---|"]
    for name, ps in [("learned (w3 `cert_ou`, w5 `R2`, w8 `R2`)", POOL_LEARNED),
                     ("exact physical reversal (w3 `cert_exact`, w8 `R2_exact`)", POOL_EXACT),
                     ("learned, `--n_fit 16384`: 4x helper fit paths and 4x on-policy pool (w8 `R2_fit4x`)", POOL_FIT4X)]:
        v = [_logB(p) for p in ps]
        L = np.array([x[0] for x in v])
        K = np.array([x[1] for x in v])
        nI = sum(x[2][1] for x in v)
        calls = np.mean([json.load(open(os.path.join(ROOT, p + ".json")))["calls_train"] for p in ps])
        out.append(f"| {name} | {len(L)} | {calls:.2e} | {L.mean():+.3f} ± {L.std(ddof=1) / math.sqrt(len(L)):.3f} | "
                   f"{L.std(ddof=1):.3f} | {K.mean():.4f} | {nI} of {len(L)} |")
    return "\n".join(out)


def bias_diff():
    a = np.array([_logB(p)[0] for p in POOL_LEARNED])
    b = np.array([_logB(p)[0] for p in POOL_EXACT])
    d = a.mean() - b.mean()
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return f"{d:+.3f} ± {se:.3f} in log ({d / se:+.1f} SE)"


def family_of(a):
    if a.get("helper_exact"):
        return "exact helper (either loss)"
    k = ("certificate, c = ∞ every round" if a.get("cert", 0) > 0 else
         "finite c rounds 1 to R-1 then c = ∞ (default c = 1; c = 3 in w1 `steps2k_c3`), no certificate") + (", OU pin" if a.get("pin", "bb") == "ou" else ", Brownian pin")
    if a.get("helper_steps", 1) == 0:
        k += ", no helper refits"
    if a.get("noise") != "helper":
        k += ", Brownian-bridge noising"
    return k


def family_table():
    """1D runs of waves 1-6 and 8 on every grid and budget, by recipe family."""
    fam = {}
    for w in WAVES[:6] + ["w8_dec03"]:
        for arm, r in load(w).items():
            for s, d in r.items():
                fam.setdefault(family_of(d["args"]), []).append(d["final"]["KL_to_target"])
    out = ["| recipe family (1D; waves 1-6 and 8; all grids, budgets and knobs) | runs with a final json | "
           "KL to exact drift, min / median / max (nats) | runs above 0.05 nats |",
           "|---|---|---|---|"]
    for k in sorted(fam, key=lambda k: np.median(fam[k])):
        v = np.array(fam[k])
        out.append(f"| {k} | {len(v)} | {v.min():.4f} / {np.median(v):.4f} / {v.max():.4f} | {(v > 0.05).sum()} |")
    return "\n".join(out)


def _crashed_log(lg):
    return not os.path.exists(lg[:-4] + ".json") and "Traceback" in open(lg, encoding="utf-8", errors="replace").read()


def crashed():
    """Every run whose log holds a traceback and has no final json, as 'wave/stem' (runs still going are not listed)."""
    out = []
    for w in WAVES:
        for lg in sorted(glob.glob(os.path.join(ROOT, w, "*_s*.log"))):
            if _crashed_log(lg):
                out.append(f"{w}/{os.path.basename(lg)[:-4]}")
    return out


def ou_count():
    """[launched, with a final json, crashed] over runs at d <= 2 with the OU pin and a learned helper."""
    n = done = bad = 0
    for w in WAVES:
        B = json.load(open(os.path.join(BAT, f"{w}.json")))
        for arm in B["arms"]:
            flags = B["common"] + " " + arm["flags"]
            if "--pin ou" not in flags or "--helper_exact 1" in flags:
                continue
            if "--dim" in flags and "--dim 2" not in flags:
                continue
            for s in B["seeds"]:
                stem = os.path.join(ROOT, w, f"{arm['name']}_s{s}")
                if os.path.exists(stem + ".log"):
                    n += 1
                    done += os.path.exists(stem + ".json")
                    bad += _crashed_log(stem + ".log")
    return [n, done, bad]


G_ROWS = POOL_LEARNED + POOL_EXACT + [f"w3_dec02/cert_bb_ref_s{s}" for s in (0, 1)] + \
    [f"w4_dec02/Rstar_s{s}" for s in (2, 3)] + ["w5_dec02/R2_T1_s2", "w5_dec02/R2_T5_s2", "w5_dec02/R2_eighth_s2"]


def g_table():
    import g_readout as gr
    out = ["| run | P(X_T ∈ B \\| A) from g | grid p_T(B\\|A) | P(B\\|A) from g / grid p_T(B\\|A) | KL(q_g ‖ grid p_T) (nats) |", "|---|---|---|---|---|"]
    for r in G_ROWS:
        x = gr.readout(os.path.join(ROOT, r + ".json"))
        out.append(f"| {r} | {x['pB_g']:.5f} | {x['pB_grid']:.5f} | {x['pB_g'] / x['pB_grid']:.3f} | {x['kl']:.5f} |")
    return "\n".join(out)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    T = {}
    for w in WAVES:
        T[w] = table(w)
        if w in ("w7_2d_dec02", "w9_nd_dec03"):
            T[w] += "\n\n" + dir_table(w)
    T["POOLED"] = bias_table()
    T["DIFF"] = bias_diff()
    T["FAMILY"] = family_table()
    T["GREAD"] = g_table()
    import g_readout as gr
    rx = [gr.readout(os.path.join(ROOT, r + ".json")) for r in POOL_EXACT]
    rx = np.array([x["pB_g"] / x["pB_grid"] for x in rx])
    T["GEXACT"] = f"{rx.min():.2f}-{rx.max():.2f} (mean {rx.mean():.2f})"
    T["CRASHED"] = crashed()
    T["OUCOUNT"] = ou_count()
    if "--json" in sys.argv:
        print(json.dumps(T, ensure_ascii=False))
    else:
        for k, v in T.items():
            print(f"\n### {k}\n")
            print(v)


if __name__ == "__main__":
    main()
