"""Scorecard of a battery folder of half_bridge_1d.py runs: final readouts per arm and seed against the
O1 criteria, plus a figure of the readout probes against training force calls.

O1 criteria (design note Table 10, plus the drift criterion added 2026-12-02):
  B   : fraction of forward paths ending in B within 2 SE of the grid pi(B)
  IS  : reweighted P_phys(X_T in B | A) within 2 SE of the grid p_T(B|A)
  SPR : endpoint-regressed log w spread <= 2x the exact control's at the same dt
  KL  : KL of the forward to the exact minimum-bias drift <= 0.05 nats (reverse KL, on the forward's paths)
SPR and IS are passed trivially by plain physics (log w = 0; the reweighting is unbiased for any drift), so B
and KL are the discriminating criteria.  KL_fwd (forward KL, on exact-control paths; mass-covering) and g_rms
(certificate endpoint function against the grid's log p_T/pi, pi-weighted RMS after the best constant) are
reported when the run has them.
Every run is judged against its own grid.  When the arms' grids differ in their targets (other T, or another potential,
as in the barrier-height ladder), the header gives a per-arm targets table instead of one target line, and the probe
figure draws each arm's pi(B) in its colour.
IS is judged only where the run's own exact-control floor (floor_a1, same n) passes it: on a high barrier most of
p_T(B|A) sits on B nodes too rare under pi for 2e4 paths to reach, so the estimate reads low (about 0.6 p_T(B|A) at
beta dU = 15 and 20 kT) even for the exact drift; such a run shows IS as n/a and pass_all counts it as met.
When the grids differ, also: (i) SPR is judged against the median of the floor spreads of every run in the folder on
the same grid file (one floor draw is noise-dominated at beta dU = 20 kT: 0.27 to 0.73 nats over three 2e4-path
seeds, against 0.22 to 0.23 at the base rung);
(ii) P(B|A) is printed in scientific notation; (iii) a cost-to-mark table gives, per run, the training force calls at
the first readout probe whose reverse KL to the exact drift is <= 0.05 nats (and <= 0.01 nats) with the B fraction
within 2 SE of pi(B), and the final forward KL as a share of the exact cost (a forward that never crosses scores
the whole exact cost, a share of 1), judged against 5%.  The reverse-KL pass mark stays 0.05 nats at every rung.
"""
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def judge(run, spr_ref=None):
    """Pass flags of one run against its grid; spr_ref replaces the run's own floor spread as the SPR reference."""
    f, g = run["final"], run["grid"]
    fl = run.get("floor_a1", {})
    out = dict(B=f["B_frac"], B_se=f["B_frac_se"], IS=f["IS_pTB"], IS_se=f["IS_pTB_se"], SPR=f["logw_spread"],
               KL=f["KL_to_target"], bias=f["bias_cost"], herr=f.get("helper_err", float("nan")),
               calls=run["calls_train"], wall=run["wall_s"],
               floor_spr=fl.get("logw_spread", float("nan")) if spr_ref is None else spr_ref,
               KLf=f.get("KL_fwd", float("nan")), g_rms=f.get("g_rms", float("nan")))
    out["pass_B"] = abs(f["B_frac"] - g["piB"]) <= 2 * max(f["B_frac_se"], 1e-9)
    out["pass_IS"] = abs(f["IS_pTB"] - g["pTB"]) <= 2 * max(f["IS_pTB_se"], 1e-12)
    # IS is not judged where the exact control itself fails it at the same n (a sampling floor, not the run)
    out["IS_na"] = bool(fl) and abs(fl["IS_pTB"] - g["pTB"]) > 2 * max(fl["IS_pTB_se"], 1e-12)
    out["pass_SPR"] = f["logw_spread"] <= 2 * out["floor_spr"] if fl else False
    out["pass_KL"] = f["KL_to_target"] <= 0.05
    out["pass_all"] = out["pass_B"] and (out["pass_IS"] or out["IS_na"]) and out["pass_SPR"] and out["pass_KL"]
    return out


MARKS = (0.05, 0.01)          # reverse-KL marks of the cost-to-mark table (nats), the same at every grid
FWD_SHARE = 0.05              # forward-KL mark as a share of the grid's exact cost


def first_crossing(d, mark):
    """Training force calls at the first readout probe against the a = 1 target whose reverse KL to the exact drift is
    <= mark with the B fraction within 2 SE of pi(B) (SE from pi(B) and the probe's paths: n_fit at a round's end,
    n_refresh within a round); None if no probe qualifies."""
    a, piB = d["args"], d["grid"]["piB"]
    for p in d["curves"]["probes"]:
        if p.get("a") != 1.0 or "KL_to_target" not in p:
            continue
        n = a["n_fit"] if p["step"] % a["fwd_steps"] == 0 else a["n_refresh"]
        if p["KL_to_target"] <= mark and abs(p["B_frac"] - piB) <= 2 * math.sqrt(piB * (1 - piB) / n):
            return p["calls_train"]
    return None


def cost_to_mark(runs, order):
    """Lines of the cost-to-mark table (printed when the arms' grids differ)."""
    hdr = " | ".join(f"training force calls to reverse KL <= {m:g} nats with B on target" for m in MARKS)
    out = ["", f"Cost to the drift marks, one row per run: the training force calls at the first readout probe (the "
               f"run's own fresh forward paths, n_refresh within a round and n_fit at a round's end) whose reverse KL "
               f"to the exact drift is at or below {' and '.join(f'{m:g}' for m in MARKS)} nats while its B fraction "
               f"is within 2 SE of pi(B) ('not reached' if no probe qualifies); and the final forward KL to the exact "
               f"drift (on the 2e4 exact-control floor paths) as a share of the grid's exact cost KL(pi||p_T), against "
               f"{FWD_SHARE:.0%} (a forward that never crosses scores a share of 1). The marks are the same at every "
               f"grid, so the rows compare across arms.", "",
           f"| arm | seed | beta dU (kT) | {hdr} | final forward KL / exact cost | forward KL <= {FWD_SHARE:.0%} |",
           "|---|---|---|" + "---|" * len(MARKS) + "---|---|"]
    for arm in order:
        for seed in sorted(runs[arm]):
            d = runs[arm][seed]
            g = d["grid"]
            cs = " | ".join(f"{c:.2e}" if c is not None else "not reached" for c in
                            (first_crossing(d, m) for m in MARKS))
            share = d["final"].get("KL_fwd", float("nan")) / g["KL_pi_pT"]
            bdu = f"{g['beta_dU']:.2f}" if "beta_dU" in g else "n/a"
            ok = "yes" if share <= FWD_SHARE else "no" if share == share else "n/a"
            out.append(f"| {arm} | {seed} | {bdu} | {cs} | {share:.3f} | {ok} |")
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    folder = sys.argv[1]
    runs = defaultdict(dict)
    for p in sorted(glob.glob(os.path.join(folder, "*_s*.json"))):
        m = re.match(r"(.*)_s(\d+)\.json$", os.path.basename(p))
        if not m:
            continue
        try:
            d = json.load(open(p))
        except Exception:
            continue
        if "final" not in d:
            continue
        runs[m.group(1)][int(m.group(2))] = d
    if not runs:
        print("no finished runs")
        return
    B = json.load(open(os.path.join(folder, "battery.json"))) if os.path.exists(os.path.join(folder, "battery.json")) else {}
    order = [a["name"] for a in B.get("arms", [])] or sorted(runs)
    order = [a for a in order if a in runs] + [a for a in sorted(runs) if a not in order]
    g = next(iter(next(iter(runs.values())).values()))["grid"]
    tkeys = ("piB", "pTB", "KL_pi_pT")
    arm_grid = {arm: runs[arm][min(runs[arm])]["grid"] for arm in order}
    one_target = len({tuple(d["grid"][k] for k in tkeys) for r in runs.values() for d in r.values()}) == 1
    # per grid file: the floor spreads of every run on it (the SPR reference when the grids differ)
    floor_spr = defaultdict(list)
    for r in runs.values():
        for d in r.values():
            if "floor_a1" in d:
                floor_spr[d["args"].get("gt")].append(d["floor_a1"]["logw_spread"])
    spr_ref = {} if one_target else {k: float(np.median(v)) for k, v in floor_spr.items()}
    judged = {arm: {seed: judge(d, spr_ref.get(d["args"].get("gt"))) for seed, d in runs[arm].items()}
              for arm in order}
    lines = []
    lines.append(f"# Scorecard: {os.path.basename(folder)}")
    lines.append("")
    if one_target:
        lines.append(f"Final readouts of each run (2e4 fresh forward paths; one row per seed). Targets: B fraction = "
                     f"pi(B) = {g['piB']:.4f}; reweighted P_phys(B|A) = p_T(B|A) = {g['pTB']:.5f}; log w spread <= 2x the "
                     f"exact control's at the same dt; KL to the exact drift <= 0.05 nats (the drift's own cost is "
                     f"{g['KL_pi_pT']:.3f} nats). Pass flags: B, IS, SPR, KL.")
    else:
        lines.append("Final readouts of each run (2e4 fresh forward paths; one row per seed), each judged against its "
                     "own grid (targets per arm below, from the arm's first seed): B fraction = pi(B); reweighted "
                     "P_phys(B|A) = p_T(B|A), judged only where the run's exact control passes it (else n/a); log w "
                     "spread <= 2x the median exact-control spread of the runs on the same grid at the same dt; KL to "
                     "the exact drift <= 0.05 nats at every grid. Pass flags: B, IS, SPR, KL.")
        lines.append("")
        lines.append("| arm | pi(B) | p_T(B\\|A) | exact cost KL(pi\\|\\|p_T) (nats) | beta dU from the deep minimum (kT) | beta | "
                     "exact-control log w spread, median (min-max) over the grid's runs (nats) | "
                     "exact control passes IS (runs) |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for arm in order:
            gg = arm_grid[arm]
            bdu = f"{gg['beta_dU']:.2f}" if "beta_dU" in gg else "not in the grid json"
            fs = floor_spr.get(runs[arm][min(runs[arm])]["args"].get("gt"), [])
            fsp = f"{np.median(fs):.3f} ({min(fs):.3f}-{max(fs):.3f})" if fs else "no floor"
            nfl = [seed for seed, d in runs[arm].items() if "floor_a1" in d]
            isok = f"{sum(not judged[arm][seed]['IS_na'] for seed in nfl)}/{len(nfl)}"
            lines.append(f"| {arm} | {gg['piB']:.4f} | {gg['pTB']:.3e} | {gg['KL_pi_pT']:.4f} | {bdu} | "
                         f"{gg.get('beta', 5.0):g} | {fsp} | {isok} |")
    lines.append("")
    isw = "reweighted P(B\\|A) ×1e3 (±SE)" if one_target else "reweighted P(B\\|A) (±SE)"
    lines.append(f"| arm | seed | B fraction (±SE) | {isw} | log w spread (nats) | KL to exact drift, reverse / forward (nats) | bias cost (nats) | helper error (nats) | g RMS (nats) | train calls | wall (s) | passes |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    summary = {}
    for arm in order:
        js = []
        for seed in sorted(runs[arm]):
            j = judged[arm][seed]
            js.append(j)
            flags = "".join(k for k, ok in (("B", j["pass_B"]), ("I", j["pass_IS"] and not j["IS_na"]),
                                            ("S", j["pass_SPR"]), ("K", j["pass_KL"])) if ok) or "-"
            ist = f"{1e3 * j['IS']:.2f} ± {1e3 * j['IS_se']:.2f}" if one_target else f"{j['IS']:.2e} ± {j['IS_se']:.1e}"
            if j["IS_na"]:
                ist += " (n/a: the exact control fails IS)"
                flags += " (IS n/a)"
            lines.append(f"| {arm} | {seed} | {j['B']:.4f} ± {j['B_se']:.4f} | {ist} | "
                         f"{j['SPR']:.3f} (≤{2 * j['floor_spr']:.3f}) | {j['KL']:.3f} / {j['KLf']:.3f} | {j['bias']:.3f} | {j['herr']:.3f} | {j['g_rms']:.3f} | "
                         f"{j['calls']:.2e} | {j['wall']:.0f} | {flags} |")
        summary[arm] = dict(B=float(np.mean([j["B"] for j in js])), KL=float(np.mean([j["KL"] for j in js])),
                            SPR=float(np.mean([j["SPR"] for j in js])), n_pass=sum(j["pass_all"] for j in js),
                            n=len(js), calls=float(np.mean([j["calls"] for j in js])))
    lines.append("")
    lines.append("Arm means over seeds:")
    lines.append("")
    na = any(j["IS_na"] for r in judged.values() for j in r.values())
    allf = "runs passing all four" + (" (IS n/a counted as met)" if na else "")
    lines.append(f"| arm | mean B fraction | mean KL to exact drift (nats) | mean log w spread (nats) | {allf} |")
    lines.append("|---|---|---|---|---|")
    for arm in order:
        s = summary[arm]
        lines.append(f"| {arm} | {s['B']:.4f} | {s['KL']:.3f} | {s['SPR']:.3f} | {s['n_pass']}/{s['n']} |")
    if not one_target:
        lines += cost_to_mark(runs, order)
    if any("orth_frac" in d["final"] for r in runs.values() for d in r.values()):
        nan = float("nan")
        lines.append("")
        lines.append("Direction readouts (2D and d-dim runs), on the near-barrier points |s - s_saddle| < 0.5 of the final "
                     "forward's paths; the exact column applies the same readout to the exact u* on the same points. Angle "
                     "of the in-plane principal axis (exact = --angle); |cos| between the d-dim principal axis and e; RMS "
                     "of u per extra component x3..xd (n/a at d = 2); helper error split into the part along e and the "
                     "part on the d - 1 complement directions (n/a where not logged).")
        lines.append("")
        lines.append("| arm | seed | d | share of \\|u\\|² off e, learned / exact | in-plane axis angle (deg), learned / exact | "
                     "\\|cos\\| of axis with e | RMS of u per extra component, learned / exact | helper error along e / on complement (nats) |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for arm in order:
            for seed in sorted(runs[arm]):
                d = runs[arm][seed]
                f = d["final"]
                if "orth_frac" not in f:
                    continue
                lines.append(f"| {arm} | {seed} | {d['args'].get('dim', 2)} | {f['orth_frac']:.4f} / {f.get('orth_frac_exact', nan):.4f} | "
                             f"{f['angle_deg']:.2f} / {f.get('angle_deg_exact', nan):.2f} | {f.get('axis_cos', nan):.4f} | "
                             f"{f.get('u_extra_rms', nan):.3f} / {f.get('u_extra_rms_exact', nan):.3f} | "
                             f"{f.get('helper_err_e', nan):.3f} / {f.get('helper_err_perp', nan):.3f} |")
    txt = "\n".join(lines)
    open(os.path.join(folder, "scorecard.md"), "w", encoding="utf-8").write(txt)
    json.dump(summary, open(os.path.join(folder, "scorecard.json"), "w"), indent=1)
    print(txt)

    # probes against training force calls, one colour per arm (first 8 arms), one line per seed
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    for i, arm in enumerate(order[:8]):
        for seed, d in runs[arm].items():
            pr = d["curves"]["probes"]
            x = [p["calls_train"] for p in pr]
            kw = dict(color=SERIES[i], lw=1.3, alpha=0.9, label=arm if seed == min(runs[arm]) else None)
            axs[0].plot(x, [max(p["B_frac"], 1e-4) for p in pr], **kw)
            axs[1].plot(x, [p["KL_to_target"] for p in pr], **kw)
    if one_target:
        axs[0].axhline(g["piB"], color=INK, ls="--", lw=1, label="π(B) (final-round target)")
        if "a0.5_rhoB" in g:          # grids made with --a_list 1.0 have no c = 1 target
            axs[0].axhline(g["a0.5_rhoB"], color=INK2, ls=":", lw=1, label="ρ_c(B) at c = 1")
    else:
        for i, arm in enumerate(order[:8]):
            axs[0].axhline(arm_grid[arm]["piB"], color=SERIES[i], ls="--", lw=1,
                           label="π(B) of the arm's grid" if i == 0 else None)
    axs[0].set_yscale("log")
    axs[1].set_yscale("log")
    axs[0].set_ylabel("fraction of forward paths ending in B")
    axs[1].set_ylabel("KL to the round's exact drift u*_c (nats)")
    for ax in axs:
        ax.set_xlabel("training force calls")
        ax.grid(True, color=GRID, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
    axs[0].legend(fontsize=7, frameon=False)
    fig.suptitle(f"{os.path.basename(folder)}: readout probes during training (512-4096 fresh paths each); one line per seed",
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "probes.png"), dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
