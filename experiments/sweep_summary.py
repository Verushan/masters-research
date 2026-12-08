"""Hyperparameter sweep on the complex-dish kitchens, scored by the pre-registered rules.

experiments/report/preregistration-2026-11-10-convergence.md fixed the comparison: each
variant is 6 seeds x 2 kitchens = 12 runs, against the base (bench_sp-cx-lr) on the same
seeds; a variant reduces collapse if Fisher's exact test (or the log-rank test on time to
collapse) gives p < .05 in the right direction. Classes come from convergence_audit.py.
Old-kitchen self-play (bench_sp on unident_s and random1, same pipeline at the default lr)
is reported alongside, as the "is it the kitchen?" contrast.

The arm named bench_sp-cx-lr-ppo5 is NOT the 5-epoch variant: its --ppo_epoch 5 was overridden
(fixed in zsc-eval d63cfb2), so it is the base configuration re-run on the same seeds three weeks
later. It is reported as an A/A replicate: any difference from the base is run-to-run noise.
The real variant is bench_sp-cx-lr-ppo5fix.

    python experiments/sweep_summary.py --out experiments/results/sweep_summary.json
"""

import argparse
import json
import os.path as osp
import sys
from collections import Counter

import numpy as np
from scipy import stats

HERE = osp.dirname(osp.abspath(__file__))
RESULTS = osp.join(HERE, "results", "convergence")
sys.path.insert(0, HERE)
from analyze_convergence import clopper_pearson, kaplan_meier, logrank  # noqa: E402
from compare_arms import permutation_test  # noqa: E402

BASE = "bench_sp-cx-lr"
VARIANTS = {
    BASE: "half lr (base)",
    # Trained before d63cfb2, when train_morl_benchmark.sh put EXTRA_FLAGS before its own
    # --ppo_epoch 15: these runs are the base config again, i.e. an A/A replicate.
    "bench_sp-cx-lr-ppo5": "base replicate (A/A)",
    "bench_sp-cx-lr-ppo5fix": "5 PPO epochs",
    "bench_sp-cx-lr-mb4": "4 minibatches",
    "bench_sp-cx-lr-clip01": "clip 0.1",
    "bench_sp-cx-lr-lrdecay": "lr decays to 0",
    "bench_sp-cx-lr-shapekeep": "shaping never fades",
    "bench_sp-cx-lr-ent0": "final entropy 0.001",
    "bench_sp-cx": "default lr (pilot)",
}
KITCHENS = ("unident_s_cx", "pantry_cx")
OLD = {("unident_s", "bench_sp"): "old open kitchen", ("random1", "bench_sp"): "old random1"}


def runs_of(layout, exp, seeds):
    path = osp.join(RESULTS, f"{layout}_{exp}.json")
    if not osp.exists(path):
        return []
    out = []
    for s, r in json.load(open(path))["runs"].items():
        if seeds is None or int(str(s).split("_")[0]) in seeds:
            o = r["offline"]
            ended = o["class"] in ("declined", "collapsed") and "collapse_step" in o
            out.append({"layout": layout, "seed": s, "class": o["class"], "peak": o["peak"], "final": o["final"],
                        "time": o["collapse_step"] if ended else r["checkpoints"][-1]["step"], "event": int(ended)})
    return out


def describe(rows):
    n = len(rows)
    c = Counter(r["class"] for r in rows)
    fail = c["declined"] + c["collapsed"]
    conv = n - c["not converged"]
    return {"n": n, "counts": dict(c), "converged": conv, "failed": fail, "collapsed": c["collapsed"],
            "failed_ci": clopper_pearson(fail, n) if n else None,
            "mean_peak": float(np.mean([r["peak"] for r in rows])) if n else None,
            "mean_final": float(np.mean([r["final"] for r in rows])) if n else None,
            "km_median": kaplan_meier([r["time"] for r in rows], [r["event"] for r in rows])[1] if n else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="*", type=int, default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    seeds = set(args.seeds)
    table, tests = {}, {}
    rows = {exp: [r for L in KITCHENS for r in runs_of(L, exp, seeds)] for exp in VARIANTS}
    base = rows[BASE]
    print(f"Pooled over {', '.join(KITCHENS)}, seeds {sorted(seeds)} (pilot: seeds 1-3 only)")
    print(f"   {'variant':22s}  n  converged  stable  declined  collapsed   peak  final   "
          f"vs base: failed (Fisher p)  log-rank p  final (perm p)")
    for exp, label in VARIANTS.items():
        rr = rows[exp]
        if not rr:
            print(f"   {label:22s}  (not audited yet)")
            continue
        d = describe(rr)
        table[exp] = {"label": label, **d, "per_kitchen": {L: describe([r for r in rr if r["layout"] == L])
                                                            for L in KITCHENS}}
        line = (f"   {label:22s} {d['n']:2d}  {d['converged']:9d}  {d['counts'].get('stable', 0):6d}  "
                f"{d['counts'].get('declined', 0):8d}  {d['collapsed']:9d}  {d['mean_peak']:5.0f}  {d['mean_final']:5.0f}")
        if exp != BASE:
            b = describe(base)
            _, pf = stats.fisher_exact([[d["failed"], d["n"] - d["failed"]], [b["failed"], b["n"] - b["failed"]]])
            _, pc = stats.fisher_exact([[d["converged"], d["n"] - d["converged"]],
                                        [b["converged"], b["n"] - b["converged"]]])
            plr = logrank([r["time"] for r in rr], [r["event"] for r in rr],
                          [r["time"] for r in base], [r["event"] for r in base])
            dfin, pfin, *_ = permutation_test([r["final"] for r in rr], [r["final"] for r in base])
            tests[exp] = {"fisher_failed_p": float(pf), "fisher_converged_p": float(pc), "logrank_p": plr,
                          "final_diff": float(dfin), "final_p": float(pfin)}
            line += (f"   {d['failed']}/{d['n']} vs {b['failed']}/{b['n']} (p={pf:.3f})"
                     f"  {plr if plr is None else round(plr, 3)}  {dfin:+.0f} (p={pfin:.3f})")
        print(line)
    old = [r for (L, exp) in OLD for r in runs_of(L, exp, None)]
    if old:
        d = describe(old)
        conv_base = [r for r in base]
        b = describe(conv_base)
        _, p = stats.fisher_exact([[d["failed"], d["converged"] - d["failed"]], [b["failed"], b["converged"] - b["failed"]]])
        table["old_kitchens"] = {"label": "old kitchens, default lr", **d}
        tests["old_kitchens"] = {"fisher_failed_given_converged_p": float(p)}
        print(f"\n   old kitchens (unident_s + random1, bench_sp, lr 5e-4, 2M): n={d['n']}, converged {d['converged']}, "
              f"declined/collapsed {d['failed']}; vs complex-kitchen base among converged runs "
              f"{b['failed']}/{b['converged']}: Fisher p={p:.3f}")
    with open(args.out, "w") as fh:
        json.dump({"seeds": sorted(seeds), "variants": table, "tests": tests}, fh, indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
