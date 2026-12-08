"""Which MORL shaping term sends agents to the valuable mixed dishes?

Reads the convergence audit (convergence_audit.py records the recipe of every delivery in
both game sets of every replayed checkpoint) for the full MORL arm, its ablations (one dense
objective removed each) and the hand-shaped arm. Per run, at its confirmed peak checkpoint and
over its last 3 checkpoints: big mixed dishes (5 ingredients) and onion soups per game, and the
big-mixed share of on-menu deliveries. Arms are compared with full MORL by the exact
permutation test over runs that converged (a run that never cooks has no dish preference).

    python experiments/analyze_ablation_dishes.py --out experiments/results/ablation_dishes.json
"""

import argparse
import json
import os.path as osp
import sys

import numpy as np

HERE = osp.dirname(osp.abspath(__file__))
RESULTS = osp.join(HERE, "results")
sys.path.insert(0, HERE)
from analyze_dish_traj import dish_class  # noqa: E402
from compare_arms import permutation_test  # noqa: E402

BASE = "bench_morl_ann-cx-lr"
ARMS = {
    "bench_sp-cx-lr": "hand-shaped",
    BASE: "MORL (all terms)",
    "bench_morl_ann-cx-lr-norq": "MORL without recipe_quality",
    "bench_morl_ann-cx-lr-nocoord": "MORL without coordination",
    "bench_morl_ann-cx-lr-noprep": "MORL without ingredient_prep",
}


def mix(checkpoints, menu):
    games = sum(len(c["A"]) + len(c["B"]) for c in checkpoints)
    per = {"big mixed": 0, "onion soup": 0, "on menu": 0}
    for c in checkpoints:
        for k in ("dishes_A", "dishes_B"):
            for code, n in c[k].items():
                cls = dish_class(code, menu)
                if cls in per:
                    per[cls] += n
                if cls != "off-menu":
                    per["on menu"] += n
    return {"big_per_game": per["big mixed"] / games, "onion_per_game": per["onion soup"] / games,
            "big_share": per["big mixed"] / per["on menu"] if per["on menu"] else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layouts", nargs="*", default=["unident_s_cx", "pantry_cx"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[1, 2, 3, 4, 5, 6],
                    help="Seeds compared (the ablations ran 1-6)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = {}
    for layout in args.layouts:
        menu = json.load(open(osp.join(RESULTS, "dish_traj", f"{layout}_bench_sp-cx-lr.json")))["menu"]
        table = {}
        for exp, label in ARMS.items():
            path = osp.join(RESULTS, "convergence", f"{layout}_{exp}.json")
            if not osp.exists(path):
                continue
            runs = {int(s): r for s, r in json.load(open(path))["runs"].items() if int(s) in args.seeds}
            rows = {}
            for s, r in sorted(runs.items()):
                ck = r["checkpoints"]
                o = r["offline"]
                i = [c["step"] for c in ck].index(o["peak_step"])
                rows[s] = {"class": o["class"], "peak": o["peak"], "final": o["final"],
                           "at_peak": mix(ck[max(0, i - 1): i + 2], menu), "at_end": mix(ck[-3:], menu)}
            table[exp] = {"label": label, "runs": rows}
        print(f"\n== {layout} (seeds {args.seeds}; dish columns over runs that converged)")
        print(f"   {'arm':32s} conv  peak  final   big/game@peak  onion/game@peak  big share@peak  big share@end")
        for exp, t in table.items():
            conv = [r for r in t["runs"].values() if r["class"] != "not converged"]
            f = lambda key, sub: np.mean([r[sub][key] for r in conv if r[sub][key] is not None]) if conv else float("nan")  # noqa: E731
            t["summary"] = {"converged": len(conv), "n": len(t["runs"]),
                            "peak": float(np.mean([r["peak"] for r in t["runs"].values()])),
                            "final": float(np.mean([r["final"] for r in t["runs"].values()])),
                            **{f"{k}@{sub}": float(f(k, sub)) for k in ("big_per_game", "onion_per_game", "big_share")
                               for sub in ("at_peak", "at_end")}}
            s = t["summary"]
            print(f"   {t['label']:32s} {s['converged']}/{s['n']}  {s['peak']:4.0f}  {s['final']:5.0f}   "
                  f"{s['big_per_game@at_peak']:13.2f}  {s['onion_per_game@at_peak']:15.2f}  "
                  f"{s['big_share@at_peak']:14.2f}  {s['big_share@at_end']:13.2f}")
        tests = {}
        if BASE in table:
            base_conv = [r for r in table[BASE]["runs"].values() if r["class"] != "not converged"]
            for exp, t in table.items():
                if exp == BASE:
                    continue
                conv = [r for r in t["runs"].values() if r["class"] != "not converged"]
                for key in ("big_share", "big_per_game"):
                    a = [r["at_peak"][key] for r in conv if r["at_peak"][key] is not None]
                    b = [r["at_peak"][key] for r in base_conv if r["at_peak"][key] is not None]
                    if len(a) > 1 and len(b) > 1:
                        d, p, *_ = permutation_test(a, b)
                        tests[f"{exp} vs {BASE}: {key}@peak"] = {"diff": float(d), "p": float(p)}
                        print(f"   {t['label']:32s} vs MORL: {key}@peak {d:+.2f} (p={p:.3f})")
        out[layout] = {"arms": table, "tests": tests}
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
