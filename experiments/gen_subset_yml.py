"""Write a stage-2 population yml for Experiment A (a training subset) or B (a preset).

Experiment A (partner budget): the subset is fixed by partner_distance.py's committed pool
file, so the cluster and the analysis agree on which partners a run trained with.

    python experiments/gen_subset_yml.py --layout pantry_cx --rule diverse --k 4 --seed 1 \\
        --pool_json experiments/results/partner_budget/pantry_cx_pool.json --name budget-diverse-k4-s1

  rule diverse  the first k of the pool's farthest-point order (the same set for every seed)
  rule random   the pool's random draw for (k, seed)
  rule all      every selectable candidate

Experiment B (specialists without scripts):

    python experiments/gen_subset_yml.py --layout pantry_cx --preset lspec --name lspec
    python experiments/gen_subset_yml.py --layout pantry_cx --preset kf --name kf
    python experiments/gen_subset_yml.py --layout pantry_cx --preset scripted --name scriptedns

  lspec     learned specialists: the w0 agent of each lspec-s1 bias agent (one sub-goal
            rewarded each; seeds 1-4 = potter, onion potter, tomato potter, server), at its
            mid and final checkpoints
  kf        knowledge-free partners: the idle and random scripts, and the six population
            self-play agents (bench_sp-cx-lr seeds 1-6, final) made unreliable: each takes a
            random legal move half the time (env_policy `epsilon`)
  scripted  the scripted specialists (train-scripted.yml), for a no-swap comparison arm

Prints the yml path and the number of frozen partners.
"""

import argparse
import glob
import json
import os
import os.path as osp

import yaml

LSPEC_SEEDS = {1: "potter", 2: "onion_potter", 3: "tomato_potter", 4: "server"}


def adaptive(layout):
    return {"fcp_adaptive": {"policy_config_path": f"{layout}/policy_config/rnn_policy_config.pkl",
                             "featurize_type": "ppo", "train": True}}


def actor(layout, path, **extra):
    return {"policy_config_path": f"{layout}/policy_config/mlp_policy_config.pkl", "featurize_type": "ppo",
            "train": False, "model_path": {"actor": path}, **extra}


def subset(args):
    pool = json.load(open(args.pool_json))
    assert pool["layout"] == args.layout, (pool["layout"], args.layout)
    cands = pool["candidates"]
    if args.rule == "diverse":
        idx = pool["diverse_order"][: args.k]
    elif args.rule == "random":
        idx = pool["random_sets"][f"{args.k}:{args.seed}"]
    else:
        idx = [i for i, c in enumerate(cands) if c["selectable"]]
    assert all(cands[i]["selectable"] for i in idx), "a test partner was selected"
    return {cands[i]["name"]: dict(cands[i]["entry"]) for i in idx}


def preset(args, pool_dir):
    L = args.layout
    if args.preset == "lspec":
        out = {}
        for s, role in LSPEC_SEEDS.items():
            for tag in ("mid", "final"):
                rel = f"{L}/hsp/s1/lspec-s1/hsp{s}_{tag}_w0_actor.pt"
                if not osp.exists(osp.join(pool_dir, rel)):
                    raise SystemExit(f"missing learned specialist {rel}: extract lspec-s1 first")
                out[f"lspec_{role}_{tag}"] = actor(L, rel)
        return out
    if args.preset == "kf":
        out = {f"kf_{s}": {"policy_config_path": f"{L}/policy_config/mlp_policy_config.pkl",
                           "featurize_type": f"script:{s}", "train": False} for s in ("idle", "random")}
        for seed in range(1, 7):
            out[f"kf_noisy_sp{seed}"] = actor(L, f"{L}/fcp/s1/bench_sp-cx-lr/sp{seed}_final_actor.pt", epsilon=0.5)
        return out
    scripts = yaml.safe_load(open(osp.join(pool_dir, L, "fcp", "s2", "train-scripted.yml")))
    return {k: v for k, v in scripts.items() if not v.get("train")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--pool_json")
    ap.add_argument("--rule", choices=["diverse", "random", "all"])
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--preset", choices=["lspec", "kf", "scripted"])
    args = ap.parse_args()
    pool_dir = os.environ["POLICY_POOL"]
    frozen = subset(args) if args.rule else preset(args, pool_dir)
    for name, e in frozen.items():
        if "model_path" in e:
            p = osp.join(pool_dir, e["model_path"]["actor"])
            if not osp.exists(p):
                raise SystemExit(f"{name}: checkpoint missing at {p}")
    pop = {**adaptive(args.layout), **frozen}
    out = osp.join(pool_dir, args.layout, "fcp", "s2", f"train-{args.name}.yml")
    os.makedirs(osp.dirname(out), exist_ok=True)
    import socket
    import uuid

    tmp = f"{out}.{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    text = yaml.safe_dump(pop, sort_keys=False)
    # train_morl_stage_2.sh sizes the population with `grep -c "train: False"`, so the
    # booleans must be written as Python spells them, not YAML's lowercase default.
    text = text.replace("train: false", "train: False").replace("train: true", "train: True")
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, out)
    print(f"{out} {len(frozen)}")


if __name__ == "__main__":
    main()
