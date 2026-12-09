"""Experiment A, step 1: how different are the candidate training partners, and which to pick?

Builds the candidate pool for one kitchen, measures every pair's behavioural distance
without domain knowledge, and fixes the training subsets the partner-budget runs use.

Distance. A shared bank of game situations is gathered from games between random pairs
of candidates (every 8th step, both seats). Each candidate is asked what it would do in
every banked situation, from either seat: a learned agent gives its move probabilities
(stage-1 agents are feed-forward, so the answer depends on the situation alone); a
scripted partner is reset at that situation and asked for its move (sampled several times,
since some scripts are random). The distance between two partners is the mean
share of banked situations in which their most likely moves differ (modal disagreement,
in [0, 1]); the mean Jensen-Shannon divergence between their move distributions is kept as
a second measure (see disagreement_matrix for why it is not the selection distance). Both
need only policies and visited states, not knowledge of the game.

Selection (pre-registered, experiments/report/preregistration-2026-12-09-partner-budget.md):
  diverse   greedy farthest-point: start from the candidate with the largest mean
            distance to all others, then repeatedly add the one whose distance to its
            nearest already-chosen partner is largest. One fixed order; a size-k set is
            its first k.
  random    a fresh uniform draw of k candidates for every training run (seed s, size k:
            numpy default_rng(1000 * k + s)).

Held-out test partners (HSP, held-out self-play seeds) are banked and measured too, but
never selectable: their distance to the nearest training partner feeds Experiment C.

    python experiments/partner_distance.py --layout pantry_cx \\
        --out experiments/results/partner_budget/pantry_cx_pool.json
"""

import argparse
import json
import os
import os.path as osp
import random
import sys

import numpy as np

HERE = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, osp.join(HERE, "..", "zsc-eval"))

KS = [1, 2, 4, 8, 16]
SEEDS = [1, 2, 3, 4, 5]

# Per kitchen: the self-play seeds held out for testing are never candidates.
KITCHENS = {
    "pantry_cx": dict(
        sp_exp="bench_sp-cx-lr", sp_seeds=[s for s in range(1, 21) if s not in (8, 9, 13, 15, 17)],
        morl_exp="bench_morl_ann-cx-lr", morl_seeds=list(range(1, 13)),
        scripts_yml="pantry_cx/fcp/s2/train-scripted.yml",
        test_sp_seeds=[8, 9, 13, 15, 17], test_sp_tags=["mid", "final"],
        hsp_exp="hsp-s1", hsp_seeds=[1, 5, 7, 11, 21, 25, 26, 30, 40, 44, 45, 50, 51, 65, 66, 71],
    ),
}
TAGS = ["init", "mid", "final"]


def candidates(layout, pool):
    import yaml

    k = KITCHENS[layout]
    mlp = f"{layout}/policy_config/mlp_policy_config.pkl"
    out = []

    def actor(name, path, group, selectable):
        if osp.exists(osp.join(pool, path)):
            out.append({"name": name, "kind": "actor", "group": group, "selectable": selectable,
                        "entry": {"policy_config_path": mlp, "featurize_type": "ppo", "train": False,
                                  "model_path": {"actor": path}}})
        else:
            print(f"missing {path}", flush=True)

    for s in k["sp_seeds"]:
        for t in TAGS:
            actor(f"sp{s}_{t}", f"{layout}/fcp/s1/{k['sp_exp']}/sp{s}_{t}_actor.pt", "self-play", True)
    for s in k["morl_seeds"]:
        for t in TAGS:
            actor(f"morl{s}_{t}", f"{layout}/fcp/s1/{k['morl_exp']}/sp{s}_{t}_actor.pt", "morl", True)
    scripts = yaml.safe_load(open(osp.join(pool, k["scripts_yml"])))
    for name, e in scripts.items():
        if str(e.get("featurize_type", "")).startswith("script:"):
            out.append({"name": name, "kind": "script", "group": "scripted", "selectable": True,
                        "script": e["featurize_type"][len("script:"):], "entry": dict(e)})
    for s in k["test_sp_seeds"]:
        for t in k["test_sp_tags"]:
            actor(f"test_sp{s}_{t}", f"{layout}/fcp/s1/{k['sp_exp']}/sp{s}_{t}_actor.pt", "test self-play", False)
    for s in k["hsp_seeds"]:
        actor(f"test_hsp{s}", f"{layout}/hsp/s1/{k['hsp_exp']}/hsp{s}_final_w0_actor.pt", "test HSP", False)
    return out


def load_seat(rg, c, layout):
    if c["kind"] == "script":
        return rg.Seat(("script", c["script"]), layout)
    return rg.Seat(("actor", rg.MLP, c["entry"]["model_path"]["actor"]), layout)


def gather_bank(rg, layout, cands, games, every, seed):
    """Situations from games between random pairs of candidates: (state, obs[2], avail[2])."""
    import torch

    rng = np.random.default_rng(seed)
    env = rg.make_env(layout)
    bank = []
    for g in range(games):
        i, j = rng.choice(len(cands), 2, replace=True)
        seats = [load_seat(rg, cands[i], layout), load_seat(rg, cands[j], layout)]
        random.seed(seed + g)
        np.random.seed(seed + g)
        torch.manual_seed(seed + g)
        grng = np.random.default_rng(seed + g)
        obs, _share, avail = env.reset()
        scripts = [None, None]
        for p, s in enumerate(seats):
            s.reset()
            if s.kind == "script":
                scripts[p] = rg.make_script(s.name, layout)
                scripts[p].reset(env.base_mdp, env.base_env.state, p)
        env.script_agent = scripts
        for t in range(400):
            if t % every == 0:
                bank.append((env.base_env.state.deepcopy(), [np.array(o) for o in obs], [np.array(a) for a in avail]))
            joint = [[s.act(obs[p], avail[p], False, grng)] if s.kind == "actor" else [4] for p, s in enumerate(seats)]
            obs, _share, _r, dones, _info, avail = env.step(np.array(joint))
            if np.all(dones):
                break
    return env, bank


def action_dists(rg, env, layout, c, bank, script_samples=5):
    """(len(bank), 2, n_actions) move probabilities of candidate c in every banked situation."""
    import torch

    from zsceval.envs.overcooked_new.src.overcooked_ai_py.mdp.actions import Action

    n_act = len(Action.ALL_ACTIONS)
    out = np.zeros((len(bank), 2, n_act))
    if c["kind"] == "actor":
        seat = load_seat(rg, c, layout)
        for p in (0, 1):
            obs = np.stack([b[1][p] for b in bank]).astype(np.float32)
            avail = np.stack([b[2][p] for b in bank])
            rnn = np.zeros((len(bank), seat.args.recurrent_N, seat.args.hidden_size), dtype=np.float32)
            with torch.no_grad():
                probs, _ = seat.actor.get_probs(obs, rnn, np.ones((len(bank), 1), dtype=np.float32), avail)
            pr = probs.cpu().numpy().reshape(len(bank), -1)
            out[:, p, :] = pr / pr.sum(1, keepdims=True)
        return out
    mdp = env.base_env.mdp
    stay = Action.ACTION_TO_INDEX[Action.STAY]
    failures = 0
    for p in (0, 1):
        for n, (state, _obs, _avail) in enumerate(bank):
            for r in range(script_samples):
                random.seed(10_000 * n + r)
                np.random.seed(10_000 * n + r)
                try:
                    agent = rg.make_script(c["script"], layout)
                    agent.reset(mdp, state, p)
                    a = Action.ACTION_TO_INDEX[agent.step(mdp, state, p)]
                except Exception:  # a script that cannot plan from this situation stands still
                    a, failures = stay, failures + 1
                out[n, p, a] += 1.0 / script_samples
    if failures:
        print(f"  {c['name']}: {failures} script queries failed and counted as STAY", flush=True)
    c["script_failures"] = failures
    return out


def js_matrix(dists):
    """Mean Jensen-Shannon divergence (base 2) between every pair of candidates."""
    n = len(dists)
    eps = 1e-12
    D = np.zeros((n, n))
    for i in range(n):
        p = dists[i]
        for j in range(i + 1, n):
            q = dists[j]
            m = 0.5 * (p + q)
            js = 0.5 * (p * (np.log2(p + eps) - np.log2(m + eps))).sum(-1) + \
                0.5 * (q * (np.log2(q + eps) - np.log2(m + eps))).sum(-1)
            D[i, j] = D[j, i] = float(js.mean())
    return D


def disagreement_matrix(dists):
    """Share of banked situations (both seats) in which two candidates' most likely moves differ.

    The selection distance. Jensen-Shannon is kept as a second measure, but it puts any
    near-deterministic partner (a script) far from every stochastic one even when they
    would make the same move, so it would favour scripts for being certain rather than
    for behaving differently. Comparing most likely moves treats both kinds alike.
    """
    modes = np.stack([d.argmax(-1) for d in dists])  # (n, bank, 2)
    n = len(dists)
    D = np.zeros((n, n))
    for i in range(n):
        D[i] = (modes != modes[i]).mean(axis=(1, 2))
    return D


def farthest_point(D, idx):
    sub = D[np.ix_(idx, idx)]
    order = [int(np.argmax(sub.mean(1)))]
    while len(order) < len(idx):
        mind = sub[:, order].min(1)
        mind[order] = -1
        order.append(int(np.argmax(mind)))
    return [idx[i] for i in order]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", required=True, choices=sorted(KITCHENS))
    ap.add_argument("--games", type=int, default=48)
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import render_gameplay as rg

    pool = os.environ["POLICY_POOL"]
    cands = candidates(args.layout, pool)
    sel = [i for i, c in enumerate(cands) if c["selectable"]]
    print(f"{len(cands)} candidates, {len(sel)} selectable", flush=True)
    # The bank comes from games among selectable candidates only: the situations a
    # practitioner's own partners produce, not the test partners'.
    env, bank = gather_bank(rg, args.layout, [cands[i] for i in sel], args.games, args.every, args.seed)
    print(f"bank: {len(bank)} situations x 2 seats", flush=True)
    dists = []
    for n, c in enumerate(cands):
        dists.append(action_dists(rg, env, args.layout, c, bank))
        if n % 10 == 0:
            print(f"  move distributions: {n + 1}/{len(cands)}", flush=True)
    D_js = js_matrix(dists)
    D = disagreement_matrix(dists)
    order = farthest_point(D, sel)
    random_sets = {f"{k}:{s}": sorted(int(i) for i in np.random.default_rng(1000 * k + s).choice(sel, k, replace=False))
                   for k in KS for s in SEEDS}
    test = [i for i, c in enumerate(cands) if not c["selectable"]]
    out = {
        "layout": args.layout, "ks": KS, "seeds": SEEDS, "bank_size": len(bank),
        "candidates": [{k: v for k, v in c.items()} for c in cands],
        "distance": D.round(5).tolist(),
        "distance_measure": "modal-move disagreement (selection); js = Jensen-Shannon (secondary)",
        "distance_js": D_js.round(5).tolist(),
        "diverse_order": order,
        "random_sets": random_sets,
        "summary": {
            "mean_distance_selectable": float(D[np.ix_(sel, sel)][np.triu_indices(len(sel), 1)].mean()),
            "diverse_groups_first16": [cands[i]["group"] for i in order[:16]],
            "nearest_selectable_to_test": {cands[t]["name"]: float(D[t, sel].min()) for t in test},
        },
    }
    os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print("diverse order (first 16):", [cands[i]["name"] for i in order[:16]])
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
