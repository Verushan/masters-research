# Pre-registration: partner budget (Experiment A) and specialists without scripts (Experiment B)

Written 9 December 2026, before any run of either experiment. Plan: "Holiday plan: experiments and
paper" (Claude Doc bfaf4a2b). Kitchen: pantry_cx (unident_s to follow with the same rules).

## Shared settings

- Stage 2 at the v3 settings: 5 PPO epochs, lr 2.5e-4, 5e6 steps with entropy and shaping schedules
  at the 2e6 pace, a checkpoint every 50 updates, the best checkpoint on the training-partner curve
  (`pipelines/s2-yml.slurm`). Hand-shaped reward (`--morl_objectives dishes`, tracked only). **No
  mid-game partner swaps** in any arm of A or B.
- Score: BR-Prox with sampled actions, both seats, against two held-out groups, reported separately:
  the 16 HSP partners (competence bar: best response >= 50, as in Phase 4 v2) and the self-play
  held-out set (bench_sp-cx-lr seeds 8 9 13 15 17, mid and final). The run is the unit.
- Comparisons: exact two-sided permutation test on run-level BR-Prox (`compare_arms.permutation_test`),
  alpha .05, no correction within a family (stated as exploratory where several tests are read
  together).

## Experiment A: how many diverse training partners are enough?

**Pool.** 88 selectable candidates (`experiments/results/partner_budget/pantry_cx_pool.json`): stage-1
self-play agents from the 15 seeds the test set does not use (early, middle, final checkpoints), 12
MORL stage-1 agents at the same three checkpoints, and the 7 scripted specialists. No test partner is
selectable.

**Distance.** Modal-move disagreement on a bank of 2,400 situations from games among selectable
candidates, both seats (`experiments/partner_distance.py`). Jensen-Shannon divergence is recorded as a
second measure only: it puts near-deterministic scripts far from every learned agent even when they
would make the same move.

**Arms.** k = 1, 2, 4, 8, 16 partners chosen by *diverse* (greedy farthest-point: the first k of one
fixed order) or *random* (a fresh draw per run, seed s: `default_rng(1000 k + s)`), and *all* 88.
5 runs each (seeds 1-5): 55 runs.

**Primary questions and tests.**

1. *Does more help?* BR-Prox against log2(k), per rule: slope of a least-squares fit over runs, with a
   permutation test of the slope against 0 (shuffling k labels across runs).
2. *Does choosing for diversity help at a given budget?* diverse vs random at each k (5 vs 5), and
   pooled over k = 2-16 with k as a stratum (stratified permutation: labels shuffled within each k).
3. *How many are enough?* The smallest k whose mean BR-Prox reaches 90% of the *all* arm's mean, per
   rule. Descriptive, with a bootstrap interval over runs.
4. *Against the usual population.* The *all* arm and the best k against `fcp-S2-usual-hand-v3`
   (18 self-play partners, v3, swaps not applicable).

**Reading fixed in advance.** If diverse beats random at small k (2-8) and both curves flatten before
k = 16, a practitioner needs only a handful of well-chosen partners and our earlier results did not
depend on a large population. If only *all* reaches the usual population's score, the worry is
justified and the paper says so. Which groups the diverse rule picked is reported alongside.

## Experiment B: specialists without scripts

**Arms** (10 runs each, seeds 1-10):

| Arm | Training partners | Domain knowledge |
| --- | --- | --- |
| `lspec-hand-v3` | Learned specialists: 4 bias agents (lspec-s1), each rewarded for one sub-goal only (potter: ingredient in pot +3; onion potter: onion potted +3; tomato potter: tomato potted +3; server: dish pickup +3, soup pickup +5, delivery +10), mid and final checkpoints, 8 entries | A list of sub-goal events |
| `kf-hand-v3` | Idle script, uniform-random script, and the six population self-play agents (bench_sp-cx-lr 1-6, final) each taking a random legal move half the time (`epsilon: 0.5`) | None |
| `scriptedns-hand-v3` | The 7 scripted specialists, no swaps | Hand-written scripts |
| References (batch 1) | `scripted-hand-v3` (with swaps), `usual-hand-v3` | |

The learned specialists use ZSC-Eval's bias-agent trainer (`train_bias_agent.py`) with the reward
vector named, 5e6 steps, lr 2.5e-4, 15 epochs (as our HSP partners). Their w1 partners are not used.

**Tests.**

1. Primary: `lspec` vs `usual-hand-v3`, and `lspec` vs `scriptedns`, on HSP BR-Prox.
2. Secondary: `kf` vs `usual-hand-v3`; `scriptedns` vs `scripted-hand-v3` (what swaps add); the same
   on the self-play held-out set.

**Reading fixed in advance.** *Learned specialists can replace scripts* if `lspec` beats the usual
population (p < .05) and is not significantly below `scriptedns`. *Partly* if it beats the usual
population but falls significantly below scripts. *No* if it does not beat the usual population.
Should any learned specialist fail to learn its sub-goal (its w0 event count stays near zero), that
is reported and the arm is still scored as trained.
