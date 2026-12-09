#!/bin/bash
# Holiday batch 1 (9 Dec 2026): everything that re-runs an existing, tested pipeline
# with the one change the sweep found (5 PPO epochs instead of 15). Run from the workstation:
#   ssh cluster 'bash -s' < pipelines/queue-2026-12-09-holiday1.sh
#
# 1. Stage 2 "v3": the four Phase-4 arms (specialists / usual population x hand / MORL),
#    10 seeds per kitchen, identical to v2 except --ppo_epoch 5 (same populations, same
#    5e6 steps with schedules at the 2e6 pace, best checkpoint). Then cross-play against
#    the 16 HSP partners and the self-play held-out set, and the fill-in suite.
#    Question: does the specialist result hold when training is no longer unstable?
# 2. Stage 1 at 5 epochs on the complex kitchens: bench_sp seeds 7-12 (1-6 exist as
#    bench_sp-cx-lr-ppo5fix) and bench_morl_ann seeds 1-12. For the hyperparameter
#    section, and to check the dish result (MORL -> mixed dishes) survives the fix.
# 3. Dead ends retried at 5 epochs (bigbatch): random1_cx, where no run learned in the
#    October pilot (bench_sp and MORL, 6 seeds each), and the two kitchens built but never
#    trained on, doorway_cx and bigkitchen_cx (bench_sp, 6 seeds), for the kitchen section.
cd ~/Coding/masters-research && git fetch -q && B=~/untracked-backup-dec09 && mkdir -p $B && git diff --name-only --diff-filter=A HEAD origin/worktree-partner-effects | while read f; do [ -e "$f" ] && mkdir -p $B/$(dirname $f) && mv "$f" "$B/$f"; done; for f in $(git diff --name-only | grep -v "^zsc-eval$"); do mkdir -p $B/$(dirname $f); cp $f $B/$f; git checkout -- $f; done; (cd zsc-eval && git checkout -- zsceval/envs/overcooked_new/src/overcooked_ai_py/data/planners/ 2>/dev/null); git pull -q origin worktree-partner-effects && git submodule update -q --init zsc-eval
git log -1 --oneline
grep -q '"${extra_flags\[@\]}" \\$' zsc-eval/zsceval/scripts/overcooked/shell/train_morl_benchmark.sh || { echo "stale checkout (EXTRA_FLAGS fix missing); not submitting"; exit 1; }
cd pipelines
PB="-p batch -c 6 -t 23:50:00 --exclude=mscluster74,mscluster185"
PBB="-p bigbatch -c 6 -t 47:50:00 --exclude=mscluster74,mscluster185"
unset INCLUDE FAMILY SCRIPT_PARTNERS REPEAT EXP_TAG ARM LAYOUTS SEEDS S2_SCHED_STEPS S2_LR_FLAGS S2_CHECKPOINT STEPS MORL_TEAM_TASK ENT_FINAL ANN_WEIGHTS DISH_FLAGS EXP_SUFFIX
LR="--lr 2.5e-4 --critic_lr 2.5e-4"
P5="$LR --ppo_epoch 5"

# 1. Stage 2 v3.
SPEC=""; for a in hand dishann; do for s in 1 3 5 7 9; do SPEC="$SPEC $a:$s-$((s+1))"; done; done
declare -A S2X
s2() {  # layout pop [env...]
  local L=$1 POPN=$2; shift 2
  local T=$(env LAYOUT=$L POP=$POPN STEPS=5e6 EXP_TAG=-v3 SPEC="$SPEC" ARMS="hand dishann" S2_SCHED_STEPS=2e6 S2_LR_FLAGS="$P5 --save_interval 50" "$@" \
      sbatch --parsable --array=0-9 $PB --export=ALL fillin-train.slurm)
  local E=$(env LAYOUT=$L POP=$POPN EXP_TAG=-v3 ARMS="hand dishann" MODE=extract S2_CHECKPOINT=best "$@" \
      sbatch --parsable --dependency=afterok:$T $PB --export=ALL fillin-train.slurm)
  S2X[$L]="${S2X[$L]}:$E"; echo "$L $POPN v3: train=$T extract=$E"
}
s2 unident_s_cx partial SCRIPT_PARTNERS="potter server idle onion_potter tomato_potter"
s2 pantry_cx scripted
s2 unident_s_cx usual INCLUDE=unident_s_cx/fcp/s2/train-bench_sp-cx-lr.yml SCRIPT_PARTNERS=none
s2 pantry_cx usual INCLUDE=pantry_cx/fcp/s2/train-bench_sp-cx-lr.yml SCRIPT_PARTNERS=none

declare -A ARMS3=([unident_s_cx]="partial-hand-v3 partial-dishann-v3 usual-hand-v3 usual-dishann-v3"
                  [pantry_cx]="scripted-hand-v3 scripted-dishann-v3 usual-hand-v3 usual-dishann-v3")
declare -A EXPS3=([unident_s_cx]="fcp-S2-partial-hand-v3 fcp-S2-partial-dishann-v3 fcp-S2-usual-hand-v3 fcp-S2-usual-dishann-v3"
                  [pantry_cx]="fcp-S2-scripted-hand-v3 fcp-S2-scripted-dishann-v3 fcp-S2-usual-hand-v3 fcp-S2-usual-dishann-v3")
declare -A HO=([unident_s_cx]="7 9 10 12 15 16 17 19 20" [pantry_cx]="8 9 13 15 17")
for L in unident_s_cx pantry_cx; do
  D="--dependency=afterok${S2X[$L]}"
  H=$(env LAYOUT=$L ARMS="${ARMS3[$L]}" REF_S2="" S1_ARM="bench_sp-cx-lr bench_morl_ann-cx-lr" S1_SEEDS="1 2 3 4 5 6" HELDOUT_ONLY=1 SKIP_EXTRACT=1 \
      TAG=_hsp_v3 PARTNER_GROUP=heldout_hsp HELDOUT_ARGS="--heldout hsp --hsp_partners auto" sbatch --parsable $D $PB --export=ALL fillin-crossplay.slurm)
  S=$(env LAYOUT=$L ARMS="${ARMS3[$L]}" REF_S2="" S1_ARM="bench_sp-cx-lr bench_morl_ann-cx-lr" S1_SEEDS="1 2 3 4 5 6" HELDOUT_ONLY=1 SKIP_EXTRACT=1 \
      TAG=_sp_v3 PARTNER_GROUP=heldout HELDOUT_ARGS="--heldout sp --heldout_exp bench_sp-cx-lr --heldout_seeds ${HO[$L]} --heldout_tags mid final" \
      sbatch --parsable $D $PB --export=ALL fillin-crossplay.slurm)
  F=$(env OUT=../experiments/results/fillin/$L-v3 MANIFEST_ARGS="--s1_arms --s2_exps ${EXPS3[$L]}" BASE=s2_usual-hand-v3 \
      METRICS=fillin_metrics_${L}_v3.json REFERENCE_SEEDS="1 2 3" sbatch --parsable $D $PB --export=ALL fillin-suite.sh $L)
  echo "$L scoring: hsp-crossplay=$H sp-crossplay=$S fillin=$F"
done

# 2. Stage 1 at 5 epochs (batch).
j=$(env LAYOUTS="unident_s_cx pantry_cx" SEEDS="7 8 9 10 11 12" DISH_FLAGS="$P5" EXP_SUFFIX=-cx-lr-ppo5fix \
    sbatch --parsable --array=0-11 $PB --export=ALL dish-pilot.slurm); echo "bench_sp ppo5fix seeds 7-12: $j"
j=$(env LAYOUTS="unident_s_cx pantry_cx" SEEDS="1 2 3 4 5 6 7 8 9 10 11 12" ARM=bench_morl_ann MORL_TEAM_TASK=1 DISH_FLAGS="$P5" EXP_SUFFIX=-cx-lr-ppo5fix \
    sbatch --parsable --array=0-23 $PB --export=ALL dish-pilot.slurm); echo "bench_morl_ann ppo5fix seeds 1-12: $j"

# 3. Dead ends at 5 epochs (bigbatch).
j=$(env LAYOUTS="random1_cx" SEEDS="1 2 3 4 5 6" DISH_FLAGS="$P5" EXP_SUFFIX=-cx-lr-ppo5fix \
    sbatch --parsable --array=0-5 $PBB --export=ALL dish-pilot.slurm); echo "random1_cx bench_sp: $j"
j=$(env LAYOUTS="random1_cx" SEEDS="1 2 3 4 5 6" ARM=bench_morl_ann MORL_TEAM_TASK=1 DISH_FLAGS="$P5" EXP_SUFFIX=-cx-lr-ppo5fix \
    sbatch --parsable --array=0-5 $PBB --export=ALL dish-pilot.slurm); echo "random1_cx bench_morl_ann: $j"
j=$(env LAYOUTS="doorway_cx bigkitchen_cx" SEEDS="1 2 3 4 5 6" DISH_FLAGS="$P5" EXP_SUFFIX=-cx-lr-ppo5fix \
    sbatch --parsable --array=0-11 $PBB --export=ALL dish-pilot.slurm); echo "doorway/bigkitchen bench_sp: $j"
squeue -u $USER -h | wc -l; squeue -u $USER -h -r | wc -l
