#!/bin/bash
# Experiments A (partner budget) and B (specialists without scripts) on pantry_cx, 9 Dec 2026.
#   ssh cluster 'bash -s' < pipelines/queue-2026-12-09-expAB.sh
# Pre-registration: experiments/report/preregistration-2026-12-09-partner-budget.md.
# Needs the learned specialists submitted earlier (hsp-partners.slurm, EXP=lspec-s1, jobs
# LSPEC_JOBS) for B's lspec arm; everything else is self-contained.
cd ~/Coding/masters-research && git fetch -q && B=~/untracked-backup-dec09b && mkdir -p $B && git diff --name-only --diff-filter=A HEAD origin/worktree-partner-effects | while read f; do [ -e "$f" ] && mkdir -p $B/$(dirname $f) && mv "$f" "$B/$f"; done; for f in $(git diff --name-only | grep -v "^zsc-eval$"); do mkdir -p $B/$(dirname $f); cp $f $B/$f; git checkout -- $f; done; (cd zsc-eval && git checkout -- zsceval/envs/overcooked_new/src/overcooked_ai_py/data/planners/ 2>/dev/null); git pull -q origin worktree-partner-effects && git submodule update -q --init zsc-eval
git log -1 --oneline
grep -q policy_epsilon zsc-eval/zsceval/envs/wrappers/env_policy.py && test -f experiments/results/partner_budget/pantry_cx_pool.json \
    || { echo "stale checkout; not submitting"; exit 1; }
cd pipelines
PB="-p batch -c 6 -t 23:50:00 --exclude=mscluster74,mscluster185"
PBB="-p bigbatch -c 6 -t 47:50:00 --exclude=mscluster74,mscluster185"
unset INCLUDE FAMILY SCRIPT_PARTNERS REPEAT ARM LAYOUTS SEEDS S2_SCHED_STEPS S2_LR_FLAGS S2_CHECKPOINT STEPS MORL_TEAM_TASK ENT_FINAL ANN_WEIGHTS DISH_FLAGS EXP_SUFFIX MODE EXPS TASKS
L=pantry_cx
LSPEC_JOBS=${LSPEC_JOBS:-103818:103819:103820:103821}
S5="1,2,3,4,5"; S10="6,7,8,9,10"
XP_COMMON="REF_S2= S1_ARM=bench_sp-cx-lr S1_SEEDS=1 HELDOUT_ONLY=1 SKIP_EXTRACT=1"

# A: 11 tasks (5 seeds each, one after another) on bigbatch.
TASKS_A=""; EXPS_A=""; ARMS_A=""
for r in diverse random; do for k in 1 2 4 8 16; do
  TASKS_A="$TASKS_A $r-k$k@$S5"; EXPS_A="$EXPS_A fcp-S2-budget-$r-k$k-v3"; ARMS_A="$ARMS_A budget-$r-k$k-v3"
done; done
TASKS_A="$TASKS_A all@$S5"; EXPS_A="$EXPS_A fcp-S2-budget-all-v3"; ARMS_A="$ARMS_A budget-all-v3"
TA=$(env LAYOUT=$L TASKS="$TASKS_A" sbatch --parsable --array=0-10 $PBB --export=ALL s2-yml.slurm)
XA=$(env LAYOUT=$L MODE=extract EXPS="$EXPS_A" sbatch --parsable --dependency=afterany:$TA $PBB --export=ALL s2-yml.slurm)
HA=$(env LAYOUT=$L ARMS="$ARMS_A" SEEDS="1 2 3 4 5" $XP_COMMON TAG=_hsp_budget PARTNER_GROUP=heldout_hsp \
     HELDOUT_ARGS="--heldout hsp --hsp_partners auto" sbatch --parsable --dependency=afterok:$XA $PBB --export=ALL fillin-crossplay.slurm)
SA=$(env LAYOUT=$L ARMS="$ARMS_A" SEEDS="1 2 3 4 5" $XP_COMMON TAG=_sp_budget PARTNER_GROUP=heldout \
     HELDOUT_ARGS="--heldout sp --heldout_exp bench_sp-cx-lr --heldout_seeds 8 9 13 15 17 --heldout_tags mid final" \
     sbatch --parsable --dependency=afterok:$XA $PBB --export=ALL fillin-crossplay.slurm)
echo "A: train=$TA extract=$XA hsp-crossplay=$HA sp-crossplay=$SA"

# B on batch: learned specialists extracted once trained, then three arms x 10 seeds.
LX=$(sbatch --parsable --dependency=afterany:$LSPEC_JOBS -p batch -c 2 -t 04:00:00 --exclude=mscluster74,mscluster185 \
     --wrap "cd ~/Coding/masters-research && export \$(grep -v '^#' .env | xargs) && source ~/anaconda3/etc/profile.d/conda.sh && conda activate zsceval && cd zsc-eval/zsceval/scripts && python extract_models/extract_bias_agents_models.py $L Overcooked-new lspec-s1 && ls \$POLICY_POOL/$L/hsp/s1/lspec-s1/")
TB1=$(env LAYOUT=$L TASKS="lspec@$S5 lspec@$S10" sbatch --parsable --array=0-1 --dependency=afterok:$LX $PB --export=ALL s2-yml.slurm)
TB2=$(env LAYOUT=$L TASKS="kf@$S5 kf@$S10 scriptedns@$S5 scriptedns@$S10" sbatch --parsable --array=0-3 $PB --export=ALL s2-yml.slurm)
EXPS_B="fcp-S2-lspec-hand-v3 fcp-S2-kf-hand-v3 fcp-S2-scriptedns-hand-v3"
XB=$(env LAYOUT=$L MODE=extract EXPS="$EXPS_B" sbatch --parsable --dependency=afterany:$TB1:$TB2 $PB --export=ALL s2-yml.slurm)
HB=$(env LAYOUT=$L ARMS="lspec-hand-v3 kf-hand-v3 scriptedns-hand-v3" SEEDS="1 2 3 4 5 6 7 8 9 10" $XP_COMMON TAG=_hsp_expB \
     PARTNER_GROUP=heldout_hsp HELDOUT_ARGS="--heldout hsp --hsp_partners auto" sbatch --parsable --dependency=afterok:$XB $PB --export=ALL fillin-crossplay.slurm)
SB=$(env LAYOUT=$L ARMS="lspec-hand-v3 kf-hand-v3 scriptedns-hand-v3" SEEDS="1 2 3 4 5 6 7 8 9 10" $XP_COMMON TAG=_sp_expB \
     PARTNER_GROUP=heldout HELDOUT_ARGS="--heldout sp --heldout_exp bench_sp-cx-lr --heldout_seeds 8 9 13 15 17 --heldout_tags mid final" \
     sbatch --parsable --dependency=afterok:$XB $PB --export=ALL fillin-crossplay.slurm)
echo "B: lspec-extract=$LX train=$TB1,$TB2 extract=$XB hsp-crossplay=$HB sp-crossplay=$SB"
echo "queued: batch $(squeue -u $USER -h -r -p batch | wc -l), bigbatch $(squeue -u $USER -h -r -p bigbatch | wc -l)"
