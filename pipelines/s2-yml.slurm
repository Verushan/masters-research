#!/bin/bash -l
#SBATCH -J ZSCEvalS2Yml
#SBATCH -o /home-mscluster/vnaidoo/Coding/masters-research/logs/s2-yml-%A_%a.log
#SBATCH -e /home-mscluster/vnaidoo/Coding/masters-research/logs/s2-yml-%A_%a.err
#SBATCH --partition=batch
#SBATCH -n 1
#SBATCH -c 6
#SBATCH -t 23:50:00

# Experiments A (partner budget) and B (specialists without scripts), Dec 2026:
# stage 2 trained on a population yml written per run by experiments/gen_subset_yml.py.
# Settings are v3's (5 PPO epochs, lr 2.5e-4, 5e6 steps with the schedules at the 2e6
# pace, a checkpoint every 50 updates, best checkpoint at extraction) with the
# hand-shaped reward and NO partner swaps. Pre-registration:
# experiments/report/preregistration-2026-12-09-partner-budget.md.
#
# TASKS: one array index per entry, "SPEC@SEEDS", the seeds run one after another:
#   diverse-k4@1,2,3,4,5   first 4 of the pool's farthest-point order -> fcp-S2-budget-diverse-k4-v3
#   random-k16@1,2         the pool's random draw for (16, seed)      -> fcp-S2-budget-random-k16-v3
#   all@1,2,3              every selectable candidate                 -> fcp-S2-budget-all-v3
#   lspec@1,2  kf@1,2  scriptedns@1,2   Experiment B presets          -> fcp-S2-{preset}-hand-v3
# MODE=extract with EXPS="fcp-S2-... ..." extracts each run's best checkpoint.
#
#   LAYOUT=pantry_cx TASKS="diverse-k1@1,2,3,4,5 ..." sbatch --array=0-N --export=ALL s2-yml.slurm
#   LAYOUT=pantry_cx MODE=extract EXPS="..." sbatch --export=ALL s2-yml.slurm

cd /home-mscluster/vnaidoo/Coding/masters-research/pipelines
if [ -f ../.env ]; then
    export $(grep -v '^#' ../.env | xargs)
fi
if [ "$SHOULD_SOURCE_CONDA" = "true" ]; then
    source ~/anaconda3/etc/profile.d/conda.sh
fi
conda activate zsceval
# .env sets a repo-wide ROLLOUT_THREADS; stage 2 everywhere in this project uses 12.
export ROLLOUT_THREADS=${S2_ROLLOUT_THREADS:-12}

LAYOUT=${LAYOUT:?set LAYOUT}
EXP_TAG=${EXP_TAG:--v3}
STEPS=${STEPS:-5e6}
POOL_JSON=${POOL_JSON:-$PYTHONPATH/../experiments/results/partner_budget/${LAYOUT}_pool.json}
REPO=$PYTHONPATH/..
case $LAYOUT in
    random0|random0_medium|random1|random3|small_corridor|unident_s)
        WB_PROJECT=Overcooked; OBJ=tasks ;;
    *)  WB_PROJECT=Overcooked-new; OBJ=dishes ;;
esac
EGO="--morl_objectives ${OBJ} --lr 2.5e-4 --critic_lr 2.5e-4 --ppo_epoch 5 --save_interval 50"

cd $PYTHONPATH/zsceval/scripts
if [ "${MODE}" = "extract" ]; then
    FLAGS=""; for E in $EXPS; do FLAGS="$FLAGS --exp $E"; done
    python extract_models/extract_S2_models.py --layout $LAYOUT --env $WB_PROJECT -a fcp $FLAGS --checkpoint best || exit 1
    python prep/store_policy_config.py $LAYOUT || exit 1
    for E in $EXPS; do echo "$E: $(ls $POLICY_POOL/$LAYOUT/fcp/s2/$E/ 2>/dev/null | tr '\n' ' ')"; done
    exit 0
fi

read -r -a ALL <<< "$TASKS"
IDX=${SLURM_ARRAY_TASK_ID:-0}
ENTRY=${ALL[$IDX]:?no task at index $IDX}
SPEC=${ENTRY%@*}
SEEDS=$(echo ${ENTRY#*@} | tr ',' ' ')
FAILED=0
for SEED in $SEEDS; do
    case $SPEC in
        diverse-k*|random-k*)
            RULE=${SPEC%-k*}; K=${SPEC#*-k}
            GEN=(--pool_json $POOL_JSON --rule $RULE --k $K --seed $SEED); ARM=budget; SUFFIX="-${SPEC}${EXP_TAG}" ;;
        all)
            GEN=(--pool_json $POOL_JSON --rule all); ARM=budget; SUFFIX="-all${EXP_TAG}" ;;
        lspec|kf)
            GEN=(--preset $SPEC); ARM=$SPEC; SUFFIX="-hand${EXP_TAG}" ;;
        scriptedns)
            GEN=(--preset scripted); ARM=scriptedns; SUFFIX="-hand${EXP_TAG}" ;;
        *) echo "unknown spec $SPEC"; exit 1 ;;
    esac
    NAME="${ARM}${SUFFIX}-s${SEED}"
    OUT=$(python $REPO/experiments/gen_subset_yml.py --layout $LAYOUT --name $NAME "${GEN[@]}") || exit 1
    YML=${OUT% *}
    echo "task ${IDX}: ${SPEC} seed ${SEED} -> fcp-S2-${ARM}${SUFFIX}, $(echo $OUT | awk '{print $2}') partners, ${YML}"
    (cd overcooked && S2_YML="$YML" S2_SCHED_STEPS=2e6 EGO_FLAGS="$EGO" \
        bash shell/train_morl_stage_2.sh $LAYOUT $ARM $SEED $SEED $STEPS "$SUFFIX") || FAILED=$((FAILED + 1))
done
echo "task ${IDX} done at $(date), ${FAILED} failed run(s)"
[ $FAILED -eq 0 ]
