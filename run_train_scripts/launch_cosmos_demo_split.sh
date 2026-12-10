#!/bin/bash
# PROVOLA end-to-end (demo_encoder=cosmos) on another generalisation split + automatic VLA-Bench eval.
# Same recipe as launch_cosmos_demo.sh (stage 1 adapter-only 1 epoch, stage 2 full STAGE2_EPOCHS epochs,
# distillation from the frozen language teacher of that split), but the split and teacher are parameters
# and each final checkpoint is evaluated as soon as it exists.
# Usage: nohup setsid run_train_scripts/launch_cosmos_demo_split.sh <L1|L1c|L3> [ann|vidonly] > log 2>&1 &
#   L3 = ur5e_pick_place_rm_12_13_14_15        (eval: TD 12 tasks, OTD = tasks 12-15 / red box)
#   L1 = ur5e_pick_place_removed_spawn_regions (eval: training spawn regions, held-out spawn regions)
#   L1c = ur5e_pick_place_rm_central_spawn     (central spawn region removed for every object; same evals as L1)
set -uo pipefail
LEVEL=$1; VAR=${2:-vidonly}
L=/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/lerobot/lerobot; cd $L
BENCH=/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/VLA-Benchmark/robosuite_test
case $VAR in ann) FEAT=fps4 ;; vidonly) FEAT=baseline_fps4 ;; *) echo "unknown variant $VAR"; exit 1 ;; esac
case $LEVEL in
  L3) DS=ur5e_pick_place_rm_12_13_14_15; TEACHER=$L/outputs/ur5e_vla_jepa_rm121314_gripperfix_seed2/checkpoints/076000/pretrained_model
      EVALS=("otdfalse false false" "otdtrue true false") ;;          # tag otd change_spawn_regions
  L1c) DS=ur5e_pick_place_rm_central_spawn; TEACHER=$L/outputs/ur5e_vla_jepa_rmcentral_gripperfix/checkpoints/076000/pretrained_model
      EVALS=("trainreg false false" "heldoutreg true true") ;;
  L1) DS=ur5e_pick_place_removed_spawn_regions; TEACHER=$L/outputs/ur5e_vla_jepa_removedspawn_gripperfix_seed2/checkpoints/076000/pretrained_model
      EVALS=("trainreg false false" "heldoutreg true true") ;;
  *) echo "unknown level $LEVEL"; exit 1 ;;
esac
STAGE2_EPOCHS=${STAGE2_EPOCHS:-3}
STAGE2_LR=${STAGE2_LR:-2e-5}
COSMOS_ARGS="--policy.demo_feature_dir=$L/analysis/cosmos_demo_features/features/$FEAT --policy.demo_feature_key=ans_24 --policy.demo_num_tokens=16 --policy.demo_distill_weight=1.0 --policy.demo_distill_teacher_path=$TEACHER"
export CONDITIONING=demo DEMO_ENCODER=cosmos DATASET_NAME=$DS COLOR_AUG=0 REINIT_MODULES='[]'
export WANDB_ENABLE=${WANDB_ENABLE:-false}
EVAL_LOG=$L/analysis/cosmos_e2e_training/eval_jobs.txt

submit() {  # $1 = job name, rest = env assignments
  local name=$1; shift
  until out=$(env "$@" JOB_NAME=$name OUTPUT_DIR=outputs/$name sbatch --partition=${PARTITION:-aiq} --job-name=cosmos_${LEVEL}_$VAR run_train_scripts/train_ur5e_vla_jepa_demo.sh 2>&1); do
    echo "$(date '+%F %T') waiting for a slot: ${out##*error: }"; sleep ${RETRY_S:-20}; done
  echo "$(date '+%F %T') $name: $out"
}
wait_ckpt() {  # $1 = output dir, $2 = epochs -> waits for the last epoch checkpoint
  local dir=$1 ep=$2 frames spe
  frames=$(python3 -c "import json; print(json.load(open('/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/open_x_embodiment/datasets/${DS}_lerobot/meta/info.json'))['total_frames'])")
  spe=$(( (frames + 15) / 16 )); STEP=$(printf '%06d' $((ep * spe)))
  echo "$(date '+%F %T') waiting for $dir/checkpoints/$STEP"
  until [ -f $dir/checkpoints/$STEP/pretrained_model/model.safetensors ]; do sleep 300; done
  sleep 120  # let the save finish
  echo "$(date '+%F %T') found $STEP"; CKPT=$dir/checkpoints/$STEP/pretrained_model
}
evaluate() {  # $1 = stage tag (s1|s2): submits all eval runs of this level for $CKPT
  local stage=$1 e tag otd csr name out
  for e in "${EVALS[@]}"; do
    read tag otd csr <<< "$e"
    name=${LEVEL}_${VAR}_${stage}_${STEP}_${tag}
    until out=$(cd $BENCH && HF_HUB_OFFLINE=1 CHANGE_SPAWN_REGIONS=$csr \
        VLA_JEPA_DEMO_SAVE_DIR=$L/analysis/cosmos_e2e_training/eval_demos/$name \
        sbatch --partition=${PARTITION:-aiq} --exclude=gnode07,gnode09 --job-name=ev_cos_$name run_lerobot_eval.sh \
        models/lerobot_vla_jepa_eval_config.yml $L/$CKPT 8900 0 10 $DS $otd 2>&1); do
      echo "$(date '+%F %T') eval waiting for a slot: ${out##*error: }"; sleep ${RETRY_S:-20}; done
    echo "$name $out" >> $EVAL_LOG
    echo "$(date '+%F %T') eval $name: $out"
  done
}

S1=ur5e_vla_jepa_demo_cosmos_${VAR}_s1_${DS}
S2=ur5e_vla_jepa_demo_cosmos_${VAR}_s2_${DS}
submit $S1 PRETRAINED_PATH=$TEACHER NUM_EPOCHS=1 "EXTRA_POLICY_ARGS=$COSMOS_ARGS --policy.demo_train_adapter_only=true"
wait_ckpt outputs/$S1 1
S1_CKPT=$CKPT
submit $S2 PRETRAINED_PATH=$L/$S1_CKPT NUM_EPOCHS=$STAGE2_EPOCHS "EXTRA_POLICY_ARGS=$COSMOS_ARGS --policy.demo_train_adapter_only=false --policy.optimizer_lr=$STAGE2_LR"
evaluate s1
wait_ckpt outputs/$S2 $STAGE2_EPOCHS
evaluate s2
echo "$(date '+%F %T') all submitted; done"
