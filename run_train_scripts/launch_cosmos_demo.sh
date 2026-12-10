#!/bin/bash
# PROVOLA end-to-end variant on VLA-JEPA (demo_encoder=cosmos), split ur5e_pick_place_delta_removed_0_5_10_15.
# For each feature set (ann = annotated last frame + video, vidonly = video only):
#   stage 1: only the video adapter is trained (VLA = language checkpoint, frozen), 1 epoch
#   stage 2: joint training from the stage-1 checkpoint, STAGE2_EPOCHS epochs, lower LR
# both with action loss + distillation from the frozen language-conditioned VLA-JEPA (the start checkpoint).
# Runs on the login node (nohup setsid): submits stage 1, waits for its last checkpoint, submits stage 2.
# Usage: nohup setsid run_train_scripts/launch_cosmos_demo.sh ann|vidonly > log 2>&1 &
set -uo pipefail
VAR=$1
L=/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/lerobot/lerobot; cd $L
case $VAR in ann) FEAT=fps4 ;; vidonly) FEAT=baseline_fps4 ;; *) echo "unknown variant $VAR"; exit 1 ;; esac
DS=ur5e_pick_place_delta_removed_0_5_10_15
TEACHER=$L/outputs/ur5e_vla_jepa_deltaremoved_gripperfix/checkpoints/076000/pretrained_model
STAGE2_EPOCHS=${STAGE2_EPOCHS:-3}
STAGE2_LR=${STAGE2_LR:-2e-5}
COSMOS_ARGS="--policy.demo_feature_dir=$L/analysis/cosmos_demo_features/features/$FEAT --policy.demo_feature_key=ans_24 --policy.demo_num_tokens=16 --policy.demo_distill_weight=1.0 --policy.demo_distill_teacher_path=$TEACHER"
export CONDITIONING=demo DEMO_ENCODER=cosmos DATASET_NAME=$DS COLOR_AUG=0 REINIT_MODULES='[]'
# W&B login returned 401 on 2026-11-28 (expired key): metrics stay in the SLURM logs. Set WANDB_ENABLE=true once renewed.
export WANDB_ENABLE=${WANDB_ENABLE:-false}

submit() {  # $1 = job name, rest = env assignments
  local name=$1; shift
  until out=$(env "$@" JOB_NAME=$name OUTPUT_DIR=outputs/$name sbatch --job-name=cosmos_$VAR run_train_scripts/train_ur5e_vla_jepa_demo.sh 2>&1); do
    echo "$(date '+%F %T') waiting for a slot: ${out##*error: }"; sleep 120; done
  echo "$(date '+%F %T') $name: $out"
}
wait_ckpt() {  # $1 = output dir, $2 = epochs -> waits for the last epoch checkpoint
  local dir=$1 ep=$2 frames spe
  frames=$(python3 -c "import json; print(json.load(open('/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/open_x_embodiment/datasets/${DS}_lerobot/meta/info.json'))['total_frames'])")
  spe=$(( (frames + 15) / 16 )); local target=$(printf '%06d' $((ep * spe)))
  echo "$(date '+%F %T') waiting for $dir/checkpoints/$target"
  until [ -f $dir/checkpoints/$target/pretrained_model/model.safetensors ]; do sleep 300; done
  sleep 120  # let the save finish
  echo "$(date '+%F %T') found $target"; CKPT=$dir/checkpoints/$target/pretrained_model
}

S1=ur5e_vla_jepa_demo_cosmos_${VAR}_s1_${DS}
S2=ur5e_vla_jepa_demo_cosmos_${VAR}_s2_${DS}
submit $S1 PRETRAINED_PATH=$TEACHER NUM_EPOCHS=1 "EXTRA_POLICY_ARGS=$COSMOS_ARGS --policy.demo_train_adapter_only=true"
wait_ckpt outputs/$S1 1
submit $S2 PRETRAINED_PATH=$L/$CKPT NUM_EPOCHS=$STAGE2_EPOCHS "EXTRA_POLICY_ARGS=$COSMOS_ARGS --policy.demo_train_adapter_only=false --policy.optimizer_lr=$STAGE2_LR"
echo "$(date '+%F %T') stage 2 submitted; done"
