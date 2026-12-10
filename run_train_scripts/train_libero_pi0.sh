#!/bin/bash
#SBATCH -A did_robot_learning_359
#SBATCH --partition=aiq
#SBATCH --qos=did_robot_learning_359_aiq_qos   # 2026-12-06: gpuq blocked for the account (GrpSubmitJobs=0); was gpuq
#SBATCH --gres=gpu:4
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=06:50:00
#SBATCH --export=ALL
# (exclude of bad gnodes dropped: aiq has only ainode01-02)
#SBATCH --output=slurm_logs/%x-%j.out

# Interleaved-WAM paper, plan "route 2" (2026-11-23): pi0 fine-tuned from lerobot/pi0_base on LIBERO with the openpi
# pi0_libero recipe, as the openpi-comparable TEXT baseline (the interleaved variant comes next).
#
#   data   : HuggingFaceVLA/libero (= openpi LIBERO no-noops: 1693 demos, 273,465 frames, 40 tasks, 4 suites together)
#   model  : policy.type=pi0, pretrained lerobot/pi0_base, FULL fine-tune (vision + VLM + action expert), bf16
#   recipe : batch 32 (8/GPU x 4), 30k steps, AdamW lr 2.5e-5 cosine (warmup 1k, decay to 2.5e-6 at 30k), chunk 50
#            (lerobot pi0 defaults = openpi). Not reproduced: openpi's EMA (lerobot has none).
#   cameras: VARIANT=wrist   -> observation.images.image (agentview) + image2 (wrist) + 1 empty slot   (as openpi / v044)
#            VARIANT=nowrist -> image only + 2 empty slots (LEROBOT_DROP_INPUT_FEATURES drops image2; camera-gripper OFF)
#   prompt : VARIANT=interleave_wrist / interleave_nowrist -> interleaved image-text prompt (crops of the referents), same
#            cameras as wrist / nowrist; everything else identical (text vs interleaved differ only in the prompt)
#   ckpts  : every 5000 steps (learning curve), outputs/libero_pi0_<variant>/checkpoints/<step>
#
# Usage: VARIANT=wrist|nowrist sbatch --job-name=libero_pi0_<variant> train_libero_pi0.sh
# Self-chaining past the 7h walltime exactly like train_ur5e_pi05.sh (SIGTERM trap + resubmit only on progress).

set -uo pipefail
SCRIPT_PATH="/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/lerobot/lerobot/run_train_scripts/train_libero_pi0.sh"
source /hpc/apps/anaconda/anaconda3/etc/profile.d/conda.sh
conda activate lerobot

VARIANT=${VARIANT:?VARIANT=wrist|nowrist}
DATASET_REPO_ID=HuggingFaceVLA/libero
DATASET_ROOT=/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/open_x_embodiment/datasets/libero_hfvla_lerobot
JOB_NAME=libero_pi0_${VARIANT}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/${JOB_NAME}}
STEPS=${STEPS:-30000}
SAVE_FREQ=${SAVE_FREQ:-5000}
BATCH_SIZE=${BATCH_SIZE:-8}          # per GPU
NUM_PROCESSES=${NUM_PROCESSES:-4}
NUM_WORKERS=${NUM_WORKERS:-8}

case "${VARIANT}" in
  wrist|interleave_wrist)     EMPTY_CAMERAS=1; unset LEROBOT_DROP_INPUT_FEATURES ;;
  nowrist|interleave_nowrist) EMPTY_CAMERAS=2; export LEROBOT_DROP_INPUT_FEATURES=observation.images.image2 ;;
  *) echo "unknown VARIANT ${VARIANT}"; exit 1 ;;
esac
# Interleaved prompts (policies/pi0/interleave.py): referents as image crops from the crop bank of another init state.
INTERLEAVE_ARGS=()
if [[ "${VARIANT}" == interleave_* ]]; then
  IL=/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/interleaved-wam/interleave_libero
  export LEROBOT_INTERLEAVE_SPECS=${IL}/specs/libero_base_specs.json LEROBOT_INTERLEAVE_CROPS=${IL}/crops/libero_base
  INTERLEAVE_ARGS=(--policy.interleave=true --policy.tokenizer_max_length=1200)
fi

export HF_HOME=${HF_HOME:-/mnt/beegfs/frosa/checkpoint_save_folder/checkpoint_save_folder}
export HUGGINGFACE_HUB_CACHE=${HUGGINGFACE_HUB_CACHE:-"${HF_HOME}/hub"}
export WANDB_DIR=${WANDB_DIR:-/mnt/beegfs/frosa/cache/wandb}
mkdir -p "${WANDB_DIR}"
export HF_HUB_DISABLE_PROGRESS_BARS=1
export HF_HUB_OFFLINE=1   # all ranks offline: avoids the make_policy NCCL hang seen with pi0.5 (train_ur5e_pi05.sh)

cd "/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/lerobot/lerobot"
mkdir -p slurm_logs
echo "${JOB_NAME}: steps ${STEPS}, save every ${SAVE_FREQ}, batch $((BATCH_SIZE * NUM_PROCESSES)), empty cameras ${EMPTY_CAMERAS}, drop '${LEROBOT_DROP_INPUT_FEATURES:-}'"

RESUME_CONFIG="${OUTPUT_DIR}/checkpoints/last/pretrained_model/train_config.json"
STEP_BEFORE=$(basename "$(readlink -f "${OUTPUT_DIR}/checkpoints/last" 2>/dev/null)" 2>/dev/null | sed 's/^0*//')
STEP_BEFORE=${STEP_BEFORE:-0}

if [ -f "${RESUME_CONFIG}" ]; then
  echo "Resuming from ${RESUME_CONFIG}"
  TRAIN_ARGS=(--config_path="${RESUME_CONFIG}" --resume=true --steps="${STEPS}" --save_freq="${SAVE_FREQ}" --wandb.disable_artifact=true)
else
  [ -d "${OUTPUT_DIR}" ] && { echo "stale ${OUTPUT_DIR} without checkpoint -> clearing"; rm -rf "${OUTPUT_DIR}"; }
  TRAIN_ARGS=(
    --dataset.repo_id="${DATASET_REPO_ID}"
    --dataset.root="${DATASET_ROOT}"
    --dataset.image_transforms.enable=true
    --policy.type=pi0
    --policy.pretrained_path=lerobot/pi0_base
    --policy.repo_id="local/${JOB_NAME}"
    --policy.empty_cameras="${EMPTY_CAMERAS}"
    --policy.device=cuda
    --policy.dtype=bfloat16
    --policy.gradient_checkpointing=true
    --policy.compile_model=false
    --policy.freeze_vision_encoder=false
    --policy.train_expert_only=false
    --policy.scheduler_decay_steps="${STEPS}"
    --policy.push_to_hub=false
    ${INTERLEAVE_ARGS[@]+"${INTERLEAVE_ARGS[@]}"}
    --output_dir="${OUTPUT_DIR}"
    --job_name="${JOB_NAME}"
    --steps="${STEPS}"
    --batch_size="${BATCH_SIZE}"
    --num_workers="${NUM_WORKERS}"
    --log_freq=50
    --env_eval_freq=-1
    --save_checkpoint=true
    --save_freq="${SAVE_FREQ}"
    --wandb.enable="${WANDB_ENABLE:-false}"   # wandb key returns 401 (2026-11-23): stdout logs only
    --wandb.project="${WANDB_PROJECT:-libero-pi0}"
    --wandb.disable_artifact=true
  )
fi

# --- chain (2026-12-06) -----------------------------------------------------------------------------------------
# The next link is queued NOW with afterany:<this job>, so it never needs a free submit slot at the walltime (the old
# resubmit-at-SIGTERM failed on MaxSubmit and silently ended the LI2 chain, jobs 831514/832150). A link that starts
# without progress since the previous link (CHAIN_PREV_STEP) does not queue a further one, so a stuck chain ends.
[ -f "${OUTPUT_DIR}/TRAINING_DONE" ] && { echo "TRAINING_DONE present -- nothing to do"; exit 0; }
if [ -n "${CHAIN_PREV_STEP:-}" ] && [ "${STEP_BEFORE}" -le "${CHAIN_PREV_STEP}" ]; then
  echo "No progress over the previous link (${CHAIN_PREV_STEP} -> ${STEP_BEFORE}) -- not queueing a further link"
elif [ "${STEP_BEFORE}" -lt "${STEPS}" ]; then
  for _ in $(seq 1 30); do   # MaxSubmit full: retry for up to 30 min
    NEXT=$(sbatch --parsable --dependency=afterany:${SLURM_JOB_ID} --job-name="${JOB_NAME}" \
           --export=ALL,VARIANT="${VARIANT}",CHAIN_PREV_STEP="${STEP_BEFORE}" "${SCRIPT_PATH}" 2>&1) && break
    echo "queueing the next link failed (${NEXT}) -- retrying in 60 s"; NEXT=""; sleep 60
  done
  echo "next chain link: ${NEXT:-NONE}"
fi
finish() {
  local step_after
  step_after=$(basename "$(readlink -f "${OUTPUT_DIR}/checkpoints/last" 2>/dev/null)" 2>/dev/null | sed 's/^0*//')
  if [ "${step_after:-0}" -ge "${STEPS}" ]; then
    echo "Reached target step ${STEPS} -- chain complete"; touch "${OUTPUT_DIR}/TRAINING_DONE"
    [ -n "${NEXT:-}" ] && scancel "${NEXT}" 2>/dev/null
  fi
}
on_term() { echo "Caught SIGTERM (walltime) -- next link ${NEXT:-NONE} takes over"; kill -TERM "${TRAIN_PID}" 2>/dev/null; finish; exit 124; }
trap on_term TERM

# --- startup watchdog, retried INSIDE this job ---------------------------------------------------------------------
# Ranks 1-3 sometimes never get past dataset/policy creation (rank 0 then times out at the barrier: jobs 829100,
# 829115, 831514, 832150). If training has not started within STARTUP_TIMEOUT s: dump all Python stacks (SIGUSR1,
# faulthandler in lerobot_train.py), kill, and relaunch in the same allocation (up to MAX_START_ATTEMPTS).
LOG="slurm_logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.out"
job_train_pids() {  # lerobot_train processes of THIS job only (other jobs of ours may share the node)
  scontrol listpids "${SLURM_JOB_ID}" 2>/dev/null | awk 'NR > 1 {print $1}' | while read -r p; do
    grep -qa "lerobot.scripts.lerobot_train" "/proc/${p}/cmdline" 2>/dev/null && echo "${p}"
  done
}
STARTUP_TIMEOUT=${STARTUP_TIMEOUT:-1200}; MAX_START_ATTEMPTS=${MAX_START_ATTEMPTS:-4}
for ((attempt = 1; attempt <= MAX_START_ATTEMPTS; attempt++)); do
  started_before=$(grep -c "Start offline training" "${LOG}" 2>/dev/null)
  echo "launch attempt ${attempt}/${MAX_START_ATTEMPTS}"
  srun --kill-on-bad-exit=1 accelerate launch --num_processes="${NUM_PROCESSES}" --mixed_precision=bf16 \
      -m lerobot.scripts.lerobot_train "${TRAIN_ARGS[@]}" &
  TRAIN_PID=$!
  started=0
  for ((t = 0; t < STARTUP_TIMEOUT; t += 30)); do
    kill -0 "${TRAIN_PID}" 2>/dev/null || break
    [ "$(grep -c "Start offline training" "${LOG}" 2>/dev/null)" -gt "${started_before}" ] && { started=1; break; }
    sleep 30
  done
  if [ "${started}" = 1 ] || ! kill -0 "${TRAIN_PID}" 2>/dev/null; then break; fi
  echo "STARTUP HANG (attempt ${attempt}): training not started after ${STARTUP_TIMEOUT}s -- stack dump, then kill"
  job_train_pids | xargs -r kill -USR1 2>/dev/null; sleep 20
  kill -TERM "${TRAIN_PID}" 2>/dev/null; sleep 30; kill -KILL "${TRAIN_PID}" 2>/dev/null
  job_train_pids | xargs -r kill -KILL 2>/dev/null; sleep 15
  # a fresh run that died before its first checkpoint must restart clean
  [ -f "${RESUME_CONFIG}" ] || rm -rf "${OUTPUT_DIR}"
done
wait "${TRAIN_PID}"
TRAIN_EXIT=$?
finish
exit "${TRAIN_EXIT}"
