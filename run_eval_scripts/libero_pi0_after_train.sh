#!/bin/bash
# Waiter (login node, nohup setsid): when train_libero_pi0.sh VARIANT=<v> has finished (TRAINING_DONE), evaluate on the
# 4 LIBERO base suites with the LIBERO-PRO orchestrator (mj 3.3.2, replan every 5 steps, per-episode pkls):
#   final step 030000: 50 ep/task ; steps 010000 and 020000: 10 ep/task (learning curve).
# Outputs: eval_logs/libero_pro/lpi0_<v>_<step>/<suite>_mj_3.3.2*/ ; summary: interleave_libero/summarize_evals.py
# Usage: nohup setsid ./libero_pi0_after_train.sh wrist >> ../eval_logs/libero_pro/after_train_lpi0_wrist.log 2>&1 &
V=$1
cd "$(dirname "$0")"
OUT=$(cd .. && pwd)/outputs/libero_pi0_${V}
until [ -f "${OUT}/TRAINING_DONE" ]; do sleep 300; done
echo "$(date '+%F %T') ${V}: training done"
export SUITES="libero_spatial libero_object libero_goal libero_10" RESERVE=${RESERVE:-1}
if [[ "${V}" == *nowrist ]]; then  # camera-gripper OFF: the env still renders image2, drop it from the policy-side
  export LEROBOT_DROP_INPUT_FEATURES=observation.images.image2  # features, as in training (camera check in make_policy)
fi
if [[ "${V}" == interleave_* ]]; then  # interleaved prompts at eval: same specs/crop bank, crops of init (ep + 25) % 50
  IL=/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/interleaved-wam/interleave_libero
  export LEROBOT_INTERLEAVE_SPECS=${IL}/specs/libero_base_specs.json LEROBOT_INTERLEAVE_CROPS=${IL}/crops/libero_base
  export LEROBOT_INTERLEAVE_OFFSET=25
fi
for spec in "030000 50" "010000 10" "020000 10"; do
  set -- $spec
  CK=${OUT}/checkpoints/$1/pretrained_model
  [ -d "${CK}" ] || { echo "missing ${CK}"; continue; }
  echo "$(date '+%F %T') eval ${CK} (${2} ep/task)"
  MODELS=lpi0_${V}_$1 POLICY_PATH=${CK} N_EPISODES=$2 ./run_libero_pro_all.sh \
    >> ../eval_logs/libero_pro/orchestrator_lpi0_${V}_$1.log 2>&1
done
echo "$(date '+%F %T') ${V}: ALL EVALS DONE"
