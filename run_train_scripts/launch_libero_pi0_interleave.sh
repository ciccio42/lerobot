#!/bin/bash
# Waiter (login node, nohup setsid): interleaved pi0 -- 40-step training smoke (4 GPUs) + 1-episode eval smoke of that
# checkpoint; if both pass, full runs LI1 (interleave_wrist) and LI2 (interleave_nowrist) + their eval waiters.
cd /mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/lerobot/lerobot
log() { echo "$(date '+%F %T') $*"; }
wait_slots() { while [ "$(squeue -h -u "$USER" | wc -l)" -gt $((10 - $1)) ]; do sleep 120; done; }
SM=outputs/smoke_libero_pi0_interleave_wrist
rm -rf $SM; wait_slots 1
J=$(VARIANT=interleave_wrist STEPS=40 SAVE_FREQ=40 OUTPUT_DIR=$SM sbatch --parsable --time=01:30:00 \
    --job-name=smoke_lpi0_il run_train_scripts/train_libero_pi0.sh)
log "train smoke -> $J"
while squeue -h -j $J | grep -q .; do sleep 60; done
CK=$PWD/$SM/checkpoints/000040/pretrained_model
grep -E "step:|mem_gb" slurm_logs/smoke_lpi0_il-$J.out | tail -n 2
[ -f $CK/config.json ] || { log "train smoke FAILED (slurm_logs/smoke_lpi0_il-$J.out)"; exit 1; }
log "train smoke OK: interleave=$(python3 -c "import json;print(json.load(open('$CK/config.json'))['interleave'])")"
IL=/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/interleaved-wam/interleave_libero
wait_slots 1
E=$(MODEL=lpi0_smoke_il POLICY_PATH=$CK SUITE=libero_object TASK_IDS="[0]" N_EPISODES=1 \
    LEROBOT_INTERLEAVE_SPECS=$IL/specs/libero_base_specs.json LEROBOT_INTERLEAVE_CROPS=$IL/crops/libero_base \
    LEROBOT_INTERLEAVE_OFFSET=25 OUTPUT_DIR=$PWD/eval_logs/libero_pro/_smoke_lpi0_il \
    sbatch --parsable --time=00:40:00 --job-name=smoke_lpi0_il_eval --output=$PWD/slurm_logs/smoke_lpi0_il_eval-%j.out \
    run_eval_scripts/run_libero_pro.sh)
log "eval smoke -> $E"
while squeue -h -j $E | grep -q .; do sleep 30; done
ls $PWD/eval_logs/libero_pro/_smoke_lpi0_il/trajectories/*/*.pkl >/dev/null 2>&1 || { log "eval smoke FAILED (slurm_logs/smoke_lpi0_il_eval-$E.out)"; exit 1; }
log "eval smoke OK ($(ls $PWD/eval_logs/libero_pro/_smoke_lpi0_il/trajectories/*/*.pkl | wc -l) episode)"
for V in interleave_wrist interleave_nowrist; do
  wait_slots 1
  log "full run $V -> $(VARIANT=$V sbatch --parsable --job-name=libero_pi0_$V run_train_scripts/train_libero_pi0.sh)"
  nohup setsid run_eval_scripts/libero_pi0_after_train.sh $V >> eval_logs/libero_pro/after_train_lpi0_$V.log 2>&1 &
done
log "LAUNCHED"
