#!/bin/bash
# Waiter (login node, nohup setsid): download -> 40-step smokes (wrist + nowrist, 4 GPUs) -> full runs + eval waiters.
cd /mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/lerobot/lerobot
log() { echo "$(date '+%F %T') $*"; }
wait_slots() { while [ "$(squeue -h -u "$USER" | wc -l)" -gt $((10 - $1)) ]; do sleep 120; done; }
until grep -q "DOWNLOAD DONE" run_train_scripts/logs/download_pi0_libero.log; do
  pgrep -f download_pi0_libero.py >/dev/null || { log "download died"; exit 1; }; sleep 120; done
log "download done ($(du -sh /mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/open_x_embodiment/datasets/libero_hfvla_lerobot | cut -f1))"
declare -A J
for V in wrist nowrist; do
  wait_slots 1
  rm -rf outputs/smoke_libero_pi0_$V
  J[$V]=$(VARIANT=$V STEPS=40 SAVE_FREQ=40 OUTPUT_DIR=outputs/smoke_libero_pi0_$V \
          sbatch --parsable --time=01:30:00 --job-name=smoke_lpi0_$V run_train_scripts/train_libero_pi0.sh)
  log "smoke $V -> ${J[$V]}"
done
for V in wrist nowrist; do while squeue -h -j ${J[$V]} | grep -q .; do sleep 60; done; done
OK=1
for V in wrist nowrist; do
  CFG=outputs/smoke_libero_pi0_$V/checkpoints/000040/pretrained_model/config.json
  if [ -f "$CFG" ]; then
    log "smoke $V OK; image inputs: $(python3 -c "import json;print([k for k in json.load(open('$CFG'))['input_features'] if 'images' in k])")"
    grep -hE "step:|smpl|updt_s|loss:" slurm_logs/smoke_lpi0_$V-${J[$V]}.out | tail -2
  else
    log "smoke $V FAILED (see slurm_logs/smoke_lpi0_$V-${J[$V]}.out)"; OK=0
  fi
done
grep -q "image2" outputs/smoke_libero_pi0_nowrist/checkpoints/000040/pretrained_model/config.json 2>/dev/null && { log "nowrist still has image2!"; OK=0; }
[ $OK = 1 ] || { log "not launching full runs"; exit 1; }
for V in wrist nowrist; do
  wait_slots 1
  log "full run $V -> $(VARIANT=$V sbatch --parsable --job-name=libero_pi0_$V run_train_scripts/train_libero_pi0.sh)"
  nohup setsid run_eval_scripts/libero_pi0_after_train.sh $V >> eval_logs/libero_pro/after_train_lpi0_$V.log 2>&1 &
done
log "LAUNCHED"
