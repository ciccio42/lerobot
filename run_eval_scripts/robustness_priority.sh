#!/bin/bash
# Interleaved-WAM robustness evals, PRIORITY queue (2026-12-08, user: "priorità a LIBERO-PRO e LIBERO dove vengono
# testati gli swap e i task"). Replaces robustness_queue{,_li1,_molmoact2,_cosmos}.sh.
#   Phase A: LIBERO standard (4 base suites) + LIBERO-PRO swap, task, object and graded position temp_* = all the
#            axes of Table 4 of the paper (main.pdf), every model, in parallel (user 2026-12-08)
#   Phase B: LIBERO-PRO *_lan (paraphrases = control that the instruction is used), every model, in parallel
#   Phase C: LIBERO-Plus (no interleave crops exist for Plus scenes -> only non-interleaved models)
# Orchestrators skip what is already done (PRO: per-task pkl count; Plus: eval_info.json per shard), so a phase
# re-run over finished suites costs nothing. They share the 10 submit slots (RESERVE=2 each).
# LI2 base suites are evaluated by libero_pi0_after_train.sh (its own orchestrator), not here.
# Usage: nohup setsid ./robustness_priority.sh >> ../eval_logs/robustness_queue.log 2>&1 < /dev/null &
cd "$(dirname "$0")"
LOG=../eval_logs
OUT=/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/lerobot/lerobot/outputs
IL=/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/interleaved-wam/interleave_libero
export RESERVE=2
log() { echo "$(date '+%F %T') $*"; }

BASES="libero_spatial libero_object libero_goal libero_10"
SWAPTASK=""; for b in ${BASES}; do SWAPTASK+=" ${b}_swap ${b}_task"; done
for b in ${BASES}; do SWAPTASK+=" ${b}_object"; done
for l in x0.1 x0.2 x0.3 x0.4 x0.5 y0.1 y0.2 y0.3 y0.4 y0.5; do SWAPTASK+=" libero_object_temp_${l}"; done
REST=""; for b in ${BASES}; do REST+=" ${b}_lan"; done

# pro <phase> <model> <suites> [policy_path] ; env of the caller (interleave vars, DROP) is inherited
pro() {
  log "PRO$1 $2 start"
  SUITES="$3" MODELS=$2 POLICY_PATH=${4:-} ./run_libero_pro_all.sh >> $LOG/libero_pro/orchestrator_$2.log 2>&1
  log "PRO$1 $2 end"
}
plus() {
  log "PLUS $1 start"
  MODELS=$1 POLICY_PATH=${2:-} ./run_libero_plus_all.sh >> $LOG/libero_plus/orchestrator_$1.log 2>&1
  log "PLUS $1 end"
}
il()     { export LEROBOT_INTERLEAVE_SPECS=$IL/specs/libero_base_specs.json,$IL/specs/libero_pro_specs.json
           export LEROBOT_INTERLEAVE_CROPS=$IL/crops/libero_all LEROBOT_INTERLEAVE_OFFSET=25; }
nowrist() { export LEROBOT_DROP_INPUT_FEATURES=observation.images.image2; }

phase() {  # phase <tag> <suites for our pi0 models> <suites for external baselines>
  ( nowrist;    pro "$1" lpi0_nowrist_030000 "$2" $OUT/libero_pi0_nowrist/checkpoints/030000/pretrained_model ) &
  ( il;         pro "$1" lpi0_interleave_wrist_030000 "$2" $OUT/libero_pi0_interleave_wrist/checkpoints/030000/pretrained_model ) &
  ( il; nowrist; pro "$1" lpi0_interleave_nowrist_030000 "$2" $OUT/libero_pi0_interleave_nowrist/checkpoints/030000/pretrained_model ) &
  ( pro "$1" lpi0_wrist_030000 "$2" $OUT/libero_pi0_wrist/checkpoints/030000/pretrained_model ) &
  ( pro "$1" molmoact2 "$3" ) &
  ( pro "$1" cosmos "$3" ) &
  ( pro "$1" vla_jepa "$3" ) &
  ( pro "$1" pi05_nas5 "$3" ) &
  wait
}

log "PRIORITY queue v2 start (A: base+swap/task/object/position, B: PRO lan, C: Plus)"
phase A "${SWAPTASK}" "${BASES} ${SWAPTASK}"
log "PHASE A DONE (LIBERO + PRO swap/task/object/position)"
phase B "${REST}" "${REST}"
log "PHASE B DONE (LIBERO-PRO complete)"
plus pi05_nas5 &
plus lpi0_wrist_030000 $OUT/libero_pi0_wrist/checkpoints/030000/pretrained_model &
( nowrist; plus lpi0_nowrist_030000 $OUT/libero_pi0_nowrist/checkpoints/030000/pretrained_model ) &
( SHARD_LIST="vla_jepa libero_10 1500 1650
vla_jepa libero_10 1650 1800
vla_jepa libero_10 1800 1950
vla_jepa libero_10 1950 2100
vla_jepa libero_goal 1500 1650
vla_jepa libero_goal 1650 1800
vla_jepa libero_object 1500 1650
vla_jepa libero_object 1650 1800" plus vla_jepa ) &
plus molmoact2 &
plus cosmos &
wait
log "PHASE C DONE (LIBERO-Plus) — ALL ROBUSTNESS DONE"
