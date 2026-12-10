#!/bin/bash
# Login-node orchestrator for the LIBERO-PRO evaluation (Interleaved-WAM paper).
#
# v2 (2026-11-16): suites where the policy fails run every episode to the full horizon (~45-60 s/ep), so
# 500 episodes do not fit in a 6h50 gpuq job (temp_x0.3 timed out at 395/500). Now:
#   * work is tracked PER TASK: a task is done when it has N_EPISODES trajectory pickles in ANY output dir
#     of that suite (so partial runs that hit the walltime are salvaged, no eval_info.json needed);
#   * missing tasks are submitted in shards of SHARD_TASKS tasks;
#   * tasks covered by a running lpro_<model>_<suite>_<tag> job are not resubmitted.
# Results are computed from the pickles by compute_libero_pro.py.
#
# Usage (nohup setsid): MODELS="vla_jepa" ./run_libero_pro_all.sh >> ../eval_logs/libero_pro/orchestrator_<model>.log 2>&1
set -uo pipefail
cd "$(dirname "$0")"
SCRIPT=$(pwd)/run_libero_pro.sh
LOGROOT=$(cd .. && pwd)/eval_logs/libero_pro
mkdir -p "${LOGROOT}/slurm"
MODELS=${MODELS:-"vla_jepa"}
MJ_TAG=${MJ_TAG:-mj_3.3.2}
N_EPISODES=${N_EPISODES:-50}
SHARD_TASKS=${SHARD_TASKS:-2}
MAX_SUBMIT=${MAX_SUBMIT:-10}
RESERVE=${RESERVE:-2}
POLL=${POLL:-180}
MAX_TRIES=${MAX_TRIES:-3}

BASES="libero_spatial libero_object libero_goal libero_10"
SUITES=${SUITES:-}
if [ -z "${SUITES}" ]; then
  for b in ${BASES}; do SUITES+=" ${b}"; for p in swap object task lan; do SUITES+=" ${b}_${p}"; done; done
  for l in x0.1 x0.2 x0.3 x0.4 x0.5 y0.1 y0.2 y0.3 y0.4 y0.5; do SUITES+=" libero_object_temp_${l}"; done
fi

env_task() { [[ "$1" == libero_object_temp_* ]] && echo libero_object_temp || echo "$1"; }
n_done() {  # episodes saved for task $3 of suite $2, model $1, over all output dirs of the suite
  local et; et=$(env_task "$2")
  ls "${LOGROOT}/$1/$2_${MJ_TAG}"*/trajectories/"${et}_$3"/*.pkl 2>/dev/null | wc -l
}
tasks_of_tag() {  # all -> 0..9 ; tA-B -> A..B
  if [ "$1" = all ]; then seq 0 9; else local r=${1#t}; seq "${r%-*}" "${r#*-}"; fi
}
running_tasks() {  # tasks of suite $2 covered by running/pending jobs of model $1
  squeue -h -u "$USER" -o %j | while read -r name; do
    local pre="lpro_$1_${2#libero_}_"
    [[ "${name}" == "${pre}"* ]] || continue
    local tag=${name#"${pre}"}
    [[ "${tag}" == all || "${tag}" =~ ^t[0-9]+-[0-9]+$ ]] && tasks_of_tag "${tag}"
  done | sort -u
}

declare -A TRIES
echo "$(date '+%F %T') orchestrator v2 start: models=${MODELS} shard=${SHARD_TASKS} tasks"
while true; do
  remaining=0; blocked=0
  for m in ${MODELS}; do
    for s in ${SUITES}; do
      run=$(running_tasks "$m" "$s" | tr '\n' ' ')
      missing=()
      for t in $(seq 0 9); do
        [ "$(n_done "$m" "$s" "$t")" -ge "${N_EPISODES}" ] && continue
        remaining=$((remaining + 1))
        [[ " ${run} " == *" $t "* ]] && continue
        missing+=("$t")
      done
      # submit consecutive chunks of SHARD_TASKS missing tasks
      i=0
      while [ $i -lt ${#missing[@]} ]; do
        chunk=("${missing[@]:$i:${SHARD_TASKS}}"); i=$((i + SHARD_TASKS))
        a=${chunk[0]}; b=${chunk[-1]}
        tag="t${a}-${b}"; ids="[$(IFS=,; echo "${chunk[*]}")]"
        key="$m $s $tag"
        if [ "${TRIES[$key]:-0}" -ge "${MAX_TRIES}" ]; then blocked=$((blocked + ${#chunk[@]})); continue; fi
        n_jobs=$(squeue -h -u "$USER" | wc -l)
        [ "${n_jobs}" -ge $((MAX_SUBMIT - RESERVE)) ] && continue
        od="${LOGROOT}/$m/${s}_${MJ_TAG}_${tag}_try$(( ${TRIES[$key]:-0} + 1 ))"
        out=$(MODEL=$m SUITE=$s TASK_IDS="$ids" OUTPUT_DIR="$od" sbatch --parsable --job-name="lpro_${m}_${s#libero_}_${tag}" \
              --output="${LOGROOT}/slurm/${m}_${s}_${tag}_%j.out" "${SCRIPT}" 2>&1) || { echo "$(date '+%F %T') sbatch failed: ${out}"; continue; }
        TRIES[$key]=$(( ${TRIES[$key]:-0} + 1 ))
        echo "$(date '+%F %T') submitted $m $s tasks ${ids} -> job ${out} (try ${TRIES[$key]})"
      done
    done
  done
  if [ "${remaining}" -eq 0 ]; then echo "$(date '+%F %T') ALL DONE"; break; fi
  if [ "${blocked}" -ge "${remaining}" ]; then echo "$(date '+%F %T') stopping: ${blocked} tasks failed ${MAX_TRIES} times"; break; fi
  sleep "${POLL}"
done
