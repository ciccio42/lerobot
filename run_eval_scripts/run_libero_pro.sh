#!/bin/bash
#SBATCH -A did_robot_learning_359
#SBATCH --partition=aiq
#SBATCH --qos=did_robot_learning_359_aiq_qos   # 2026-12-06: gpuq blocked for the account (GrpSubmitJobs=0); was gpuq
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:50:00
#SBATCH --export=ALL
# (exclude of bad gnodes dropped: aiq has only ainode01-02)

# LIBERO-PRO evaluation of one perturbed suite (Interleaved-WAM paper, plan §2b).
#
# Usage: MODEL=<vla_jepa|pi05|pi0|pi0_nas5|lpi0_<tag> (+POLICY_PATH)> SUITE=<suite> [N_EPISODES=50] [TASK_IDS="[0,1]"] sbatch run_libero_pro.sh
#   SUITE = libero_{goal,spatial,object,10}_{swap,object,task,lan}  (pre-generated HF files)
#         | libero_object_temp_{x,y}{0.1..0.5}                      (graded position, LIBERO-Object only)
#         | libero_{goal,spatial,object,10}                         (unperturbed, through the PRO repo)
#
# LIBERO-PRO is loaded WITHOUT touching the lerobot env: ../libero_pro_overlay/libero redirects
# `import libero` to repo/LIBERO-PRO/LIBERO-PRO, and the overlay config(s) point at merged bddl/init
# roots (repo suites + HF pre-generated perturbation suites). Graded position levels each get their
# own config (config_temp_<lvl>) that maps the suite `libero_object_temp` to that level.
#
# Instruction: LIBERO-PRO writes the perturbed instruction only inside the BDDL `(:language ...)`.
# For *_task and *_lan suites we read it from there (LIBERO_LANGUAGE_FROM_BDDL=1). For every other
# suite we keep the file-name instruction (= the training instruction), because the swap/object BDDLs
# also carry a reworded language block that would otherwise mix a language shift into the test.
#
# Renderer: MuJoCo 3.3.2 overlay by default (matches the brightness of the LIBERO training data, see
# mujoco_render_study); set MJ_OVERLAY="" to use the env's MuJoCo 3.8.

set -euo pipefail
source /hpc/apps/anaconda/anaconda3/etc/profile.d/conda.sh
conda activate lerobot
PY=/mnt/beegfs/frosa/.conda/envs/lerobot/bin/python  # absolute: `python` can resolve to another env

MODEL=${MODEL:?MODEL required (vla_jepa | pi05)}
SUITE=${SUITE:?SUITE required}
N_EPISODES=${N_EPISODES:-50}
TASK_IDS=${TASK_IDS:-"[0,1,2,3,4,5,6,7,8,9]"}

case "${MODEL}" in
  vla_jepa) POLICY_PATH=${POLICY_PATH:-lerobot/VLA-JEPA-LIBERO} ;;
  molmoact2) POLICY_PATH=${POLICY_PATH:-/mnt/beegfs/frosa/checkpoint_save_folder/checkpoint_save_folder/molmoact2_libero_local}   # hub ckpt with config.json cleaned of 4 fields the current MolmoAct2Config rejects (2026-12-10);   # flags = run_libero_molmoact2.sh (97.0% LIBERO, 2026-08)
            EXTRA_ARGS=${EXTRA_ARGS:-"--policy.inference_action_mode=continuous --policy.use_amp=true --policy.enable_inference_cuda_graph=true --policy.device=cuda --policy.per_episode_seed=true --policy.eval_seed=1000 --seed=1000 --env.camera_name_mapping={\"agentview_image\":\"image\",\"robot0_eye_in_hand_image\":\"wrist_image\"}"} ;;
  cosmos)   POLICY_PATH=nvidia/Cosmos-Policy-LIBERO-Predict2-2B   # via cosmos_server.sh + cosmos_remote client;
            EXTRA_ARGS=${EXTRA_ARGS:-"--env.observation_height=256 --env.observation_width=256"} ;;  # official eval res, chunk 16
  pi05)     POLICY_PATH=${POLICY_PATH:-lerobot/pi05_libero_finetuned_v044}
            EXTRA_ARGS=${EXTRA_ARGS:-"--policy.compile_model=false"} ;;
  pi0)      POLICY_PATH=${POLICY_PATH:-lerobot/pi0_libero_finetuned_v044}   # openpi pi0 LIBERO reference
            EXTRA_ARGS=${EXTRA_ARGS:-"--policy.compile_model=false"} ;;  # max-autotune -> illegal memory access
  pi0_nas5) POLICY_PATH=${POLICY_PATH:-lerobot/pi0_libero_finetuned_v044}   # same, re-plan every 5 steps (openpi LIBERO
            EXTRA_ARGS=${EXTRA_ARGS:-"--policy.compile_model=false --policy.n_action_steps=5"} ;;  # replan_steps=5); ckpt default 50
  pi05_nas5) POLICY_PATH=${POLICY_PATH:-lerobot/pi05_libero_finetuned_v044}   # pi0.5, re-plan every 5 (openpi protocol)
            EXTRA_ARGS=${EXTRA_ARGS:-"--policy.compile_model=false --policy.n_action_steps=5"} ;;
  lpi0_*)   POLICY_PATH=${POLICY_PATH:?POLICY_PATH required for our lerobot pi0 fine-tunes (train_libero_pi0.sh)}
            EXTRA_ARGS=${EXTRA_ARGS:-"--policy.compile_model=false --policy.n_action_steps=5"} ;;  # openpi replan 5
  *) echo "unknown MODEL ${MODEL}"; exit 1 ;;
esac
EXTRA_ARGS=${EXTRA_ARGS:-}

REPO=/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/lerobot
OVERLAY=${REPO}/libero_pro_overlay
ENV_TASK=${SUITE}
CONFIG=${OVERLAY}/config
if [[ "${SUITE}" =~ ^libero_object_temp_([xy]0\.[1-5])$ ]]; then
  CONFIG=${OVERLAY}/config_temp_${BASH_REMATCH[1]}
  ENV_TASK=libero_object_temp
fi
case "${SUITE}" in
  *_task|*_lan) export LIBERO_LANGUAGE_FROM_BDDL=1 ;;
  *)            unset LIBERO_LANGUAGE_FROM_BDDL ;;
esac
# Episode horizon of the base suite (lerobot's TASK_SUITE_MAX_STEPS only knows the base names).
case "${SUITE}" in
  libero_spatial*) EP_LEN=280 ;; libero_object*) EP_LEN=280 ;;
  libero_goal*)    EP_LEN=300 ;; libero_10*)     EP_LEN=520 ;;
  *) echo "unknown suite ${SUITE}"; exit 1 ;;
esac

MJ_OVERLAY=${MJ_OVERLAY-/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/mujoco_render_study/overlays/py312_mj_3.3.2}
export PYTHONPATH=${OVERLAY}${MJ_OVERLAY:+:${MJ_OVERLAY}}${PYTHONPATH:+:${PYTHONPATH}}
export LIBERO_CONFIG_PATH=${CONFIG}
export MUJOCO_GL=egl
export PYTHONFAULTHANDLER=1   # Python stack on SIGABRT/SIGSEGV (core dumps on ainode02, 2026-12-08)
export HF_HOME=${HF_HOME:-/mnt/beegfs/frosa/checkpoint_save_folder/checkpoint_save_folder}
export HUGGINGFACE_HUB_CACHE=${HUGGINGFACE_HUB_CACHE:-"${HF_HOME}/hub"}
export HF_HUB_OFFLINE=1
export LEROBOT_EVAL_MAX_RENDERED=${LEROBOT_EVAL_MAX_RENDERED:-2}   # a few videos per task for the slides
export LEROBOT_EVAL_SAVE_TRAJ=${LEROBOT_EVAL_SAVE_TRAJ:-1}         # per-episode pkl, for failure labels

MJ_TAG=$([ -n "${MJ_OVERLAY}" ] && basename "${MJ_OVERLAY}" | sed 's/py312_//' || echo mj_3.8.0)
OUTPUT_DIR=${OUTPUT_DIR:-${REPO}/lerobot/eval_logs/libero_pro/${MODEL}/${SUITE}_${MJ_TAG}}
echo "MODEL=${MODEL} POLICY=${POLICY_PATH} SUITE=${SUITE} (env task ${ENV_TASK}, config ${CONFIG})"
echo "language_from_bddl=${LIBERO_LANGUAGE_FROM_BDDL:-0} ep_len=${EP_LEN} n_episodes=${N_EPISODES} -> ${OUTPUT_DIR}"
${PY} -c "import mujoco; print('mujoco', mujoco.__version__, mujoco.__file__)"

cd ${REPO}/lerobot
# GPU IDX 6 on aiq (ainode01/02): every eval aborted in robosuite read_pixels (EGL), with EGL device 0 and 9
# alike (2026-12-08/10). Since such jobs die in minutes, GPU 6 is freed first and attracts the next jobs. So a job
# that lands on it resubmits itself (same name/env, so the orchestrators see the tasks as covered), keeps GPU 6
# busy until the copy is running elsewhere (max 30 min), and exits without evaluating. Disable: SKIP_GPU6=0.
GPU_IDX_EARLY=$(scontrol show job -d ${SLURM_JOB_ID} | grep -oE 'IDX:[0-9]+' | head -1 | cut -d: -f2)
if [ "${GPU_IDX_EARLY}" = 6 ] && [ "${SKIP_GPU6:-1}" = 1 ]; then
  SELF=${REPO}/lerobot/run_eval_scripts/run_libero_pro.sh
  OUTPAT=$(scontrol show job ${SLURM_JOB_ID} | grep -oE 'StdOut=[^ ]+' | cut -d= -f2 | sed "s/${SLURM_JOB_ID}/%j/")
  NEW=""
  for i in $(seq 1 20); do
    NEW=$(env -u SLURM_JOB_ID -u SLURM_JOBID sbatch --parsable --job-name="${SLURM_JOB_NAME}" --output="${OUTPAT}" "${SELF}" 2>&1) && break
    echo "GPU 6: resubmit failed (${NEW}), retry in 60s"; NEW=""; sleep 60
  done
  echo "GPU 6: not usable for EGL rendering -> resubmitted as job ${NEW:-NONE}; holding GPU 6 until it starts"
  for i in $(seq 1 30); do
    [ -z "${NEW}" ] && break
    st=$(squeue -h -j "${NEW}" -o %T 2>/dev/null); [ "${st}" != PENDING ] && break
    sleep 60
  done
  echo "GPU 6: released (copy ${NEW} state: ${st:-?})"; exit 0
fi
POLICY_FLAGS="--policy.path=${POLICY_PATH}"
[ "${MODEL}" = cosmos ] && source "${REPO}/lerobot/run_eval_scripts/cosmos_server.sh"
# GPU index in the log (intermittent SIGABRT on ainode02, 2026-12-08) + in-job retry on aborts
echo "node $(hostname) GPU $(scontrol show job -d ${SLURM_JOB_ID} | grep -oE 'IDX:[0-9,-]+' | head -1)"
nvidia-smi --query-gpu=index,pci.bus_id,memory.used,ecc.errors.uncorrected.volatile.total --format=csv,noheader || true
# EGL device probe (2026-12-09): GPU IDX 6 on ainode01/02 always aborted in read_pixels, because robosuite opens
# EGL device #$CUDA_VISIBLE_DEVICES and the EGL order differs from CUDA there. Pick the first EGL device that
# renders on the job's NVIDIA GPU (each try in a subprocess, an abort only kills the probe).
# robosuite only accepts a MUJOCO_EGL_DEVICE_ID that appears in CUDA_VISIBLE_DEVICES, so an extra EGL id k is
# appended as "CVD,k": CUDA stops at the first invalid index (the job sees one GPU), so torch is unaffected.
EGL_ENV=""   # passed through `srun env` (a step may reset CUDA_VISIBLE_DEVICES)
if [ -z "${MUJOCO_EGL_DEVICE_ID:-}" ]; then
  CVD=${CUDA_VISIBLE_DEVICES%%,*}
  GPU_IDX=$(scontrol show job -d ${SLURM_JOB_ID} | grep -oE 'IDX:[0-9]+' | head -1 | cut -d: -f2)
  FIRST=${EGL_FIRST_ID:-${CVD}}
  # GPU IDX 6 + EGL device 0 aborted in every eval attempt (2026-12-08/09); EGL device 9 renders on it too
  [ "${GPU_IDX}" = 6 ] && FIRST=${EGL_FIRST_ID:-9}
  for k in ${FIRST} ${CVD} $(seq 0 15); do
    CV=${CVD}; [ "$k" != "${CVD}" ] && CV="${CVD},${k}"
    if out=$(CUDA_VISIBLE_DEVICES=${CV} MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=$k timeout 120 \
             ${PY} "${REPO}/lerobot/run_eval_scripts/egl_probe.py" 2>/dev/null | tail -1); [ "${out%% *}" = OK ]; then
      EGL_ENV="CUDA_VISIBLE_DEVICES=${CV} MUJOCO_EGL_DEVICE_ID=$k"; echo "EGL probe: device $k (CUDA_VISIBLE_DEVICES=${CV}) -> ${out}"; break
    fi
    echo "EGL probe: device $k failed"
  done
fi
set +e
for ATTEMPT in 1 2 3; do
    srun /usr/bin/env ${EGL_ENV} ${PY} -m lerobot.scripts.lerobot_eval ${POLICY_FLAGS} \
        --env.type=libero \
        --env.task="${ENV_TASK}" \
        --env.task_ids="${TASK_IDS}" \
        --env.episode_length="${EP_LEN}" \
        --env.max_parallel_tasks=1 \
        --eval.batch_size=1 \
        --eval.n_episodes="${N_EPISODES}" \
        --output_dir="${OUTPUT_DIR}" ${EXTRA_ARGS}
    RC=$?
    # rc 1 = ordinary Python error, don't retry; signals (abort=134/6, segv=139) do
    if [ ${RC} -eq 0 ] || [ ${RC} -eq 1 ]; then break; fi
    echo "lerobot_eval died with rc=${RC} (attempt ${ATTEMPT}/3), retrying in 30s"
    sleep 30
done
exit ${RC}
