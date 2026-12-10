# Sourced by run_libero_pro.sh / run_libero_plus.sh when MODEL=cosmos (Interleaved-WAM paper, 2026-12-03).
# Starts the Cosmos Policy LIBERO server (official nvidia/Cosmos-Policy-LIBERO-Predict2-2B, env cosmos_policy_libero)
# on this job's GPU, waits until it answers, kills it on exit, and sets POLICY_FLAGS for lerobot-eval's
# `cosmos_remote` client policy. Server log: ${OUTPUT_DIR}/cosmos_server.log.
COSMOS_REPO=/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/cosmos-policy
COSMOS_PY=/mnt/beegfs/frosa/.conda/envs/cosmos_policy_libero/bin/python
COSMOS_PORT=${COSMOS_PORT:-$((8790 + ${SLURM_JOB_ID:-0} % 1000))}
mkdir -p "${OUTPUT_DIR}"
# clean env for the server: no lerobot overlays (libero redirect, MuJoCo 3.3.2 py312 site) on its PYTHONPATH
( cd "${COSMOS_REPO}" && exec env -u PYTHONPATH -u LIBERO_CONFIG_PATH -u HF_HUB_OFFLINE -u HUGGINGFACE_HUB_CACHE \
    HF_HOME=/mnt/beegfs/frosa/.cache/huggingface HF_TOKEN_PATH=/home/rsofnc000/.cache/huggingface/token \
    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=2 \
    "${COSMOS_PY}" -m cosmos_policy.experiments.robot.libero.libero_policy_server --port "${COSMOS_PORT}" \
    > "${OUTPUT_DIR}/cosmos_server.log" 2>&1 ) &
COSMOS_PID=$!
trap 'kill ${COSMOS_PID} 2>/dev/null' EXIT
for _ in $(seq 1 180); do   # model load ~2-5 min
  curl -sf "http://127.0.0.1:${COSMOS_PORT}/" >/dev/null 2>&1 && break
  kill -0 ${COSMOS_PID} 2>/dev/null || { echo "cosmos server died:"; tail -30 "${OUTPUT_DIR}/cosmos_server.log"; exit 1; }
  sleep 5
done
curl -sf "http://127.0.0.1:${COSMOS_PORT}/" >/dev/null || { echo "cosmos server not ready after 15 min"; exit 1; }
echo "cosmos server ready on port ${COSMOS_PORT} (pid ${COSMOS_PID})"
POLICY_FLAGS="--policy.type=cosmos_remote --policy.device=cpu --policy.server_url=http://127.0.0.1:${COSMOS_PORT}"
