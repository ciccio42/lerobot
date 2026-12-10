#!/bin/bash
# (Re)builds the three "overlays" used by run_libero_pro.sh / run_libero_plus.sh, so that LIBERO-PRO, LIBERO-plus and
# MuJoCo 3.3.2 can be used from the `lerobot` env WITHOUT installing anything into it. An overlay is a directory put
# first on PYTHONPATH (plus, for LIBERO, a config dir passed through LIBERO_CONFIG_PATH):
#
#   <OUT>/libero_pro_overlay/
#       libero/__init__.py           `import libero` -> <ROOT>/LIBERO-PRO/LIBERO-PRO/libero
#       data/bddl_files/<suite>      symlinks: suites of the LIBERO-PRO repo + the 16 pre-generated perturbed suites
#       data/init_files/<suite>        (*_swap/_object/_task/_lan) of the HF dataset zhouxueyang/LIBERO-Pro
#       config/config.yaml           LIBERO paths -> data/ above (LIBERO_CONFIG_PATH)
#       temp_<lvl>/, config_temp_<lvl>/  graded position (x/y 0.1..0.5): suite `libero_object_temp` -> that level
#   <OUT>/libero_plus_overlay/
#       libero/__init__.py           `import libero` -> <ROOT>/LIBERO-plus/libero
#       config/config.yaml           LIBERO paths -> the LIBERO-plus repo
#       site/                        scikit-image + lazy_loader (needed by LIBERO-plus, not in the lerobot env)
#   <MJ_DIR>/py312_mj_3.3.2/         MuJoCo 3.3.2 python package (renders LIBERO like the training data; >=3.3.3 darker)
#
# Prerequisites (see README_FORK.md, section 3.5):
#   git clone https://github.com/Zxy-MLlab/LIBERO-PRO <ROOT>/LIBERO-PRO/LIBERO-PRO
#   huggingface-cli download zhouxueyang/LIBERO-Pro --repo-type dataset --cache-dir <ROOT>/LIBERO-PRO
#   git clone https://github.com/sylvestf/LIBERO-plus <ROOT>/LIBERO-plus   (+ its assets, see its README)
#
# Usage: ROOT=<dir with LIBERO-PRO/ and LIBERO-plus/> OUT=<where to put the overlays> [MJ_DIR=...] [PY=...] \
#        [SKIP_PIP=1] [FORCE=1] ./setup_overlays.sh
# Defaults reproduce the cluster layout (ROOT=/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo, OUT=$ROOT/lerobot).
# Existing overlays are not touched unless FORCE=1. If you change OUT/MJ_DIR, update OVERLAY / MJ_OVERLAY in
# run_libero_pro.sh and OVERLAY in run_libero_plus.sh accordingly.
set -euo pipefail
ROOT=${ROOT:-/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo}
OUT=${OUT:-${ROOT}/lerobot}
MJ_DIR=${MJ_DIR:-${ROOT}/mujoco_render_study/overlays}
PY=${PY:-/mnt/beegfs/frosa/.conda/envs/lerobot/bin/python}
PRO_REPO=${ROOT}/LIBERO-PRO/LIBERO-PRO
PRO_HF=$(ls -d "${ROOT}"/LIBERO-PRO/datasets--zhouxueyang--LIBERO-Pro/snapshots/*/ 2>/dev/null | head -1)
PLUS_REPO=${ROOT}/LIBERO-plus

fresh() {  # fresh <dir>: refuse to overwrite unless FORCE=1
  if [ -e "$1" ]; then
    [ "${FORCE:-0}" = 1 ] || { echo "$1 exists (FORCE=1 to rebuild)"; return 1; }
    rm -rf "$1"
  fi
  mkdir -p "$1"
}
yaml() {  # yaml <file> <benchmark_root> <bddl> <init> <datasets> <assets>
  mkdir -p "$(dirname "$1")"
  printf 'benchmark_root: %s\nbddl_files: %s\ninit_states: %s\ndatasets: %s\nassets: %s\n' "$2" "$3" "$4" "$5" "$6" > "$1"
}

# ---------------- LIBERO-PRO ----------------
if [ -d "${PRO_REPO}/libero/libero" ] && [ -n "${PRO_HF}" ]; then
  P=${OUT}/libero_pro_overlay
  if fresh "$P"; then
    mkdir -p "$P/libero"
    cat > "$P/libero/__init__.py" <<EOF
# Overlay that makes \`import libero\` resolve to the LIBERO-PRO repo, without touching the lerobot env.
# Put this directory first on PYTHONPATH; see run_eval_scripts/run_libero_pro.sh. Built by setup_overlays.sh.
__path__ = ["${PRO_REPO}/libero"]
EOF
    for kind in bddl_files init_files; do
      mkdir -p "$P/data/${kind}"
      for d in "${PRO_REPO}/libero/libero/${kind}"/*/ "${PRO_HF}/${kind}"/*/; do  # HF suites win on a name clash
        [ -d "$d" ] && ln -sfn "${d%/}" "$P/data/${kind}/$(basename "$d")"
      done
    done
    B=${PRO_REPO}/libero/libero
    yaml "$P/config/config.yaml" "$B" "$P/data/bddl_files" "$P/data/init_files" "${PRO_REPO}/libero/datasets" "$B/assets"
    for lvl in x0.1 x0.2 x0.3 x0.4 x0.5 y0.1 y0.2 y0.3 y0.4 y0.5; do
      for kind in bddl_files init_files; do
        mkdir -p "$P/temp_${lvl}/${kind}"
        ln -sfn "$B/${kind}/libero_object_temp_${lvl}" "$P/temp_${lvl}/${kind}/libero_object_temp"
      done
      yaml "$P/config_temp_${lvl}/config.yaml" "$B" "$P/temp_${lvl}/bddl_files" "$P/temp_${lvl}/init_files" \
           "${PRO_REPO}/libero/datasets" "$B/assets"
    done
    echo "LIBERO-PRO overlay: $P ($(ls "$P/data/bddl_files" | wc -l) bddl suites)"
  fi
else
  echo "skip LIBERO-PRO: need ${PRO_REPO} and the HF snapshot under ${ROOT}/LIBERO-PRO/datasets--zhouxueyang--LIBERO-Pro"
fi

# ---------------- LIBERO-plus ----------------
if [ -d "${PLUS_REPO}/libero/libero" ]; then
  P=${OUT}/libero_plus_overlay
  if fresh "$P"; then
    mkdir -p "$P/libero"
    cat > "$P/libero/__init__.py" <<EOF
# Overlay that makes \`import libero\` resolve to the LIBERO-plus fork (a namespace package without __init__.py,
# which would otherwise lose against the libero package installed in the lerobot env). Put this directory first on
# PYTHONPATH; see run_eval_scripts/run_libero_plus.sh. Built by setup_overlays.sh.
__path__ = ["${PLUS_REPO}/libero"]
EOF
    B=${PLUS_REPO}/libero/libero
    yaml "$P/config/config.yaml" "$B" "$B/bddl_files" "$B/init_files" "${PLUS_REPO}/libero/datasets" "$B/assets"
    if [ "${SKIP_PIP:-0}" != 1 ]; then
      "${PY}" -m pip install --quiet --no-deps --target "$P/site" scikit-image==0.25.2 lazy_loader==0.6
    fi
    echo "LIBERO-plus overlay: $P"
  fi
else
  echo "skip LIBERO-plus: ${PLUS_REPO} not found"
fi

# ---------------- MuJoCo 3.3.2 ----------------
M=${MJ_DIR}/py312_mj_3.3.2
if [ "${SKIP_PIP:-0}" != 1 ] && fresh "$M"; then
  "${PY}" -m pip install --quiet --no-deps --target "$M" mujoco==3.3.2
  echo "MuJoCo overlay: $M ($(PYTHONPATH=$M "${PY}" -c 'import mujoco; print(mujoco.__version__)'))"
fi
