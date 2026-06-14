#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 <llamafactory_yaml>" >&2
  exit 2
fi

CONFIG_PATH="$1"

PROJECT_ROOT=/public/home/xty/workdir/wmc
EXPERIMENT_ROOT=${PROJECT_ROOT}/experiment_v0.1
LLAMAFACTORY_ROOT=/public/home/xty/workdir/LLaMA-Factory

if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "Missing config: ${CONFIG_PATH}" >&2
  exit 2
fi

source /public/home/xty/miniconda3/etc/profile.d/conda.sh
conda activate llm310
export PYTHONPATH=${LLAMAFACTORY_ROOT}/src:${PYTHONPATH:-}
export HF_HOME=/publicssd/xty/models/cache
export TRANSFORMERS_CACHE=/publicssd/xty/models/cache
export HF_DATASETS_CACHE=/publicssd/xty/datasets/cache
export TOKENIZERS_PARALLELISM=false

cd "${LLAMAFACTORY_ROOT}"

LOG_DIR=${EXPERIMENT_ROOT}/logs
mkdir -p "${LOG_DIR}"
LOG_NAME="$(basename "${CONFIG_PATH}" .yaml).log"
JOB_TAG="$(basename "${CONFIG_PATH}" .yaml)"
MONITOR_LOG="${LOG_DIR}/${JOB_TAG}.gpu_monitor.jsonl"
MONITOR_INTERVAL="${GPU_MONITOR_INTERVAL:-60}"
MONITOR_PID=""

cleanup_monitor() {
  if [[ -n "${MONITOR_PID}" ]] && kill -0 "${MONITOR_PID}" 2>/dev/null; then
    kill "${MONITOR_PID}" 2>/dev/null || true
    wait "${MONITOR_PID}" 2>/dev/null || true
  fi
}
trap cleanup_monitor EXIT

python "${EXPERIMENT_ROOT}/scripts/gpu_monitor.py" \
  --interval "${MONITOR_INTERVAL}" \
  --log-file "${MONITOR_LOG}" \
  --tag "${JOB_TAG}" \
  --stdout &
MONITOR_PID=$!

echo "gpu_monitor_pid=${MONITOR_PID}"
echo "gpu_monitor_log=${MONITOR_LOG}"
echo "gpu_monitor_interval_sec=${MONITOR_INTERVAL}"

set +e
python -m llamafactory.cli train "${CONFIG_PATH}" 2>&1 | tee "${LOG_DIR}/${LOG_NAME}"
TRAIN_STATUS=${PIPESTATUS[0]}
set -e

exit "${TRAIN_STATUS}"
