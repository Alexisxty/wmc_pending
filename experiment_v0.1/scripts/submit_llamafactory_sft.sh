#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 <llamafactory_config.yaml>" >&2
  echo "Example: $0 /public/home/xty/workdir/wmc/experiment_v0.1/configs/llamafactory/generated/qwen3_coder_30b_next_status_prefix_k8_command_lora_sft.yaml" >&2
  exit 2
fi

CONFIG_PATH="$1"
PROJECT_ROOT=/public/home/xty/workdir/wmc
EXPERIMENT_ROOT=${PROJECT_ROOT}/experiment_v0.1

if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "Missing config: ${CONFIG_PATH}" >&2
  exit 2
fi

PARTITION=${PARTITION:-gpu300}
NODELIST=${NODELIST:-}
GRES=${GRES:-gpu:NVIDIAH10080GBHBM3:8}
CPUS_PER_TASK=${CPUS_PER_TASK:-32}
MEM=${MEM:-512G}
TIME_LIMIT=${TIME_LIMIT:-24:00:00}

mkdir -p "${EXPERIMENT_ROOT}/logs/slurm"

SBATCH_ARGS=(
  --partition="${PARTITION}"
  --gres="${GRES}"
  --cpus-per-task="${CPUS_PER_TASK}"
  --mem="${MEM}"
  --time="${TIME_LIMIT}"
  --export="ALL,CONFIG=${CONFIG_PATH}"
)

if [[ -n "${NODELIST}" ]]; then
  SBATCH_ARGS+=(--nodelist="${NODELIST}")
fi

sbatch "${SBATCH_ARGS[@]}" "${EXPERIMENT_ROOT}/scripts/slurm_llamafactory_sft.sbatch"
