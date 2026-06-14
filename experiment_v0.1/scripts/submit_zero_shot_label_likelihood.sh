#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <objective> <variant>" >&2
  echo "Examples:" >&2
  echo "  $0 next_status prefix_k8_command" >&2
  echo "  $0 tool_success prefix_k8_command" >&2
  echo "  $0 intervention prefix_k8" >&2
  exit 2
fi

OBJECTIVE_VALUE="$1"
VARIANT_VALUE="$2"

PROJECT_ROOT=/public/home/xty/workdir/wmc
EXPERIMENT_ROOT=${PROJECT_ROOT}/experiment_v0.1

PARTITION=${PARTITION:-gpu300}
NODELIST=${NODELIST:-}
GRES=${GRES:-gpu:NVIDIAH10080GBHBM3:1}
CPUS_PER_TASK=${CPUS_PER_TASK:-16}
MEM=${MEM:-256G}
TIME_LIMIT=${TIME_LIMIT:-12:00:00}
SPLIT=${SPLIT:-test}
MODEL_KEY=${MODEL_KEY:-primary}
MAX_SAMPLES=${MAX_SAMPLES:-}

mkdir -p "${EXPERIMENT_ROOT}/logs/slurm"

EXPORTS="ALL,OBJECTIVE=${OBJECTIVE_VALUE},VARIANT=${VARIANT_VALUE},SPLIT=${SPLIT},MODEL_KEY=${MODEL_KEY},MAX_SAMPLES=${MAX_SAMPLES}"
SBATCH_ARGS=(
  --partition="${PARTITION}"
  --gres="${GRES}"
  --cpus-per-task="${CPUS_PER_TASK}"
  --mem="${MEM}"
  --time="${TIME_LIMIT}"
  --export="${EXPORTS}"
)

if [[ -n "${NODELIST}" ]]; then
  SBATCH_ARGS+=(--nodelist="${NODELIST}")
fi

sbatch "${SBATCH_ARGS[@]}" "${EXPERIMENT_ROOT}/scripts/slurm_zero_shot_label_likelihood.sbatch"
