#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: $0 <objective> <variant> <adapter_dir>" >&2
  echo "Example:" >&2
  echo "  $0 next_status prefix_k8_command /public/home/xty/workdir/wmc/experiment_v0.1/artifacts/qwen3_coder_30b/next_status/prefix_k8/lora_q_proj_v_proj" >&2
  exit 2
fi

OBJECTIVE_VALUE="$1"
VARIANT_VALUE="$2"
ADAPTER_DIR_VALUE="$3"

PROJECT_ROOT=/public/home/xty/workdir/wmc
EXPERIMENT_ROOT=${PROJECT_ROOT}/experiment_v0.1

if [[ ! -d "${ADAPTER_DIR_VALUE}" ]]; then
  echo "Missing adapter directory: ${ADAPTER_DIR_VALUE}" >&2
  exit 2
fi

PARTITION=${PARTITION:-gpu301}
NODELIST=${NODELIST:-}
GRES=${GRES:-gpu:NVIDIAH20:1}
CPUS_PER_TASK=${CPUS_PER_TASK:-16}
MEM=${MEM:-256G}
TIME_LIMIT=${TIME_LIMIT:-12:00:00}
SPLIT=${SPLIT:-test}
MODEL_KEY=${MODEL_KEY:-primary}
MAX_SAMPLES=${MAX_SAMPLES:-}

mkdir -p "${EXPERIMENT_ROOT}/logs/slurm"

EXPORTS="ALL,OBJECTIVE=${OBJECTIVE_VALUE},VARIANT=${VARIANT_VALUE},ADAPTER_DIR=${ADAPTER_DIR_VALUE},SPLIT=${SPLIT},MODEL_KEY=${MODEL_KEY},MAX_SAMPLES=${MAX_SAMPLES}"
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

sbatch "${SBATCH_ARGS[@]}" "${EXPERIMENT_ROOT}/scripts/slurm_sft_label_likelihood.sbatch"
