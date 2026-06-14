#!/usr/bin/env bash
#SBATCH --job-name=wmc-sft-eval
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=12:00:00
#SBATCH --output=/public/home/xty/workdir/wmc/experiment_v0.1/logs/slurm/%x-%j.out
#SBATCH --error=/public/home/xty/workdir/wmc/experiment_v0.1/logs/slurm/%x-%j.err

set -euo pipefail

PROJECT_ROOT=/public/home/xty/workdir/wmc
EXPERIMENT_ROOT=${PROJECT_ROOT}/experiment_v0.1

: "${OBJECTIVE:?OBJECTIVE is required}"
: "${VARIANT:?VARIANT is required}"
: "${ADAPTER_DIR:?ADAPTER_DIR is required}"

SPLIT=${SPLIT:-test}
MODEL_KEY=${MODEL_KEY:-primary}
MAX_SAMPLES=${MAX_SAMPLES:-}

mkdir -p "${EXPERIMENT_ROOT}/logs/slurm"
cd "${PROJECT_ROOT}"

source /public/home/xty/miniconda3/etc/profile.d/conda.sh
conda activate llm310
export PYTHONPATH=${EXPERIMENT_ROOT}/src:${PYTHONPATH:-}
export HF_HOME=/publicssd/xty/models/cache
export TRANSFORMERS_CACHE=/publicssd/xty/models/cache
export HF_DATASETS_CACHE=/publicssd/xty/datasets/cache
export TOKENIZERS_PARALLELISM=false

CMD=(
  python "${EXPERIMENT_ROOT}/scripts/run_sft_label_likelihood.py"
  --config "${EXPERIMENT_ROOT}/configs/experiment.yaml"
  --objective "${OBJECTIVE}"
  --variant "${VARIANT}"
  --adapter-dir "${ADAPTER_DIR}"
  --split "${SPLIT}"
  --model-key "${MODEL_KEY}"
)

if [[ -n "${MAX_SAMPLES}" ]]; then
  CMD+=(--max-samples "${MAX_SAMPLES}")
fi

echo "job_id=${SLURM_JOB_ID:-unknown}"
echo "node_list=${SLURM_JOB_NODELIST:-unknown}"
echo "objective=${OBJECTIVE}"
echo "variant=${VARIANT}"
echo "split=${SPLIT}"
echo "model_key=${MODEL_KEY}"
echo "adapter_dir=${ADAPTER_DIR}"
"${CMD[@]}"
