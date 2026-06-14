#!/usr/bin/env bash
#SBATCH --job-name=wmc-lf-sft
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=512G
#SBATCH --time=24:00:00
#SBATCH --output=/public/home/xty/workdir/wmc/experiment_v0.1/logs/slurm/%x-%j.out
#SBATCH --error=/public/home/xty/workdir/wmc/experiment_v0.1/logs/slurm/%x-%j.err

set -euo pipefail

PROJECT_ROOT=/public/home/xty/workdir/wmc
EXPERIMENT_ROOT=${PROJECT_ROOT}/experiment_v0.1

if [[ -z "${CONFIG:-}" ]]; then
  echo "CONFIG is required. Use scripts/submit_llamafactory_sft.sh <config.yaml>." >&2
  exit 2
fi

mkdir -p "${EXPERIMENT_ROOT}/logs/slurm"
cd "${PROJECT_ROOT}"

echo "job_id=${SLURM_JOB_ID:-unknown}"
echo "node_list=${SLURM_JOB_NODELIST:-unknown}"
echo "config=${CONFIG}"
echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unset}"

bash "${EXPERIMENT_ROOT}/scripts/remote_run_llamafactory_sft.sh" "${CONFIG}"
