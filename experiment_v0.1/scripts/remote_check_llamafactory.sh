#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/public/home/xty/workdir/wmc
EXPERIMENT_ROOT=${PROJECT_ROOT}/experiment_v0.1
LLAMAFACTORY_ROOT=/public/home/xty/workdir/LLaMA-Factory

source /public/home/xty/miniconda3/etc/profile.d/conda.sh
conda activate llm310

export PYTHONPATH=${LLAMAFACTORY_ROOT}/src:${PYTHONPATH:-}
cd "${PROJECT_ROOT}"

python "${EXPERIMENT_ROOT}/scripts/check_runtime_env.py"

cd "${LLAMAFACTORY_ROOT}"
python -m llamafactory.cli train -h >/tmp/llamafactory_help.txt 2>&1 || true
/usr/bin/head -n 40 /tmp/llamafactory_help.txt
