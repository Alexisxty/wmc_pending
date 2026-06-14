#!/usr/bin/env bash
set -euo pipefail

cd /public/home/xty/workdir/wmc

uv run python experiment_v0.1/scripts/run_baselines.py --config experiment_v0.1/configs/experiment.yaml "$@" \
  2>&1 | tee experiment_v0.1/logs/baselines.log
