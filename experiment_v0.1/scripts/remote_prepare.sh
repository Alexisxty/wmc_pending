#!/usr/bin/env bash
set -euo pipefail

cd /public/home/xty/workdir/wmc

uv sync
uv run python experiment_v0.1/scripts/validate_experiment_inputs.py --config experiment_v0.1/configs/experiment.yaml
uv run python experiment_v0.1/scripts/prepare_llamafactory_data.py --config experiment_v0.1/configs/experiment.yaml
uv run python experiment_v0.1/scripts/generate_llamafactory_configs.py --config experiment_v0.1/configs/experiment.yaml
uv run python experiment_v0.1/scripts/validate_experiment_repo.py --root experiment_v0.1
