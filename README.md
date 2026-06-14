# WMC Pending

Tool-grounded world-model experiment workspace for coding-agent trajectory data.

This repository contains the training/evaluation code, experiment configs, and
summary reports for the strict-clean HCWM v0.4 pilot package. It intentionally
does not contain raw logs, sanitized archives, intermediate episodes/steps,
training JSONL payloads, model checkpoints, LoRA adapters, Slurm logs, or audit
evidence.

## Scope

The active experiment is `experiment_v0.1`.

Objectives:

- `next_status`: `success`, `error`, `permission_denied`, `timeout`, `running`
- `tool_success`: `true`, `false`
- `intervention`: `continue`, `report_error`, `ask_user`, `retry`

Out of scope:

- final-success reward-model training
- online agent execution
- raw gateway-log processing
- raw evidence / headers / request body / response body ingestion

## Repository Layout

```text
.
├── AGENTS.md
├── README.md
├── pyproject.toml
├── uv.lock
├── main.py
├── experiment_v0.1/
│   ├── README.md
│   ├── baseline_results.md
│   ├── baseline_results_zero_shot.md
│   ├── baseline_results.json
│   ├── sft_results.md
│   ├── configs/
│   │   ├── experiment.yaml
│   │   ├── model_plan.yaml
│   │   ├── baselines/
│   │   ├── eval/
│   │   └── llamafactory/
│   ├── scripts/
│   │   ├── run_baselines.py
│   │   ├── run_zero_shot_label_likelihood.py
│   │   ├── run_sft_label_likelihood.py
│   │   ├── prepare_llamafactory_data.py
│   │   ├── generate_llamafactory_configs.py
│   │   ├── evaluate_label_predictions.py
│   │   ├── gpu_monitor.py
│   │   └── submit_*.sh / slurm_*.sbatch
│   ├── src/exp_model_selection/
│   ├── artifacts/.gitkeep
│   ├── logs/.gitkeep
│   ├── predictions/.gitkeep
│   └── llamafactory_data/
└── third_party/
    ├── README.md
    └── LLaMA-Factory.VERSION
```

Generated directories are represented by `.gitkeep` files only. Their contents
are external runtime artifacts and are ignored by Git.

## External Data Contract

Place the strict-clean pilot package outside Git at:

```text
data/hcwm_v04_pilot_minimal/
```

Expected files include:

```text
data/{train,val,test}/next_observation_prediction.jsonl
data/{train,val,test}/intervention_prediction.jsonl
sft/.../*.jsonl
configs/label_map_v04.json
reports/*.md
```

Only the strict-clean training views should be used. Do not add raw logs,
stitched episodes, full steps, audit markdown, raw request/response bodies, or
headers to this repository.

## Environment

Python dependencies are managed with `uv`.

```bash
uv sync
uv run python experiment_v0.1/scripts/validate_experiment_repo.py
```

Training uses LLaMA-Factory as an external framework checkout. This repository
records the expected framework revision in:

```text
third_party/LLaMA-Factory.VERSION
```

The framework source tree is not vendored here. On a training server, set up the
checkout separately and update the path variables at the top of the shell
scripts if your deployment path differs.

## Baselines

Run local/non-neural baselines:

```bash
bash experiment_v0.1/scripts/remote_prepare.sh
bash experiment_v0.1/scripts/remote_run_baselines.sh
```

Baselines include:

- majority
- regex heuristic
- TF-IDF command-only
- TF-IDF prefix-k8
- zero-shot label-likelihood variants

## LLaMA-Factory SFT

Generate or refresh LLaMA-Factory data/configs:

```bash
uv run python experiment_v0.1/scripts/prepare_llamafactory_data.py
uv run python experiment_v0.1/scripts/generate_llamafactory_configs.py
```

Submit one LoRA SFT job after reviewing the generated YAML:

```bash
bash experiment_v0.1/scripts/submit_llamafactory_sft.sh \
  /path/to/wmc/experiment_v0.1/configs/llamafactory/generated/qwen3_coder_30b_next_status_prefix_k8_command_lora_sft.yaml
```

Evaluate a completed adapter with label likelihood:

```bash
bash experiment_v0.1/scripts/submit_sft_label_likelihood.sh \
  next_status prefix_k8_command /path/to/adapter_dir
```

The SFT launcher starts `experiment_v0.1/scripts/gpu_monitor.py` automatically
for future jobs. It writes JSONL telemetry under `experiment_v0.1/logs/`.

## Safety Rules

- Never commit raw gateway logs, raw archives, audit evidence, headers, raw
  request/response bodies, or full stdout/stderr dumps.
- Never commit API keys, passwords, tokens, session identifiers, private keys,
  or local SSH/VPN configuration.
- Keep model weights, LoRA adapters, prediction dumps, and Slurm logs outside
  Git.
- Use the strict-clean `train_text_view` / SFT prompt materialization only.

## Current Status

The repository includes completed baseline and zero-shot summary reports for
the first experiment pass. LoRA SFT results should be committed only after the
corresponding adapter evaluation has completed.
