# AGENTS.md

This repository is a code/config workspace for tool-grounded world-model
experiments. Treat all data, model outputs, and infrastructure details as
external runtime state unless they are explicitly represented by small config or
summary files in Git.

## Environment Checks

Before running commands, confirm where the command will execute:

```bash
pwd
hostname
uname -a
```

If the repository is mounted from a remote machine, remember that editing files
through the mount does not mean Python, Git, CUDA, or Slurm commands run on the
remote machine. GPU training and Slurm jobs must run on the training server.

## Project Rules

- Use `uv` for the project Python environment.
- Use LLaMA-Factory as an external framework checkout; do not vendor its source
  tree into this repository.
- Do not train a final-success reward model in this experiment.
- Do not run an online agent from this repository.
- Do not modify the strict-clean data package in place.
- Use only strict-clean training views or SFT-ready prompt files for training.

## Data and Privacy

Never commit or upload:

- raw gateway logs
- sanitized raw archives
- stitched episodes or full step dumps
- request/response headers
- raw request bodies or response bodies
- SSE raw payloads
- audit markdown or audit evidence
- API keys, tokens, passwords, authorization headers, session identifiers,
  private keys, or local VPN/SSH configuration
- model weights, LoRA adapters, Slurm logs, prediction dumps, or generated
  training JSONL files

The expected data root is external:

```text
data/hcwm_v04_pilot_minimal/
```

Keep that directory ignored by Git.

## Active Experiment

Use `experiment_v0.1` for the active model-selection work. The main objectives
are:

- `next_status`
- `tool_success`
- `intervention`

Run baselines and evaluations through the scripts in
`experiment_v0.1/scripts/`. Review generated LLaMA-Factory configs before
submitting Slurm jobs.
