# experiment_v0.1

This is the active model-selection experiment for the strict-clean HCWM v0.4 pilot package.

Scope:

- Train and evaluate tool-grounded world-model classifiers.
- Use LLaMA-Factory LoRA SFT for the first SFT pass.
- Use only self-contained strict-clean training views from `data/hcwm_v04_pilot_minimal`.
- Do not train a final-success reward model.
- Do not run an online agent.
- Do not read raw gateway logs, raw evidence, request/response bodies, headers, audit markdown, or intermediate episode/step files.

Objectives:

- `next_status`: `success`, `error`, `permission_denied`, `timeout`, `running`
- `tool_success`: `true`, `false`
- `intervention`: `continue`, `report_error`, `ask_user`, `retry`

Input variants:

- `next_status` and `tool_success`: `command_only`, `task_command`, `prefix_k4_command`, `prefix_k8_command`
- `intervention`: `status_only`, `prefix_k8`

Baselines:

- majority
- regex heuristic
- TF-IDF command-only
- TF-IDF prefix-k8
- Qwen3-Coder-30B zero-shot label likelihood

LLaMA-Factory:

```text
/public/home/xty/workdir/LLaMA-Factory
```

Remote prepare:

```bash
cd /public/home/xty/workdir/wmc
bash experiment_v0.1/scripts/remote_prepare.sh
```

Run non-neural baselines:

```bash
cd /public/home/xty/workdir/wmc
bash experiment_v0.1/scripts/remote_run_baselines.sh
```

Check LLaMA-Factory runtime:

```bash
cd /public/home/xty/workdir/wmc
bash experiment_v0.1/scripts/remote_check_llamafactory.sh
```

Submit one LoRA SFT job after reviewing the generated YAML:

```bash
cd /public/home/xty/workdir/wmc
bash experiment_v0.1/scripts/submit_llamafactory_sft.sh \
  /public/home/xty/workdir/wmc/experiment_v0.1/configs/llamafactory/generated/qwen3_coder_30b_next_status_prefix_k8_command_lora_sft.yaml
```

Default Slurm target is `gpu300` node `gpu8`, because current Slurm metadata shows H100 GRES on `gpu8`; `com300` currently exposes no GPU GRES.
