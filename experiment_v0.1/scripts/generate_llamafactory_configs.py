from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from exp_model_selection.data import load_config


RUN_MATRIX = {
    "next_status": ["command_only", "task_command", "prefix_k4_command", "prefix_k8_command"],
    "tool_success": ["command_only", "task_command", "prefix_k4_command", "prefix_k8_command"],
    "intervention": ["status_only", "prefix_k8"],
}


MODEL_KEYS = {
    "qwen3_coder_30b": "primary",
    "qwen3_30b": "ablation",
}


def slug(value: str) -> str:
    return value.replace("/", "_").replace("-", "_")


def lora_target_slug(value: object) -> str:
    if isinstance(value, list):
        raw = "_".join(str(item) for item in value)
    else:
        raw = str(value)
    return slug(raw.replace(",", "_").replace(" ", ""))


def build_config(config: dict, model_key: str, objective: str, variant: str) -> dict:
    exp_root = Path(config["experiment_root"])
    lf_cfg = config["llamafactory"]
    model_name = config["models"][MODEL_KEYS[model_key]]
    out_variant = variant.replace("_command", "")
    target_slug = lora_target_slug(lf_cfg["lora_target"])
    return {
        "model_name_or_path": model_name,
        "trust_remote_code": True,
        "stage": "sft",
        "do_train": True,
        "finetuning_type": lf_cfg["finetuning_type"],
        "lora_rank": lf_cfg["lora_rank"],
        "lora_alpha": lf_cfg["lora_alpha"],
        "lora_dropout": lf_cfg["lora_dropout"],
        "lora_target": lf_cfg["lora_target"],
        "dataset_dir": str(exp_root / "llamafactory_data"),
        "dataset": f"wmc_{objective}_{variant}_train",
        "eval_dataset": f"wmc_{objective}_{variant}_val",
        "template": lf_cfg["template"],
        "cutoff_len": lf_cfg["cutoff_len"],
        "train_on_prompt": lf_cfg["train_on_prompt"],
        "mask_history": lf_cfg["mask_history"],
        "overwrite_cache": True,
        "preprocessing_num_workers": lf_cfg["preprocessing_num_workers"],
        "dataloader_num_workers": lf_cfg["dataloader_num_workers"],
        "output_dir": str(exp_root / "artifacts" / model_key / objective / out_variant / f"lora_{target_slug}"),
        "logging_steps": lf_cfg["logging_steps"],
        "save_steps": lf_cfg["save_steps"],
        "plot_loss": True,
        "overwrite_output_dir": False,
        "save_only_model": False,
        "report_to": "none",
        "per_device_train_batch_size": lf_cfg["per_device_train_batch_size"],
        "gradient_accumulation_steps": lf_cfg["gradient_accumulation_steps"],
        "learning_rate": lf_cfg["learning_rate"],
        "num_train_epochs": lf_cfg["num_train_epochs"],
        "lr_scheduler_type": lf_cfg["lr_scheduler_type"],
        "warmup_ratio": lf_cfg["warmup_ratio"],
        "bf16": lf_cfg["bf16"],
        "deepspeed": lf_cfg["deepspeed"],
        "ddp_timeout": 180000000,
        "resume_from_checkpoint": None,
        "per_device_eval_batch_size": lf_cfg["per_device_eval_batch_size"],
        "eval_strategy": "steps",
        "eval_steps": lf_cfg["eval_steps"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    out_dir = ROOT / "configs" / "llamafactory" / "generated"
    out_dir.mkdir(parents=True, exist_ok=True)
    for model_key in MODEL_KEYS:
        for objective, variants in RUN_MATRIX.items():
            for variant in variants:
                cfg = build_config(config, model_key, objective, variant)
                out_path = out_dir / f"{model_key}_{objective}_{variant}_lora_sft.yaml"
                out_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
                print(out_path)


if __name__ == "__main__":
    main()
