from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from exp_model_selection.data import build_text, get_path, load_config, normalize_label, read_jsonl, write_jsonl


SYSTEM_PROMPTS = {
    "next_status": "You predict the result of a coding agent tool action. Answer with one label only.",
    "tool_success": "You predict whether a coding agent tool action succeeds. Answer with one label only.",
    "intervention": "You predict the next intervention for a coding agent after a tool observation. Answer with one label only.",
}


OBJECTIVE_VARIANTS = {
    "next_status": ["command_only", "task_command", "prefix_k4_command", "prefix_k8_command"],
    "tool_success": ["command_only", "task_command", "prefix_k4_command", "prefix_k8_command"],
    "intervention": ["status_only", "prefix_k8"],
}


def instruction(objective: str, labels: list[str]) -> str:
    return f"{SYSTEM_PROMPTS[objective]}\nChoose from: {', '.join(labels)}."


def make_user_content(objective: str, variant: str, sample: dict[str, Any], labels: list[str]) -> str:
    text = build_text(sample, variant)
    return f"{text}\n\nChoose {objective} from: {', '.join(labels)}."


def convert_split(config: dict[str, Any], objective: str, variant: str, split: str, out_dir: Path) -> str:
    data_root = Path(config["data_root"])
    obj_cfg = config["objectives"][objective]
    src = data_root / "data" / split / obj_cfg["source_file"]
    rows = read_jsonl(src)
    labels = [str(label) for label in obj_cfg["labels"]]
    converted = []
    for row in rows:
        label = normalize_label(get_path(row, obj_cfg["target_path"]))
        if label not in labels:
            raise ValueError(f"Unexpected label {label!r} in {src} for {objective}; allowed={labels}")
        converted.append(
            {
                "messages": [
                    {"role": "system", "content": instruction(objective, labels)},
                    {"role": "user", "content": make_user_content(objective, variant, row, labels)},
                    {"role": "assistant", "content": label},
                ],
                "sample_id": row.get("sample_id"),
                "episode_id": row.get("episode_id"),
                "step_id": row.get("step_id"),
                "objective": objective,
                "variant": variant,
                "split": split,
                "metadata": {
                    "source_package": "hcwm_v04_pilot_minimal",
                    "strict_clean_v04": bool((row.get("metadata") or {}).get("strict_clean_v04")),
                    "episode_family": (row.get("metadata") or {}).get("episode_family"),
                    "join_method": (row.get("metadata") or {}).get("join_method"),
                    "task_quality": (row.get("metadata") or {}).get("task_quality"),
                },
            }
        )
    rel_file = f"{objective}/{variant}/{split}.jsonl"
    write_jsonl(out_dir / rel_file, converted)
    return rel_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    out_dir = Path(config["experiment_root"]) / "llamafactory_data"
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_info: dict[str, Any] = {}
    for objective, variants in OBJECTIVE_VARIANTS.items():
        labels = [str(label) for label in config["objectives"][objective]["labels"]]
        for variant in variants:
            for split in config["splits"]:
                rel_file = convert_split(config, objective, variant, split, out_dir)
                name = f"wmc_{objective}_{variant}_{split}"
                dataset_info[name] = {
                    "file_name": rel_file,
                    "formatting": "sharegpt",
                    "columns": {"messages": "messages"},
                    "tags": {
                        "role_tag": "role",
                        "content_tag": "content",
                        "user_tag": "user",
                        "assistant_tag": "assistant",
                        "system_tag": "system",
                    },
                    "labels": labels,
                }

    (out_dir / "dataset_info.json").write_text(json.dumps(dataset_info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote LLaMA-Factory data to {out_dir}")


if __name__ == "__main__":
    main()
