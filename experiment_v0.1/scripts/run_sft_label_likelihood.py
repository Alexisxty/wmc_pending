from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from exp_model_selection.data import build_text, get_path, load_config, normalize_label, read_jsonl, source_path, write_jsonl
from exp_model_selection.metrics import compute_metrics


SYSTEM_PROMPTS = {
    "next_status": "You predict the result of a coding agent tool action. Answer with one label only.",
    "tool_success": "You predict whether a coding agent tool action succeeds. Answer with one label only.",
    "intervention": "You predict the next intervention for a coding agent after a tool observation. Answer with one label only.",
}


def softmax(values: list[float]) -> list[float]:
    m = max(values)
    exps = [math.exp(v - m) for v in values]
    total = sum(exps)
    return [v / total for v in exps]


def chat_prompt(tokenizer: Any, objective: str, variant: str, sample: dict[str, Any], labels: list[str]) -> str:
    user_text = build_text(sample, variant)
    user_text = f"{user_text}\n\nChoose {objective} from: {', '.join(labels)}.\nAnswer with one label only."
    messages = [
        {"role": "system", "content": SYSTEM_PROMPTS[objective]},
        {"role": "user", "content": user_text},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def label_scores(
    model: Any,
    tokenizer: Any,
    prompt: str,
    labels: list[str],
    max_length: int,
) -> tuple[list[float], list[float]]:
    label_ids = [tokenizer(label, add_special_tokens=False).input_ids for label in labels]
    max_label_len = max(len(ids) for ids in label_ids)
    max_prompt_len = max(32, max_length - max_label_len - 4)
    prompt_ids = tokenizer(prompt, add_special_tokens=False, truncation=True, max_length=max_prompt_len).input_ids

    rows = [prompt_ids + ids for ids in label_ids]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    max_row_len = max(len(row) for row in rows)
    input_ids = torch.full((len(rows), max_row_len), pad_id, dtype=torch.long, device=model.device)
    attention_mask = torch.zeros_like(input_ids)
    for row_idx, row in enumerate(rows):
        input_ids[row_idx, : len(row)] = torch.tensor(row, dtype=torch.long, device=model.device)
        attention_mask[row_idx, : len(row)] = 1

    with torch.inference_mode():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        log_probs = torch.log_softmax(logits[:, :-1, :], dim=-1)

    scores: list[float] = []
    prompt_len = len(prompt_ids)
    for row_idx, ids in enumerate(label_ids):
        token_scores = []
        for offset, token_id in enumerate(ids):
            logit_pos = prompt_len + offset - 1
            token_scores.append(float(log_probs[row_idx, logit_pos, token_id].detach().cpu()))
        scores.append(sum(token_scores) / max(1, len(token_scores)))

    return scores, softmax(scores)


@contextmanager
def results_lock(exp_root: Path) -> Iterator[None]:
    lock_path = exp_root / "logs" / "sft_results.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w", encoding="utf-8") as handle:
        try:
            import fcntl
        except ImportError:
            yield
            return

        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def update_sft_results(exp_root: Path, objective: str, method: str, metrics: dict[str, Any]) -> None:
    path = exp_root / "sft_results.json"
    results: dict[str, Any] = {}
    if path.exists():
        results = json.loads(path.read_text(encoding="utf-8"))
    results.setdefault(objective, {})[method] = metrics
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


def render_sft_markdown(exp_root: Path, objective: str, method: str, metrics: dict[str, Any]) -> None:
    out = exp_root / "sft_results.md"
    lines = []
    if out.exists():
        existing = out.read_text(encoding="utf-8").rstrip()
        if existing and existing != "# SFT Results\n\nNot run yet.":
            lines.append(existing)
            lines.append("")
    if not lines:
        lines.append("# SFT Results")
        lines.append("")
    lines.extend(
        [
            f"## {objective} / {method}",
            "",
            f"- accuracy: {metrics['accuracy']:.4f}",
            f"- macro-F1: {metrics['macro_f1']:.4f}",
            f"- weighted-F1: {metrics['weighted_f1']:.4f}",
            f"- failure AUROC: {metrics['failure_auroc'] if metrics['failure_auroc'] is not None else 'n/a'}",
            f"- ECE: {metrics['ece']:.4f}",
            f"- Brier: {metrics['brier_score']:.4f}",
            f"- AURC: {metrics['risk_coverage_aurc']:.4f}",
            "",
        ]
    )
    out.write_text("\n".join(lines), encoding="utf-8")


def adapter_slug(path: Path) -> str:
    parts = [part for part in path.parts[-4:] if part and part != "/"]
    return "_".join(parts).replace(".", "_").replace("-", "_")


def load_lora_model(model_path: str, adapter_dir: Path, device_map: str) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
    )
    model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    model.eval()
    return tokenizer, model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--objective", required=True, choices=["next_status", "tool_success", "intervention"])
    parser.add_argument("--variant", required=True)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--model-key", default="primary", choices=["primary", "ablation"])
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--device-map", default="auto")
    args = parser.parse_args()

    if not args.adapter_dir.exists():
        raise FileNotFoundError(f"Missing adapter directory: {args.adapter_dir}")

    config = load_config(args.config)
    exp_root = Path(config["experiment_root"])
    obj_cfg = config["objectives"][args.objective]
    labels = [str(label) for label in obj_cfg["labels"]]
    rows = read_jsonl(source_path(Path(config["data_root"]), args.split, obj_cfg["source_file"]))
    if args.max_samples is not None:
        rows = rows[: args.max_samples]

    tokenizer, model = load_lora_model(config["models"][args.model_key], args.adapter_dir, args.device_map)

    y_true: list[str] = []
    y_pred: list[str] = []
    probs: list[list[float]] = []
    pred_rows: list[dict[str, Any]] = []
    started = time.time()
    for index, row in enumerate(rows, start=1):
        truth = normalize_label(get_path(row, obj_cfg["target_path"]))
        prompt = chat_prompt(tokenizer, args.objective, args.variant, row, labels)
        scores, row_probs = label_scores(model, tokenizer, prompt, labels, args.max_length)
        pred_idx = int(np.argmax(row_probs))
        pred = labels[pred_idx]
        y_true.append(truth)
        y_pred.append(pred)
        probs.append(row_probs)
        pred_rows.append(
            {
                "sample_id": row.get("sample_id"),
                "episode_id": row.get("episode_id"),
                "step_id": row.get("step_id"),
                "true_label": truth,
                "pred_label": pred,
                "labels": labels,
                "scores": [round(x, 8) for x in scores],
                "probs": [round(x, 8) for x in row_probs],
                "objective": args.objective,
                "variant": args.variant,
                "model_key": args.model_key,
                "adapter_dir": str(args.adapter_dir),
            }
        )
        if index == 1 or index % 100 == 0 or index == len(rows):
            elapsed = time.time() - started
            rate = index / elapsed if elapsed > 0 else 0.0
            remaining = (len(rows) - index) / rate if rate > 0 else 0.0
            print(
                f"progress objective={args.objective} variant={args.variant} "
                f"done={index}/{len(rows)} rate={rate:.3f}/s eta_sec={remaining:.0f}",
                flush=True,
            )

    prob_array = np.array(probs, dtype=np.float64)
    metrics = compute_metrics(y_true, y_pred, labels, probs=prob_array)
    method = f"lora_sft_{args.model_key}_{args.variant}_{adapter_slug(args.adapter_dir)}"
    pred_path = exp_root / "predictions" / "sft" / f"{args.objective}.{method}.{args.split}.jsonl"
    write_jsonl(pred_path, pred_rows)
    metric_path = exp_root / "predictions" / "sft" / f"{args.objective}.{method}.{args.split}.metrics.json"
    metric_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    with results_lock(exp_root):
        update_sft_results(exp_root, args.objective, method, metrics)
        render_sft_markdown(exp_root, args.objective, method, metrics)
    print(json.dumps({"predictions": str(pred_path), "metrics": metrics}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
