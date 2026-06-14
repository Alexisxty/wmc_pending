from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from exp_model_selection.data import build_text, get_path, load_config, normalize_label, read_jsonl, source_path, write_jsonl
from exp_model_selection.metrics import compute_metrics


DEFAULT_VARIANTS = {
    "next_status": ["command_only", "prefix_k8_command"],
    "tool_success": ["command_only", "prefix_k8_command"],
    "intervention": ["status_only", "prefix_k8"],
}


def majority_predict(train_labels: list[str], count: int) -> list[str]:
    label = Counter(train_labels).most_common(1)[0][0]
    return [label] * count


def regex_predict(objective: str, rows: list[dict[str, Any]]) -> list[str]:
    preds: list[str] = []
    for row in rows:
        text = json.dumps(row.get("input", {}), ensure_ascii=False).lower()
        if objective == "tool_success":
            preds.append("false" if _looks_failed(text) else "true")
        elif objective == "next_status":
            if "permission denied" in text or "denied" in text:
                preds.append("permission_denied")
            elif "timeout" in text or "timed out" in text:
                preds.append("timeout")
            elif "still running" in text or "running" in text:
                preds.append("running")
            elif _looks_failed(text):
                preds.append("error")
            else:
                preds.append("success")
        elif objective == "intervention":
            if "permission denied" in text or "denied" in text:
                preds.append("ask_user")
            elif "timeout" in text or "timed out" in text or "command not found" in text:
                preds.append("retry")
            elif _looks_failed(text):
                preds.append("report_error")
            else:
                preds.append("continue")
        else:
            raise ValueError(objective)
    return preds


def _looks_failed(text: str) -> bool:
    return bool(
        re.search(
            r"\b(error|failed|failure|exception|traceback|exit code [1-9]|aborted|not found|no such file|cannot|permission denied)\b",
            text,
        )
    )


def tfidf_predict(
    train_rows: list[dict[str, Any]],
    train_labels: list[str],
    eval_rows: list[dict[str, Any]],
    labels: list[str],
    variant: str,
) -> tuple[list[str], np.ndarray]:
    x_train = [build_text(row, variant) for row in train_rows]
    x_eval = [build_text(row, variant) for row in eval_rows]
    model = make_pipeline(
        TfidfVectorizer(min_df=2, max_features=200_000, ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=4),
    )
    model.fit(x_train, train_labels)
    pred = model.predict(x_eval).tolist()
    raw_probs = model.predict_proba(x_eval)
    model_labels = model.classes_.tolist()
    probs = np.zeros((len(eval_rows), len(labels)), dtype=np.float64)
    label_index = {label: i for i, label in enumerate(labels)}
    for col, label in enumerate(model_labels):
        if label in label_index:
            probs[:, label_index[label]] = raw_probs[:, col]
    row_sums = probs.sum(axis=1, keepdims=True)
    probs = np.divide(probs, row_sums, out=np.full_like(probs, 1.0 / len(labels)), where=row_sums > 0)
    return pred, probs


def load_split(config: dict[str, Any], objective: str, split: str) -> tuple[list[dict[str, Any]], list[str]]:
    data_root = Path(config["data_root"])
    obj_cfg = config["objectives"][objective]
    rows = read_jsonl(source_path(data_root, split, obj_cfg["source_file"]))
    labels = [normalize_label(get_path(row, obj_cfg["target_path"])) for row in rows]
    return rows, labels


def run_baselines(config_path: Path, objectives: list[str], variants: list[str] | None) -> dict[str, Any]:
    config = load_config(config_path)
    exp_root = Path(config["experiment_root"])
    pred_dir = exp_root / "predictions" / "baselines"
    pred_dir.mkdir(parents=True, exist_ok=True)

    all_results: dict[str, Any] = {}
    for objective in objectives:
        labels = [str(label) for label in config["objectives"][objective]["labels"]]
        train_rows, train_labels = load_split(config, objective, "train")
        test_rows, test_labels = load_split(config, objective, "test")

        obj_results: dict[str, Any] = {}

        maj_pred = majority_predict(train_labels, len(test_labels))
        obj_results["majority"] = compute_metrics(test_labels, maj_pred, labels)
        write_predictions(pred_dir / f"{objective}.majority.test.jsonl", test_rows, test_labels, maj_pred)

        regex_pred = regex_predict(objective, test_rows)
        obj_results["regex_heuristic"] = compute_metrics(test_labels, regex_pred, labels)
        write_predictions(pred_dir / f"{objective}.regex_heuristic.test.jsonl", test_rows, test_labels, regex_pred)

        obj_variants = variants if variants is not None else DEFAULT_VARIANTS[objective]
        for variant in obj_variants:
            pred, probs = tfidf_predict(train_rows, train_labels, test_rows, labels, variant)
            key = f"tfidf_{variant}"
            obj_results[key] = compute_metrics(test_labels, pred, labels, probs=probs)
            write_predictions(pred_dir / f"{objective}.{key}.test.jsonl", test_rows, test_labels, pred, probs)

        all_results[objective] = obj_results

    (exp_root / "baseline_results.json").write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    (exp_root / "baseline_results.md").write_text(render_markdown(all_results), encoding="utf-8")
    return all_results


def write_predictions(
    path: Path,
    rows: list[dict[str, Any]],
    y_true: list[str],
    y_pred: list[str],
    probs: np.ndarray | None = None,
) -> None:
    out = []
    for i, row in enumerate(rows):
        item = {
            "sample_id": row.get("sample_id"),
            "episode_id": row.get("episode_id"),
            "step_id": row.get("step_id"),
            "true_label": y_true[i],
            "pred_label": y_pred[i],
        }
        if probs is not None:
            item["probs"] = probs[i].round(8).tolist()
        out.append(item)
    write_jsonl(path, out)


def render_markdown(results: dict[str, Any]) -> str:
    lines = ["# Baseline Results", ""]
    for objective, obj_results in results.items():
        lines.extend([f"## {objective}", "", "| method | accuracy | macro-F1 | weighted-F1 | failure AUROC | ECE | Brier | AURC |", "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for method, metrics in obj_results.items():
            lines.append(
                "| {method} | {accuracy:.4f} | {macro_f1:.4f} | {weighted_f1:.4f} | {failure_auroc} | {ece:.4f} | {brier_score:.4f} | {risk_coverage_aurc:.4f} |".format(
                    method=method,
                    accuracy=metrics["accuracy"],
                    macro_f1=metrics["macro_f1"],
                    weighted_f1=metrics["weighted_f1"],
                    failure_auroc="n/a" if metrics["failure_auroc"] is None else f"{metrics['failure_auroc']:.4f}",
                    ece=metrics["ece"],
                    brier_score=metrics["brier_score"],
                    risk_coverage_aurc=metrics["risk_coverage_aurc"],
                )
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--objectives", nargs="+", default=["next_status", "tool_success", "intervention"])
    parser.add_argument("--variants", nargs="+", default=None)
    args = parser.parse_args()
    run_baselines(args.config, args.objectives, args.variants)


if __name__ == "__main__":
    main()
