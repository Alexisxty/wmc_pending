from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from exp_model_selection.data import get_path, load_config, normalize_label, read_jsonl, source_path
from exp_model_selection.metrics import compute_metrics


def load_prediction_rows(path: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    for i, row in enumerate(rows, start=1):
        if "sample_id" not in row or "pred_label" not in row:
            raise ValueError(f"{path}:{i} must contain sample_id and pred_label")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--objective", required=True, choices=["next_status", "tool_success", "intervention"])
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    obj_cfg = config["objectives"][args.objective]
    labels = [str(label) for label in obj_cfg["labels"]]
    truth_rows = read_jsonl(source_path(Path(config["data_root"]), args.split, obj_cfg["source_file"]))
    truth = {row["sample_id"]: normalize_label(get_path(row, obj_cfg["target_path"])) for row in truth_rows}

    y_true: list[str] = []
    y_pred: list[str] = []
    probs: list[list[float]] = []
    for row in load_prediction_rows(args.predictions):
        sample_id = row["sample_id"]
        if sample_id not in truth:
            raise ValueError(f"prediction sample_id not found in {args.split}: {sample_id}")
        pred = str(row["pred_label"])
        if pred not in labels:
            raise ValueError(f"invalid prediction label {pred!r}; allowed={labels}")
        y_true.append(truth[sample_id])
        y_pred.append(pred)
        if "probs" in row:
            if len(row["probs"]) != len(labels):
                raise ValueError(f"probs length mismatch for sample_id={sample_id}")
            probs.append([float(x) for x in row["probs"]])

    prob_array = np.array(probs, dtype=np.float64) if probs and len(probs) == len(y_true) else None
    result = compute_metrics(y_true, y_pred, labels, probs=prob_array)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
