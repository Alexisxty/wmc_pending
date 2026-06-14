from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def compute_metrics(y_true: list[str], y_pred: list[str], labels: list[str], probs: np.ndarray | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "num_examples": len(y_true),
        "label_distribution": dict(Counter(y_true)),
        "prediction_distribution": dict(Counter(y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)) if y_true else 0.0,
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)) if y_true else 0.0,
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)) if y_true else 0.0,
        "per_class_f1": {},
    }
    f1s = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0) if y_true else []
    result["per_class_f1"] = {label: float(score) for label, score in zip(labels, f1s)}

    if probs is None:
        probs = hard_prediction_probs(y_pred, labels)

    if len(y_true):
        result["brier_score"] = brier_score_multiclass(y_true, probs, labels)
        result["ece"] = expected_calibration_error(y_true, y_pred, probs)
        result["failure_auroc"] = failure_auroc(y_true, probs, labels)
        result["risk_coverage_aurc"] = risk_coverage_aurc(y_true, y_pred, probs)
    else:
        result["brier_score"] = 0.0
        result["ece"] = 0.0
        result["failure_auroc"] = None
        result["risk_coverage_aurc"] = 0.0

    return result


def hard_prediction_probs(y_pred: list[str], labels: list[str]) -> np.ndarray:
    index = {label: i for i, label in enumerate(labels)}
    probs = np.zeros((len(y_pred), len(labels)), dtype=np.float64)
    for row, pred in enumerate(y_pred):
        probs[row, index.get(pred, 0)] = 1.0
    return probs


def brier_score_multiclass(y_true: list[str], probs: np.ndarray, labels: list[str]) -> float:
    index = {label: i for i, label in enumerate(labels)}
    target = np.zeros_like(probs, dtype=np.float64)
    for row, label in enumerate(y_true):
        target[row, index[label]] = 1.0
    return float(np.mean(np.sum((probs - target) ** 2, axis=1)))


def expected_calibration_error(y_true: list[str], y_pred: list[str], probs: np.ndarray, bins: int = 15) -> float:
    if len(y_true) == 0:
        return 0.0
    conf = probs.max(axis=1)
    correct = np.array([a == b for a, b in zip(y_true, y_pred)], dtype=np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if not np.any(mask):
            continue
        ece += float(np.mean(mask) * abs(np.mean(correct[mask]) - np.mean(conf[mask])))
    return ece


def failure_auroc(y_true: list[str], probs: np.ndarray, labels: list[str]) -> float | None:
    if "success" not in labels:
        return None
    success_idx = labels.index("success")
    y_failure = np.array([label != "success" for label in y_true], dtype=np.int32)
    if len(set(y_failure.tolist())) < 2:
        return None
    failure_score = 1.0 - probs[:, success_idx]
    return float(roc_auc_score(y_failure, failure_score))


def risk_coverage_aurc(y_true: list[str], y_pred: list[str], probs: np.ndarray) -> float:
    if len(y_true) == 0:
        return 0.0
    conf = probs.max(axis=1)
    errors = np.array([a != b for a, b in zip(y_true, y_pred)], dtype=np.float64)
    order = np.argsort(-conf)
    sorted_errors = errors[order]
    cumulative_risk = np.cumsum(sorted_errors) / np.arange(1, len(sorted_errors) + 1)
    coverage_step = 1.0 / len(sorted_errors)
    return float(np.sum(cumulative_risk * coverage_step))

