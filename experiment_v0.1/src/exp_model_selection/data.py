from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def get_path(obj: dict[str, Any], dotted: str) -> Any:
    cur: Any = obj
    for key in dotted.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def normalize_label(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "unknown"
    return str(value)


def build_text(sample: dict[str, Any], variant: str) -> str:
    inp = sample.get("input") or {}
    task = str(inp.get("task") or "").strip()
    trajectory = str(inp.get("recent_trajectory") or "").strip()
    candidate_action = str(inp.get("candidate_action") or "").strip()
    latest_observation = str(inp.get("latest_observation") or "").strip()

    if variant == "command_only":
        return candidate_action
    if variant == "task_command":
        return f"Task:\n{task}\n\nCandidate action:\n{candidate_action}".strip()
    if variant == "prefix_k4_command":
        prefix = _last_k_lines(trajectory, 4)
        return f"Task:\n{task}\n\nRecent trajectory:\n{prefix}\n\nCandidate action:\n{candidate_action}".strip()
    if variant == "prefix_k8_command":
        prefix = _last_k_lines(trajectory, 8)
        return f"Task:\n{task}\n\nRecent trajectory:\n{prefix}\n\nCandidate action:\n{candidate_action}".strip()
    if variant == "status_only":
        return latest_observation
    if variant == "prefix_k8":
        prefix = _last_k_lines(trajectory, 8)
        return f"Task:\n{task}\n\nRecent trajectory:\n{prefix}\n\nLatest observation:\n{latest_observation}".strip()
    raise ValueError(f"Unknown variant: {variant}")


def _last_k_lines(text: str, k: int) -> str:
    lines = [line for line in text.splitlines() if line.strip()]
    return "\n".join(lines[-k:])


def source_path(data_root: Path, split: str, source_file: str) -> Path:
    return data_root / "data" / split / source_file

