from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def check_json(path: Path, errors: list[str]) -> None:
    try:
        json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        errors.append(f"{path}: {exc}")


def check_yaml(path: Path, errors: list[str]) -> None:
    try:
        yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"{path}: {exc}")


def check_jsonl(path: Path, errors: list[str]) -> None:
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                json.loads(line)
            except Exception as exc:
                errors.append(f"{path}:{line_no}: {exc}")
                return


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root
    errors: list[str] = []

    for path in root.rglob("*.json"):
        if "/logs/" in path.as_posix():
            continue
        check_json(path, errors)
    for path in root.rglob("*.yaml"):
        check_yaml(path, errors)
    for path in (root / "predictions").rglob("*.jsonl"):
        check_jsonl(path, errors)

    required = [
        root / "baseline_results.md",
        root / "baseline_results.json",
        root / "sft_results.md",
        root / "calibration_results.md",
        root / "ablation_results.md",
        root / "llamafactory_data" / "dataset_info.json",
    ]
    for path in required:
        if not path.exists():
            errors.append(f"missing required file: {path}")

    if errors:
        print("\n".join(errors))
        raise SystemExit(1)
    print("experiment_repo_ok=true")


if __name__ == "__main__":
    main()

