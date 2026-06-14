from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from exp_model_selection.data import load_config, read_jsonl, source_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    data_root = Path(config["data_root"])
    errors: list[str] = []
    counts: dict[str, int] = {}

    label_map = data_root / "configs" / "label_map_v04.json"
    if not label_map.exists():
        errors.append(f"missing label map: {label_map}")
    else:
        json.loads(label_map.read_text(encoding="utf-8"))

    forbidden_terms = [
        "raw_events",
        "request_body",
        "response_body",
        "headers",
        "system_prompt",
        "authorization",
        "prompt_cache_key",
        "session_id",
        "Bearer ",
    ]
    forbidden_patterns = {
        "openai_api_key": re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"),
        "absolute_user_path": re.compile(r"(?:/Users/[A-Za-z0-9_.-]+|C:\\Users\\[A-Za-z0-9_.-]+)"),
        "private_key": re.compile(r"(?:BEGIN [A-Z ]*PRIVATE KEY|id_rsa|IdentityFile)", re.IGNORECASE),
        "ssh_user_host": re.compile(r"\bssh\s+\S+@(?:\d{1,3}\.){3}\d{1,3}\b", re.IGNORECASE),
    }
    for split in config["splits"]:
        for objective, obj_cfg in config["objectives"].items():
            path = source_path(data_root, split, obj_cfg["source_file"])
            if not path.exists():
                errors.append(f"missing data file: {path}")
                continue
            rows = read_jsonl(path)
            counts[f"{split}:{objective}"] = len(rows)
            if not rows:
                errors.append(f"empty data file: {path}")
            sample_text = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows[:500])
            for term in forbidden_terms:
                if term in sample_text:
                    errors.append(f"forbidden term {term!r} seen in sample of {path}")
            for name, pattern in forbidden_patterns.items():
                if pattern.search(sample_text):
                    errors.append(f"forbidden pattern {name!r} seen in sample of {path}")

    report = {"ok": not errors, "counts": counts, "errors": errors}
    out_path = ROOT / "logs" / "input_validation_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
