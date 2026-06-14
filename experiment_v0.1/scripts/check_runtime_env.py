from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path


def module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def main() -> None:
    report: dict[str, object] = {
        "python": sys.executable,
        "cwd": os.getcwd(),
        "pythonpath": os.environ.get("PYTHONPATH", ""),
        "modules": {},
        "torch": {},
    }
    modules = ["torch", "transformers", "datasets", "sklearn", "peft", "trl", "accelerate", "llamafactory"]
    report["modules"] = {name: module_available(name) for name in modules}
    if module_available("torch"):
        import torch

        report["torch"] = {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_count": torch.cuda.device_count(),
            "cuda_devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            if torch.cuda.is_available()
            else [],
        }
    out = Path(__file__).resolve().parents[1] / "logs" / "runtime_env_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
