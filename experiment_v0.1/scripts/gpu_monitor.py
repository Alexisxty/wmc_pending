#!/usr/bin/env python3
"""Periodic GPU/process monitor for Slurm LLaMA-Factory jobs.

The script prefers non-invasive telemetry:
1. nvidia-smi, when visible in the job environment.
2. NVML through pynvml/nvidia-ml-py, when installed.
3. Process-level liveness as a fallback.

It intentionally does not import torch by default because a separate monitor
process can create CUDA contexts and consume device memory.
"""

import argparse
import datetime as dt
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


STOP = False


def _request_stop(_signum: int, _frame: object) -> None:
    global STOP
    STOP = True


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds")


def _run(command: List[str], timeout: int = 8) -> Tuple[int, str, str]:
    try:
        proc = subprocess.run(
            command,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except Exception as exc:  # pragma: no cover - defensive telemetry path
        return 127, "", f"{type(exc).__name__}: {exc}"


def _candidate_nvidia_smi_paths() -> List[str]:
    candidates = [shutil.which("nvidia-smi")]
    candidates.extend(
        [
            "/usr/bin/nvidia-smi",
            "/usr/local/cuda/bin/nvidia-smi",
            "/usr/local/nvidia/bin/nvidia-smi",
        ]
    )
    seen: Set[str] = set()
    result: List[str] = []
    for item in candidates:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


def collect_nvidia_smi() -> Dict[str, Any]:
    query = "index,name,utilization.gpu,memory.used,memory.total,power.draw"
    for path in _candidate_nvidia_smi_paths():
        code, stdout, stderr = _run(
            [
                path,
                f"--query-gpu={query}",
                "--format=csv,noheader,nounits",
            ]
        )
        if code != 0:
            continue
        gpus: List[Dict[str, Any]] = []
        for line in stdout.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) < 6:
                continue
            index, name, util, mem_used, mem_total, power = parts[:6]
            gpus.append(
                {
                    "index": _to_int(index),
                    "name": name,
                    "utilization_gpu_pct": _to_float(util),
                    "memory_used_mib": _to_float(mem_used),
                    "memory_total_mib": _to_float(mem_total),
                    "power_w": _to_float(power),
                }
            )
        return {"available": True, "source": path, "gpus": gpus}
    return {"available": False, "source": "nvidia-smi", "error": "not_available"}


def collect_nvml() -> Dict[str, Any]:
    try:
        import pynvml  # type: ignore
    except Exception as exc:
        return {"available": False, "source": "pynvml", "error": f"{type(exc).__name__}: {exc}"}

    try:
        pynvml.nvmlInit()
        count = pynvml.nvmlDeviceGetCount()
        gpus: List[Dict[str, Any]] = []
        for index in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            try:
                power_w = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
            except Exception:
                power_w = None
            gpus.append(
                {
                    "index": index,
                    "name": name,
                    "utilization_gpu_pct": float(util.gpu),
                    "memory_used_mib": round(mem.used / 1024 / 1024, 1),
                    "memory_total_mib": round(mem.total / 1024 / 1024, 1),
                    "power_w": power_w,
                }
            )
        return {"available": True, "source": "pynvml", "gpus": gpus}
    except Exception as exc:
        return {"available": False, "source": "pynvml", "error": f"{type(exc).__name__}: {exc}"}
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def collect_processes(tag: Optional[str]) -> Dict[str, Any]:
    code, stdout, stderr = _run(["ps", "-eo", "pid,ppid,pcpu,pmem,etime,cmd", "--no-headers"])
    if code != 0:
        return {"available": False, "error": stderr or f"ps_exit_{code}", "processes": []}

    keywords = ("llamafactory", "torchrun", "launcher.py", "deepspeed")
    rows: List[Dict[str, Any]] = []
    for line in stdout.splitlines():
        if not any(keyword in line for keyword in keywords):
            continue
        if tag and tag not in line and "torchrun" not in line and "launcher.py" not in line:
            continue
        parts = line.split(None, 5)
        if len(parts) != 6:
            continue
        pid, ppid, pcpu, pmem, etime, cmd = parts
        rows.append(
            {
                "pid": _to_int(pid),
                "ppid": _to_int(ppid),
                "cpu_pct": _to_float(pcpu),
                "mem_pct": _to_float(pmem),
                "elapsed": etime,
                "cmd": cmd[:240],
            }
        )
    rows.sort(key=lambda item: (-(item.get("cpu_pct") or 0), item.get("pid") or 0))
    return {"available": True, "count": len(rows), "processes": rows[:32]}


def _to_int(value: str) -> Optional[int]:
    try:
        return int(value)
    except Exception:
        return None


def _to_float(value: str) -> Optional[float]:
    try:
        return float(value)
    except Exception:
        return None


def build_sample(args: argparse.Namespace) -> Dict[str, Any]:
    nvidia_smi = collect_nvidia_smi()
    nvml = collect_nvml() if not nvidia_smi.get("available") else {"available": False, "source": "pynvml", "skipped": True}
    processes = collect_processes(args.tag)
    return {
        "at": _now_iso(),
        "tag": args.tag,
        "host": socket.gethostname(),
        "slurm": {
            "job_id": os.environ.get("SLURM_JOB_ID"),
            "job_name": os.environ.get("SLURM_JOB_NAME"),
            "node_list": os.environ.get("SLURM_JOB_NODELIST"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "nvidia_smi": nvidia_smi,
        "nvml": nvml,
        "processes": processes,
    }


def format_brief(sample: Dict[str, Any]) -> str:
    gpu_source = sample["nvidia_smi"] if sample["nvidia_smi"].get("available") else sample["nvml"]
    if gpu_source.get("available"):
        chunks = []
        for gpu in gpu_source.get("gpus", [])[:8]:
            chunks.append(
                "gpu{idx}:util={util}% mem={used}/{total}MiB power={power}W".format(
                    idx=gpu.get("index"),
                    util=gpu.get("utilization_gpu_pct"),
                    used=gpu.get("memory_used_mib"),
                    total=gpu.get("memory_total_mib"),
                    power=gpu.get("power_w"),
                )
            )
        gpu_text = "; ".join(chunks)
    else:
        proc = sample["processes"]
        top_cpu = [p.get("cpu_pct") for p in proc.get("processes", [])[:8]]
        gpu_text = f"gpu_telemetry=unavailable process_count={proc.get('count')} top_rank_cpu={top_cpu}"
    return f"[gpu_monitor] {sample['at']} host={sample['host']} tag={sample['tag']} {gpu_text}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-file", required=True, help="JSONL output path.")
    parser.add_argument("--interval", type=float, default=60.0, help="Seconds between samples.")
    parser.add_argument("--tag", default=None, help="Config/job tag used for process filtering.")
    parser.add_argument("--stdout", action="store_true", help="Also print a one-line summary to stdout.")
    parser.add_argument("--once", action="store_true", help="Collect one sample and exit.")
    args = parser.parse_args()

    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGINT, _request_stop)

    log_path = Path(args.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with log_path.open("a", encoding="utf-8") as handle:
        while not STOP:
            sample = build_sample(args)
            handle.write(json.dumps(sample, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            if args.stdout:
                print(format_brief(sample), flush=True)
            if args.once:
                break
            time.sleep(max(args.interval, 1.0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
