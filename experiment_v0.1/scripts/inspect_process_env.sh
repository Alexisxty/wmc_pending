#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <pid> [pid ...]" >&2
  exit 2
fi

for pid in "$@"; do
  echo "--- PID ${pid} ---"
  if [[ -r "/proc/${pid}/environ" ]]; then
    tr "\000" "\n" <"/proc/${pid}/environ" | grep -E "CUDA|SLURM|NVIDIA|LOCAL_RANK|RANK|WORLD_SIZE" || true
  else
    echo "missing"
  fi
done
