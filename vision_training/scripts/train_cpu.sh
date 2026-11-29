#!/usr/bin/env bash
# Start the CPU fine-tune using the project environment and bounded threading.
set -euo pipefail

training_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$training_dir"

# Keep ROS overlays and unrelated Python packages out of this environment.
unset PYTHONPATH
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$training_dir/runs/cpu_setup/matplotlib}"
mkdir -p "$MPLCONFIGDIR"

exec "$training_dir/.venv/bin/python" -u scripts/train.py \
    --config configs/finetune_robot_cpu.yaml "$@"
