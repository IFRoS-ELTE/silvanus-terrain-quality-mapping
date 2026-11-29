#!/usr/bin/env bash
# Training starts only when Aritra explicitly runs this launcher.
set -euo pipefail

training_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$training_dir"
unset PYTHONPATH
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$training_dir/runs/vgg16_setup/matplotlib}"
mkdir -p "$MPLCONFIGDIR"

exec "$training_dir/.venv/bin/python" -u scripts/train.py \
    --config configs/finetune_vgg16_cpu.yaml "$@"
