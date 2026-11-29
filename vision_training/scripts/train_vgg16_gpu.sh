#!/usr/bin/env bash
# Start training only after the explicit GPU readiness check passes.
set -euo pipefail
training_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$training_dir"
unset PYTHONPATH
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$training_dir/runs/vgg16_gpu_setup/matplotlib}"
mkdir -p "$MPLCONFIGDIR"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    printf '%s\n' 'Usage: bash scripts/train_vgg16_gpu.sh [--check-only | dotted training overrides]'
    printf '%s\n' '--check-only verifies GPU readiness and never starts training.'
    exit 0
fi
"$training_dir/.venv/bin/python" -u scripts/check_vgg16_gpu.py
if [[ "${1:-}" == "--check-only" ]]; then
    exit 0
fi
exec "$training_dir/.venv/bin/python" -u scripts/train.py \
    --config configs/finetune_vgg16_gpu.yaml "$@"
