#!/usr/bin/env bash
# User-run held-out comparison. --check-inputs never loads or runs models.
set -euo pipefail
training_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$training_dir"
unset PYTHONPATH
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"

if [[ $# -eq 0 || "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    printf '%s\n' 'Usage: bash scripts/compare_v1_vgg16_gpu.sh RUN_DIR [--check-inputs]'
    printf '%s\n' 'Compares original v1 with RUN_DIR/best.pt on the two held-out bags using CUDA.'
    printf '%s\n' 'Saves tables/CSVs beside the checkpoint and appends results to docs/crack_model.md.'
    printf '%s\n' '--check-inputs validates reference data and odometry without model execution.'
    exit 0
fi
run_dir="$1"
shift
if [[ ! -f "$run_dir/best.pt" || ! -f "$run_dir/train.log" ]]; then
    printf '%s\n' "Missing best.pt or train.log in: $run_dir" >&2
    exit 1
fi
if ! grep -q 'Finished. Best val Dice' "$run_dir/train.log"; then
    printf '%s\n' 'Training has not recorded completion; inspect its terminal before evaluating.' >&2
    exit 1
fi
if [[ $# -gt 1 || ( $# -eq 1 && "${1:-}" != "--check-inputs" ) ]]; then
    printf '%s\n' 'The only optional argument is --check-inputs.' >&2
    exit 1
fi
exec "$training_dir/.venv/bin/python" -u scripts/compare_robot_models.py \
    --v1 models/crack_unet16_v1.pt \
    --v2 "$run_dir/best.pt" \
    --device cuda \
    --out "$run_dir/comparison_v1_vgg16_test_ref_v2" \
    --docs ../docs/crack_model.md "$@"
