#!/usr/bin/env bash
# User-invoked export and comparison after the user's own training completes.
set -euo pipefail

usage() {
    echo 'Usage: bash scripts/finish_cpu_run.sh runs/<YOUR_TRAINING_RUN>'
    echo 'Exports v2, compares v1/v2 on both test bags, and appends the table to docs/crack_model.md.'
}
if [[ "${1:-}" == '--help' || "${1:-}" == '-h' ]]; then usage; exit 0; fi
if [[ $# != 1 ]]; then usage; exit 2; fi
training_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
case "$1" in
    /*) run_dir="$1" ;;
    *) run_dir="$training_dir/$1" ;;
esac
run_dir="$(realpath -e -- "$run_dir")"
case "$run_dir" in
    */assistant_stopped/*) echo 'Use your own completed training run.' >&2; exit 2 ;;
esac
[[ -f "$run_dir/best.pt" ]] || { echo 'best.pt is missing.' >&2; exit 2; }
if [[ ! -f "$run_dir/train.log" ]] || ! grep -Fq 'Finished. Best val Dice' "$run_dir/train.log"; then
    echo 'Training has not finished. Wait for the training command to complete.' >&2
    exit 2
fi
for path in "$run_dir/crack_unet16_v2.onnx" "$run_dir/crack_unet16_v2.json" "$run_dir/comparison_v1_v2"; do
    [[ ! -e "$path" ]] || { echo "Preserving existing output: $path" >&2; exit 2; }
done
cd "$training_dir"
unset PYTHONPATH
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$training_dir/runs/cpu_setup/matplotlib}"
mkdir -p "$MPLCONFIGDIR"

"$training_dir/.venv/bin/python" -u scripts/compare_robot_models.py --check-inputs
"$training_dir/.venv/bin/python" -u scripts/export_onnx.py \
    --checkpoint "$run_dir/best.pt" --name crack_unet16_v2
"$training_dir/.venv/bin/python" -u scripts/compare_robot_models.py \
    --v1 models/crack_unet16_v1.pt --v2 "$run_dir/best.pt" --device cpu \
    --out "$run_dir/comparison_v1_v2" --docs ../docs/crack_model.md
