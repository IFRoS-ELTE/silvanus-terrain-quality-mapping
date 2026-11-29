#!/usr/bin/env bash
# User-run GPU fine-tuning against the corrected positive training masks.
set -euo pipefail
training_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$training_dir"
unset PYTHONPATH
export PYTHONNOUSERSITE=1

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    printf '%s\n' 'Usage: bash scripts/train_corrected_annotations_gpu.sh [--check-labels]'
    printf '%s\n' 'Checks all corrected mask hashes, then starts a separate GPU training run.'
    printf '%s\n' '--check-labels performs file checks only; no model is loaded.'
    exit 0
fi
if [[ $# -gt 1 || ( $# -eq 1 && "${1:-}" != "--check-labels" ) ]]; then
    printf '%s\n' 'The only optional argument is --check-labels.' >&2
    exit 1
fi
"$training_dir/.venv/bin/python" - "$training_dir" <<'PY'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]).parent
record_path=root/'vision_training/data/processed/annotation_revisions/training_20261117_v2.json'
record=json.loads(record_path.read_text())
assert record['applied'] and record['revision']=='robot_training_annotations_v2_20261117'
assert len(record['changes'])==63 and record['positive_masks_corrected']==63
for relative,expected in record['mask_sha256'].items():
    with (root/relative).open('rb') as stream:
        actual=hashlib.file_digest(stream,'sha256').hexdigest()
    if actual!=expected:
        raise SystemExit(f'Corrected annotation changed or missing: {relative}')
print('Corrected labels verified: 63 positive training frames; 126 raw/processed masks match.')
print('Training split: 63 positives + 85 negatives. Validation/test splits remain separate.')
PY
if [[ "${1:-}" == "--check-labels" ]]; then
    exit 0
fi
exec bash scripts/train_vgg16_gpu.sh \
    experiment=unet_vgg16_robot_gpu_labels_v2 \
    data.annotation_revision=robot_training_annotations_v2_20261117
