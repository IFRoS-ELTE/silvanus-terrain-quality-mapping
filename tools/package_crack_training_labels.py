#!/usr/bin/env python3
"""Package visually screened AI labels in the robot training layout.

Requires numpy, Pillow, and PyYAML. This packages training samples only;
evaluation ground truth must be assembled independently of predictions.
"""

import argparse
import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import yaml
from PIL import Image


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--bag", required=True)
    parser.add_argument("--robot-root", type=Path, required=True)
    parser.add_argument("--reviewer", required=True,
                        help="who visually screened all original/label pairs")
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    if Path(args.bag).name != args.bag or args.bag in {".", ".."}:
        parser.error("--bag must be a directory name")
    splits_file = args.robot_root / "splits.yaml"
    if not splits_file.is_file():
        parser.error("create the planned bag splits.yaml before packaging")
    splits = yaml.safe_load(splits_file.read_text()) or {}
    if splits.get(args.bag) != "train":
        parser.error("AI-assisted labels can only be packaged for an explicit training bag")
    destination = args.robot_root / args.bag
    if destination.exists() or args.archive.exists():
        parser.error("output already exists; preserving existing labels/archive")

    provenance_file = args.annotations / "provenance.json"
    provenance = json.loads(provenance_file.read_text())
    background_labels = provenance.get("status") == "ai_visual_background_labels"
    mixed_labels = provenance.get("status") == "ai_mixed_training_annotations"
    if provenance.get("status") not in {
        "unreviewed_model_predictions", "ai_visual_background_labels", "ai_mixed_training_annotations"
    }:
        parser.error("expected model-label or visually screened background/mixed provenance")
    if (background_labels or mixed_labels) and provenance.get("visual_reviewer") != args.reviewer:
        parser.error("label reviewer must match the visual review record")
    with args.index.open(newline="") as stream:
        reader = csv.DictReader(stream)
        index_fields = reader.fieldnames
        timestamps = list(reader)
    by_name = {row["file"]: row for row in timestamps}
    if len(by_name) != len(timestamps) or any(row["bag"] != args.bag for row in timestamps):
        parser.error("index has duplicate filenames or the wrong bag")
    sources = provenance["images"]
    if not sources:
        parser.error("annotation provenance contains no images")
    if {row["image"] for row in sources} != set(by_name):
        parser.error("annotations and frame index must describe the same selected images")

    pairs = []
    for row in sources:
        label_type = row.get("label_type", "ai_visual_background" if background_labels else "ai_assisted")
        if label_type not in {"ai_visual_background", "ai_assisted"}:
            parser.error("unsupported per-image label type")
        if mixed_labels and "label_type" not in row:
            parser.error("mixed annotations require an explicit label type for every image")
        if background_labels and label_type != "ai_visual_background":
            parser.error("background provenance cannot include model-generated labels")
        is_background = label_type == "ai_visual_background"
        name = row["image"]
        if Path(name).name != name:
            parser.error("annotation filenames must be basenames")
        image_path = args.images / name
        mask_path = args.annotations / "masks" / f"{Path(name).stem}_mask.png"
        if checksum(image_path) != row["image_sha256"] or checksum(mask_path) != row["mask_sha256"]:
            parser.error(f"source file changed after annotation: {name}")
        with Image.open(image_path) as im:
            size = im.size
        with Image.open(mask_path) as im:
            pixels = np.array(im)
            if im.mode != "L" or im.size != size or not set(np.unique(pixels)).issubset({0, 255}):
                parser.error(f"mask must be matching-size binary grayscale: {mask_path}")
            if is_background and pixels.any():
                parser.error(f"a background-only label must be all black: {mask_path}")
        pairs.append((image_path, mask_path, {
            "image": name, "mask": mask_path.name,
            "t_rel_s": by_name[name]["t_rel_s"], "split": "train",
            "crack_pixels": int((pixels > 0).sum()),
            "label_type": label_type,
            "model_predictions_used": not is_background,
            "visual_reviewer": args.reviewer,
            "human_verified": False, "independent_ground_truth": False,
            "image_sha256": row["image_sha256"], "mask_sha256": row["mask_sha256"],
            "added_pixels": row.get("added_pixels", 0),
            "removed_pixels": row.get("removed_pixels", 0),
            "review_note": row.get("review_note", ""),
        }))
    destination.mkdir()
    for image_path, mask_path, _ in pairs:
        shutil.copy2(image_path, destination / image_path.name)
        shutil.copy2(mask_path, destination / mask_path.name)
    with (destination / "index.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=index_fields)
        writer.writeheader()
        writer.writerows(timestamps)
    with (destination / "annotation_manifest.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0][2]))
        writer.writeheader()
        writer.writerows(pair[2] for pair in pairs)
    provenance.update({
        "status": "ai_assisted_training_labels",
        "visual_reviewer": args.reviewer,
        "visual_review_scope": (
            "all original images visually screened for absence of cracks; masks verified empty"
            if background_labels else
            "all original images screened; model-assisted positive overlays checked; background masks verified empty"
            if mixed_labels else
            "all original/overlay pairs; not a per-pixel accuracy measurement"
        ),
        "human_verified": False, "independent_ground_truth": False,
        "intended_use": "training experiments only; exclude from reported validation/test metrics",
        "bag": args.bag, "split": "train",
        "packaged_utc": datetime.now(timezone.utc).isoformat(),
        "source_annotation_provenance_sha256": checksum(provenance_file),
        "images": [pair[2] for pair in pairs],
    })
    (destination / "label_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    method = (
        "These background labels were made after the named AI reviewer inspected each original\n"
        "image and found no visible cracks. Grout, scuffs, book edges, shadows and the robot\n"
        "remain background. No crack-model predictions were used to generate these masks.\n"
        if background_labels else
        "This batch mixes model-assisted positive masks and visually screened background masks.\n"
        "Only the positive masks use crack-model predictions. Every image's label type and\n"
        "model use are recorded in annotation_manifest.csv. Thin cracks may remain imperfect.\n"
        if mixed_labels else
        "These labels were generated from model predictions and visually screened by the named\n"
        "AI reviewer. Thin cracks and borders may remain imperfect.\n"
    )
    (destination / "README.md").write_text(
        f"# {args.bag}: AI-assisted training labels\n\n"
        f"{len(pairs)} original RGB PNG images and matching binary <frame>_mask.png files.\n"
        "White (255) means crack; black (0) means background. Image coordinates are unchanged.\n"
        "The colour robot mask excludes the gripper. index.csv preserves bag timestamps.\n\n"
        + method
        + "They are not independently human-verified ground truth.\n"
        "Use only for training, not reported validation/test scores.\n"
        "annotation_manifest.csv and label_provenance.json record the exact origin and processing.\n"
    )
    args.archive.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.archive, "x", ZIP_DEFLATED) as archive:
        archive.write(splits_file, "robot/splits.yaml")
        for path in sorted(destination.iterdir()):
            archive.write(path, f"robot/{args.bag}/{path.name}")
    with ZipFile(args.archive) as archive:
        if archive.testzip() is not None:
            raise ValueError("archive integrity check failed")
    print(f"Packaged {len(pairs)} AI-assisted training image/mask pairs: {destination.resolve()}")
    positives = sum(pair[2]["crack_pixels"] > 0 for pair in pairs)
    print(f"Crack-positive frames: {positives}; background frames: {len(pairs) - positives}")
    print(f"Backup archive: {args.archive.resolve()} ({args.archive.stat().st_size / 1024**2:.1f} MiB)")


if __name__ == "__main__":
    main()
