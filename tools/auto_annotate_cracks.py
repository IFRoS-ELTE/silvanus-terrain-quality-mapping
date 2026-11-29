#!/usr/bin/env python3
"""Make editable CVAT crack-mask drafts with the released ONNX model.

Requires numpy, Pillow, and onnxruntime, but no ROS or PyTorch. Outputs
stay outside the training dataset until the labels have been reviewed.
Optional connected-component refinement also requires OpenCV.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "vision_training" / "deploy"))
from crack_onnx import CrackSegmenter  # noqa: E402


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def encode_mask(mask):
    """CVAT uses alternating background/foreground runs in row-major order."""
    y, x = np.nonzero(mask)
    left, top = int(x.min()), int(y.min())
    right, bottom = int(x.max()) + 1, int(y.max()) + 1
    flat = mask[top:bottom, left:right].ravel()
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    runs = np.diff(np.r_[0, changes, flat.size]).tolist()
    if flat[0]:
        runs.insert(0, 0)
    # Verify pixel identity before writing an annotation to be edited elsewhere.
    decoded = np.repeat(np.arange(len(runs)) % 2 != 0, runs)
    if not np.array_equal(decoded, flat):
        raise ValueError("CVAT mask RLE failed its pixel round-trip")
    return {
        "rle": ", ".join(map(str, runs)),
        "left": str(left), "top": str(top),
        "width": str(right - left), "height": str(bottom - top),
    }


def refine_mask(probability, ground, threshold, low_threshold=None, min_pixels=0):
    """Keep low-threshold regions only when they contain a high-confidence seed.

    This is an annotation aid, not a change to the released model's inference
    threshold. Thin disconnected regions below min_pixels are discarded.
    """
    candidate = (probability >= (low_threshold if low_threshold is not None else threshold)) & ground
    if low_threshold is None and min_pixels == 0:
        return candidate
    import cv2

    n, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, dtype=bool)
    seeds = np.unique(labels[(probability >= threshold) & ground])
    keep[seeds] = True
    keep[0] = False
    keep &= stats[:, cv2.CC_STAT_AREA] >= min_pixels
    return keep[labels]


def vegetation_exclusion_mask(rgb, min_area=32, margin_px=1):
    """Optional annotation aid for coloured leaves on nearly grey asphalt.

    This rule is specific to the inspected outdoor images. It is not applied
    by default and must not be used on arbitrary coloured ground materials.
    """
    import cv2

    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    coloured = (((r - g >= 8) & (g - b >= 8))
                | ((g - r >= 8) & (g - b >= 8)))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(coloured.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    excluded = keep[labels].astype(np.uint8)
    if margin_px:
        excluded = cv2.dilate(excluded, np.ones((2 * margin_px + 1, 2 * margin_px + 1), np.uint8))
    return excluded > 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--meta", type=Path, help="default: JSON beside the model")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--ground-mask", type=Path, default=(
        REPO / "src/crack_detection/models/robot_mask_color.png"))
    parser.add_argument("--threshold", type=float, help="default: released metadata")
    parser.add_argument("--low-threshold", type=float,
                        help="grow seeded crack regions down to this probability")
    parser.add_argument("--min-component-pixels", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--limit", type=int, help="process the first N images for a pilot")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.threshold is not None and not 0 < args.threshold < 1:
        parser.error("--threshold must be between 0 and 1")
    if args.min_component_pixels < 0:
        parser.error("--min-component-pixels must be nonnegative")
    meta = args.meta or args.model.with_suffix(".json")
    for path in (args.model, meta, args.ground_mask):
        if not path.is_file():
            parser.error(f"missing file: {path}")
    paths = sorted(p for p in args.images.iterdir()
                   if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
                   and not p.stem.endswith("_mask"))
    if args.limit:
        paths = paths[:args.limit]
    if not paths:
        parser.error("no input images")
    if len({p.stem for p in paths}) != len(paths):
        parser.error("input filenames must have unique stems")
    if args.out.exists():
        parser.error("output already exists; choose a new directory to preserve any edits")

    segmenter = CrackSegmenter(args.model, meta_path=meta,
                               threshold=args.threshold, num_threads=args.threads)
    if args.low_threshold is not None and not 0 < args.low_threshold < segmenter.threshold:
        parser.error("--low-threshold must be between zero and the model threshold")
    with Image.open(args.ground_mask) as im:
        ground = np.array(im.convert("L")) > 127
    # Reject mismatched dimensions rather than silently altering camera geometry.
    for path in paths:
        with Image.open(path) as im:
            if im.size != (ground.shape[1], ground.shape[0]):
                parser.error(f"image and colour ground mask dimensions differ: {path}")

    args.out.mkdir(parents=True)
    masks_dir = args.out / "masks"
    overlays_dir = args.out / "overlays"
    masks_dir.mkdir()
    overlays_dir.mkdir()
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    task = ET.SubElement(ET.SubElement(root, "meta"), "task")
    for key, value in (("id", "0"), ("name", args.out.name),
                       ("size", str(len(paths))), ("mode", "annotation"),
                       ("start_frame", "0"), ("stop_frame", str(len(paths) - 1)),
                       ("flipped", "False")):
        ET.SubElement(task, key).text = value
    label = ET.SubElement(ET.SubElement(task, "labels"), "label")
    ET.SubElement(label, "name").text = "crack"
    ET.SubElement(label, "color").text = "#ff0000"
    ET.SubElement(label, "type").text = "mask"
    ET.SubElement(label, "attributes")

    width, height, columns = 320, 240, min(5, len(paths))
    sheet = Image.new("RGB", (columns * width,
                      math.ceil(len(paths) / columns) * (height + 28)), "white")
    draw = ImageDraw.Draw(sheet)
    rows = []
    for i, path in enumerate(paths):
        with Image.open(path) as im:
            rgb = np.array(im.convert("RGB"))
        probability, binary = segmenter.predict(rgb, ground_mask=ground)
        mask = refine_mask(probability, ground, segmenter.threshold,
                           args.low_threshold, args.min_component_pixels)
        mask_path = masks_dir / f"{path.stem}_mask.png"
        Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
        overlay = rgb.copy()
        overlay[mask] = (0.35 * overlay[mask]
                         + 0.65 * np.array([255, 0, 0])).astype(np.uint8)
        overlay_image = Image.fromarray(overlay)
        overlay_image.save(overlays_dir / f"{path.stem}_overlay.jpg", quality=95)
        x, y = (i % columns) * width, (i // columns) * (height + 28)
        sheet.paste(overlay_image.resize((width, height)), (x, y))
        draw.text((x + 4, y + height + 5), f"{i + 1:02d}  {path.stem.rsplit('_', 1)[-1]}",
                  fill="black")
        image = ET.SubElement(root, "image", id=str(i), name=path.name,
                              width=str(rgb.shape[1]), height=str(rgb.shape[0]))
        if mask.any():
            ET.SubElement(image, "mask", label="crack", source="auto",
                          occluded="0", z_order="0", **encode_mask(mask))
        rows.append({"image": path.name, "crack_pixels": int(mask.sum()),
                     "threshold": segmenter.threshold, "review_status": "unreviewed",
                     "added_pixels": int((mask & (binary == 0)).sum()),
                     "removed_pixels": int((~mask & (binary > 0)).sum()),
                     "image_sha256": sha256(path), "mask_sha256": sha256(mask_path)})
        print(f"{i + 1}/{len(paths)} {path.name}: {int(mask.sum())} draft pixels", flush=True)

    ET.indent(root)
    xml_path = args.out / "annotations.xml"
    ET.ElementTree(root).write(xml_path, encoding="utf-8", xml_declaration=True)
    with ZipFile(args.out / "cvat_auto_annotations.zip", "x", ZIP_DEFLATED) as archive:
        archive.write(xml_path, arcname="annotations.xml")
    with ZipFile(args.out / "draft_masks.zip", "x", ZIP_DEFLATED) as archive:
        for path in sorted(masks_dir.glob("*.png")):
            archive.write(path, arcname=path.name)
    sheet.save(args.out / "preview.jpg", quality=93)
    with (args.out / "review.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    provenance = {
        "status": "unreviewed_model_predictions",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "images_dir": str(args.images.resolve()), "num_images": len(paths),
        "model": str(args.model.resolve()), "model_sha256": sha256(args.model),
        "metadata": str(meta.resolve()), "metadata_sha256": sha256(meta),
        "threshold": segmenter.threshold,
        "low_threshold": args.low_threshold,
        "min_component_pixels": args.min_component_pixels,
        "ground_mask": str(args.ground_mask.resolve()),
        "ground_mask_sha256": sha256(args.ground_mask),
        "postprocessing": {
            "colour_robot_mask": True,
            "seeded_region_growth": args.low_threshold is not None,
            "min_component_pixels": args.min_component_pixels,
            "straight_line_filter": False, "height_step_filter": False,
        },
        "intended_use": "review before accepting as training labels; not test ground truth",
        "images": rows,
    }
    (args.out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (args.out / "README.md").write_text(
        "# Automatically generated crack annotation drafts\n\n"
        f"{len(paths)} frames, v1 ONNX threshold {segmenter.threshold:g}, colour robot mask applied.\n"
        f"Low threshold: {args.low_threshold}; minimum component: {args.min_component_pixels} pixels.\n"
        "Red overlays show predictions, not verified ground truth.\n\n"
        "## Import into CVAT\n\n"
        "1. Use the task containing these exact original image filenames, with a label named crack.\n"
        "2. Export any existing manual work before importing: CVAT's import can replace annotations.\n"
        "3. Task Actions > Upload annotations > CVAT 1.1.\n"
        "4. Select cvat_auto_annotations.zip (annotations.xml is also accepted).\n"
        "5. Open the job, correct missing/false crack pixels, and save.\n"
        "6. Export the corrected segmentation masks for conversion to the training layout.\n\n"
        "The masks/ folder contains full-size 0/255 draft PNGs named <image>_mask.png.\n"
        "No draft has been added to data/raw/robot/. Do not use these predictions as test labels.\n"
        "review.csv and provenance.json record their unreviewed status and exact model/settings.\n"
        "Inspect every training draft before accepting it; the teacher can miss cracks or mark shadows.\n"
        "Official import documentation: https://docs.cvat.ai/docs/dataset_management/import-datasets/\n"
    )
    print(f"Saved {len(rows)} unreviewed drafts to {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
