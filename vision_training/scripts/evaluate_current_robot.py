"""Evaluate one current checkpoint on the fixed robot test set.

Uses the saved threshold and established ROI/component/odometry protocol.
Writes counts, exact prediction masks, provenance, and presentation figures.
No training or model comparison is performed.
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
import torch
import yaml

from compare_robot_models import prepare_bag
from crackseg.inference import load_checkpoint, predict_image
from crackseg.robot_evaluation import false_components, pixel_counts, pixel_scores
from crackseg.utils import resolve_path


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scores(counts):
    result = pixel_scores(counts)
    tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
    positive = tp + fn > 0
    result["precision"] = tp / (tp + fp) if positive and tp + fp else None
    result["recall"] = tp / (tp + fn) if positive else None
    return result


def number(value):
    return "N/A" if value is None else f"{value:.4f}"


def result_table(rows):
    text = "| Test set | Frames | Dice | IoU | Precision | Recall | FP observations/m |\n"
    text += "|---|---:|---:|---:|---:|---:|---:|\n"
    for row in rows:
        cells = [row["display_name"], str(row["frames"])]
        cells.extend(number(row[key]) for key in ("dice", "iou", "precision", "recall", "fp_per_m"))
        text += "| " + " | ".join(cells) + " |\n"
    return text


def plot_results(rows, threshold, out):
    os.environ.setdefault("MPLCONFIGDIR", str(out.resolve() / "matplotlib_cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    overall = rows[-1]
    indoor = rows[1]
    fig = plt.figure(figsize=(12, 6.5), facecolor="white")
    fig.text(0.055, 0.925, "Current crack model: held-out test results", fontsize=22,
             fontweight="bold", color="#152c45")
    fig.text(0.055, 0.865,
             f"70 annotated frames | 2 test bags | Saved threshold {threshold:.2f} | Fixed robot exclusion mask",
             fontsize=12, color="#44566a")
    ax = fig.add_axes((0.04, 0.40, 0.92, 0.36))
    ax.axis("off")
    cells = [[r["display_name"], str(r["frames"]), number(r["dice"]), number(r["iou"]),
              number(r["fp_per_m"])] for r in rows]
    table = ax.table(cellText=cells,
                     colLabels=["Test set", "Frames", "Dice", "IoU", "FP observations/m"],
                     cellLoc="center", colWidths=[0.30, 0.12, 0.16, 0.16, 0.26], bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(13)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#d7e0e8")
        if r == 0:
            cell.set_facecolor("#152c45")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#eef4f8" if r % 2 else "white")
            cell.set_text_props(color="#152c45", weight="bold" if r == 3 else "normal")
    fig.text(0.055, 0.335,
             f"Overall pixel precision: {overall['precision']:.1%}     Recall: {overall['recall']:.1%}",
             fontsize=13, color="#152c45")
    fig.text(0.055, 0.28,
             f"Indoor: {indoor['frames_with_fp_component']}/{indoor['frames']} frames with FP components ≥150 pixels; "
             f"{indoor['frames_with_any_prediction']}/{indoor['frames']} with any predicted crack pixels.",
             fontsize=12, color="#152c45")
    notes = (
        f"Test composition: {overall['positive_reference_frames']} crack-positive and "
        f"{overall['frames']-overall['positive_reference_frames']} negative frames from two held-out recordings.\n"
        "Dice/IoU: micro pixel overlap; indoor N/A because its reference masks contain no cracks.\n"
        "FP: components ≥150 pixels, no reference within 2 px; samples up to 1 Hz; moving odometry windows.\n"
        "FP/m counts repeated frame observations, not unique hazards. ROI and unobserved trajectory gaps excluded.\n"
        "References are provisional AI-assisted annotations, not independently human-validated ground truth."
    )
    fig.text(0.055, 0.055, notes, fontsize=9.5, linespacing=1.6, color="#4d5c6b")
    fig.savefig(out / "current_model_results.png", dpi=300, facecolor="white")
    fig.savefig(out / "current_model_results.pdf", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output exists; choose a new directory to preserve earlier results")
    checkpoint_path = resolve_path(args.checkpoint)
    if not checkpoint_path.is_file():
        parser.error("Checkpoint not found")
    root = resolve_path("data/raw/robot")
    names = ["garden_surfaces_1548", "corridor_groundtruth_1447"]
    splits = yaml.safe_load((root / "splits.yaml").read_text())
    if any(splits.get(name) != "test" for name in names):
        parser.error("Both bags must be assigned to the held-out test split")
    roi_path = resolve_path("../src/crack_detection/models/robot_mask_color.png")
    roi = np.asarray(Image.open(roi_path).convert("L")) > 0
    args.cadence_hz, args.frame_window_s, args.min_window_distance_m = 1.0, 1.0, 0.01
    bags = {name: prepare_bag(root, name, roi, args) for name in names}
    # Protect all evaluated inputs and checkpoint, and retain source RGB hashes.
    protected = {str(p): sha256(p) for p in [checkpoint_path, roi_path, root / "splits.yaml"]}
    for bag in names:
        for filename in ("index.csv", "odometry.csv", "label_provenance.json"):
            path = root / bag / filename
            protected[str(path)] = sha256(path)
    for frames, _ in bags.values():
        for row in frames:
            for path in (row["image"], row["mask"]):
                protected[str(path)] = sha256(path)
    if args.check_inputs:
        print(json.dumps({"model_execution": False, "frames": {k: len(v[0]) for k, v in bags.items()},
                          "protected_files": len(protected)}, indent=2))
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; CPU fallback is disabled")
    torch.set_num_threads(4)
    device = torch.device(args.device)
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    threshold = float(checkpoint["threshold"])
    args.out.mkdir(parents=True)
    (args.out / "masks").mkdir()
    summary, per_image = [], []
    aggregate = Counter()
    for bag, (frames, info) in bags.items():
        counts = Counter()
        bag_rows = []
        for row in frames:
            rgb = np.asarray(Image.open(row["image"]).convert("RGB"))
            probability = predict_image(model, rgb, device)
            if not np.isfinite(probability).all():
                raise ValueError("Non-finite prediction probabilities")
            prediction = (probability >= threshold) & roi
            pixels = pixel_counts(prediction, row["target"], roi)
            pixels["tn"] = int((~prediction & ~row["target"] & roi).sum())
            counts.update(pixels)
            false = false_components(prediction, row["target"], roi, 150, 2.0)
            labels, _ = ndimage.label(prediction, np.ones((3, 3), bool))
            areas = np.bincount(labels.ravel())[1:]
            mask_path = args.out / "masks" / row["image"].name
            Image.fromarray(prediction.astype(np.uint8) * 255).save(mask_path)
            item = {"bag": bag, "image": row["image"].name, "t_rel_s": row["time"], **pixels,
                    "reference_crack_pixels": int((row["target"] & roi).sum()),
                    "predicted_crack_pixels": int(prediction.sum()),
                    "fp_components": false, "largest_component_pixels": int(areas.max()) if len(areas) else 0,
                    "distance_eligible": row["distance_eligible"],
                    "window_start_s": row["window_start_s"], "window_end_s": row["window_end_s"],
                    "window_distance_m": row["distance_m"],
                    "prediction_mask_sha256": sha256(mask_path)}
            bag_rows.append(item)
        distance = info["evaluated_distance_m"]
        observations = sum(row["fp_components"] for row in bag_rows if row["distance_eligible"])
        summary.append({"bag": bag, "display_name": "Outdoor cracks" if bag == names[0] else "Indoor tiles",
                        "frames": len(frames), "positive_reference_frames": sum(r["reference_crack_pixels"] > 0 for r in bag_rows),
                        **dict(counts), **scores(counts), "fp_observations": observations,
                        "evaluated_distance_m": distance, "fp_per_m": observations / distance if distance else None,
                        "frames_with_any_prediction": sum(r["predicted_crack_pixels"] > 0 for r in bag_rows),
                        "frames_with_fp_component": sum(r["fp_components"] > 0 for r in bag_rows)})
        aggregate.update(counts)
        per_image.extend(bag_rows)
        print(f"Completed {bag}: {len(frames)} frames; Dice={number(summary[-1]['dice'])}", flush=True)
    distance = sum(r["evaluated_distance_m"] for r in summary)
    observations = sum(r["fp_observations"] for r in summary)
    summary.append({"bag": "overall", "display_name": "Overall", "frames": len(per_image),
                    "positive_reference_frames": sum(r["positive_reference_frames"] for r in summary),
                    **dict(aggregate), **scores(aggregate), "fp_observations": observations,
                    "evaluated_distance_m": distance, "fp_per_m": observations / distance,
                    "frames_with_any_prediction": sum(r["predicted_crack_pixels"] > 0 for r in per_image),
                    "frames_with_fp_component": sum(r["fp_components"] > 0 for r in per_image)})
    for path, digest in protected.items():
        if sha256(path) != digest:
            raise RuntimeError(f"Protected evaluation input changed: {path}")
    protocol = (
        "Saved validation-selected checkpoint threshold used unchanged. Pixel Dice/IoU/precision/recall "
        "are micro-averaged over the fixed ROI with all raw thresholded pixels, without component filtering. "
        "Positive-class pixel metrics are N/A for the negative-only indoor bag. False-positive observations "
        "are 8-connected components >=150 pixels with no reference within Euclidean distance 2 pixels. "
        "Sample cadence is up to 1 Hz. FP/m uses disjoint odometry windows capped at one second; "
        "motion <0.01 m per window and unobserved gaps are excluded. Observations are repeated frame "
        "components, not unique physical hazards. References are provisional AI-assisted, not independently "
        "human-validated; these are diagnostic results on 70 selected frames, not all frames in the videos."
    )
    report = {"created_utc": datetime.now(timezone.utc).isoformat(),
              "checkpoint": {"path": str(checkpoint_path.resolve()), "sha256": protected[str(checkpoint_path)],
                             "epoch": checkpoint.get("epoch"), "architecture": checkpoint["config"]["model"],
                             "threshold": threshold},
              "roi_sha256": protected[str(roi_path)], "reference_bags": {k: v[1] for k, v in bags.items()},
              "device": str(device), "precision": "float32; no autocast", "protocol": protocol,
              "summary": summary, "protected_input_sha256": protected,
              "protected_inputs_unchanged": True, "training_started": False, "models_evaluated": 1}
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    for filename, rows in (("summary.csv", summary), ("per_image.csv", per_image)):
        with (args.out / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    markdown = "# Current model: held-out test results\n\n" + result_table(summary)
    markdown += f"\nCheckpoint: `{checkpoint_path.parent.name}/best.pt`, epoch {checkpoint.get('epoch')}; threshold {threshold:.2f}.\n\n{protocol}\n"
    (args.out / "results.md").write_text(markdown)
    plot_results(summary, threshold, args.out)
    print(result_table(summary), flush=True)
    print(f"Saved current-model results: {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
