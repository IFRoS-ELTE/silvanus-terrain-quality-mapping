"""Check a checkpoint for false alarms on the held-out crack-free corridor.

Keeps the saved threshold, fixed ROI, and existing sampled FP/metre protocol.
Saves binary predictions and camera/prediction review images in a new folder.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import torch
import yaml

from compare_robot_models import prepare_bag
from crackseg.inference import load_checkpoint, predict_image
from crackseg.robot_evaluation import false_components
from crackseg.utils import resolve_path


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output already exists; choose a new folder")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; CPU fallback is disabled")
    torch.set_num_threads(4)
    bag = "corridor_groundtruth_1447"
    root = resolve_path("data/raw/robot")
    if yaml.safe_load((root / "splits.yaml").read_text()).get(bag) != "test":
        parser.error("Corridor bag is not assigned to the held-out test split")
    roi_path = resolve_path("../src/crack_detection/models/robot_mask_color.png")
    roi = np.asarray(Image.open(roi_path).convert("L")) > 0
    # Use precisely the established component and odometry-window protocol.
    args.cadence_hz = 1.0
    args.frame_window_s = 1.0
    args.min_window_distance_m = 0.01
    frames, reference_info = prepare_bag(root, bag, roi, args)
    if not frames or any((row["target"] & roi).any() for row in frames):
        parser.error("This negative-only test requires nonempty data with no positive references")
    checkpoint_hash = sha256(args.checkpoint)
    device = torch.device(args.device)
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    threshold = float(checkpoint["threshold"])
    args.out.mkdir(parents=True)
    for directory in ("masks", "overlays", "review"):
        (args.out / directory).mkdir()
    rows, thumbnails = [], []
    for index, row in enumerate(frames):
        with Image.open(row["image"]) as image:
            rgb = np.asarray(image.convert("RGB"))
        probability = predict_image(model, rgb, device)
        if not np.isfinite(probability).all():
            raise ValueError("Non-finite prediction probabilities")
        prediction = (probability >= threshold) & roi
        false = false_components(prediction, row["target"], roi, 150, 2.0)
        labels, components = ndimage.label(prediction, np.ones((3, 3), dtype=bool))
        sizes = np.bincount(labels.ravel())[1:]
        pixels = int(prediction.sum())
        Image.fromarray(prediction.astype(np.uint8) * 255).save(args.out / "masks" / row["image"].name)
        overlay = rgb.copy()
        overlay[~roi] = (overlay[~roi] * 0.35).astype(np.uint8)
        overlay[prediction] = (255, 0, 0)
        height, width = rgb.shape[:2]
        canvas = Image.new("RGB", (2 * width, height + 48), (19, 25, 33))
        canvas.paste(Image.fromarray(rgb), (0, 0))
        canvas.paste(Image.fromarray(overlay), (width, 0))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, height + 8), f"Original | {row['time']:.2f} s", fill="white")
        draw.text((width + 12, height + 8),
                  f"Prediction | pixels {pixels} | FP components >=150 px: {false} | threshold {threshold:.2f}",
                  fill="white")
        canvas.save(args.out / "overlays" / f"{row['image'].stem}.jpg", quality=93)
        thumbnails.append(canvas.resize((640, 264), Image.Resampling.LANCZOS))
        rows.append({"image": row["image"].name, "t_rel_s": row["time"],
                     "predicted_crack_pixels": pixels, "components_any_size": int(components),
                     "largest_component_pixels": int(sizes.max()) if len(sizes) else 0,
                     "fp_components_ge_150px": int(false),
                     "distance_eligible": row["distance_eligible"],
                     "window_distance_m": row["distance_m"]})
        print(f"{index+1}/{len(frames)}: {row['time']:.2f}s; predicted pixels={pixels}; FP components={false}",
              flush=True)
    for start in range(0, len(thumbnails), 10):
        selected = thumbnails[start:start + 10]
        sheet = Image.new("RGB", (1280, ((len(selected) + 1) // 2) * 264), (19, 25, 33))
        for index, thumb in enumerate(selected):
            sheet.paste(thumb, ((index % 2) * 640, (index // 2) * 264))
        sheet.save(args.out / "review" / f"{start//10+1:02d}.jpg", quality=92)
    if sha256(args.checkpoint) != checkpoint_hash:
        raise RuntimeError("Checkpoint changed during inference")
    false_observations = sum(r["fp_components_ge_150px"] for r in rows if r["distance_eligible"])
    distance = reference_info["evaluated_distance_m"]
    metrics = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "bag": bag,
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": checkpoint_hash,
        "checkpoint_epoch": checkpoint.get("epoch"), "threshold_from_checkpoint": threshold,
        "roi_sha256": sha256(roi_path), "reference_info": reference_info,
        "frames": len(rows), "frames_with_any_predicted_crack_pixel": sum(r["predicted_crack_pixels"] > 0 for r in rows),
        "frames_with_fp_component_ge_150px": sum(r["fp_components_ge_150px"] > 0 for r in rows),
        "total_predicted_crack_pixels": sum(r["predicted_crack_pixels"] for r in rows),
        "total_roi_pixels": int(roi.sum()) * len(rows),
        "fp_components_all_frames": sum(r["fp_components_ge_150px"] for r in rows),
        "moving_window_fp_observations": false_observations,
        "evaluated_distance_m": distance, "fp_observations_per_m": false_observations / distance if distance else None,
        "min_component_pixels": 150, "device": str(device), "precision": "float32; no autocast",
        "ground_truth_positive_pixels": 0, "dice": None, "iou": None,
        "interpretation": "Observed false alarms on provisional AI-reviewed negative reference frames. "
                          "This is not a guarantee on all tiles, lighting or grout. The sample includes floor objects. "
                          "FP/m counts component observations in moving sampled windows, not unique physical hazards.",
        "training_started": False,
    }
    with (args.out / "per_image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (args.out / "README.md").write_text(
        "# Held-out indoor tile/grout false-alarm test\n\n"
        f"Checkpoint epoch {metrics['checkpoint_epoch']}; saved threshold {threshold:.2f}, fixed robot ROI.\n"
        f"Frames with any predicted crack pixel: {metrics['frames_with_any_predicted_crack_pixel']}/{len(rows)}.\n"
        f"Frames with a false component of at least 150 pixels: {metrics['frames_with_fp_component_ge_150px']}/{len(rows)}.\n"
        f"Predicted crack pixels: {metrics['total_predicted_crack_pixels']}.\n"
        f"Moving-window FP observations/metre: {metrics['fp_observations_per_m']:.4f}.\n\n"
        "Original camera is on the left, predictions are red on the right. All reference masks are empty.\n"
        "Dice/IoU are N/A for this negative-only bag. Results are specific to these sampled images, "
        "threshold and ROI; they do not prove perfect grout rejection on every floor.\n"
    )
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
