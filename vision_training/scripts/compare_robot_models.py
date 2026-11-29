"""User-invoked v1/v2 comparison on the two annotated robot test bags.

Writes Dice, IoU and sampled FP component observations/metre, plus CSVs
and the exact protocol. Loading a model only happens after argument/input
validation. --check-inputs validates references/coverage without running models.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from crackseg.inference import load_checkpoint, predict_image
from crackseg.robot_evaluation import coverage_windows, false_components, pixel_counts, pixel_scores
from crackseg.utils import pick_device, resolve_path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_bag(root, bag, roi, args):
    folder = root / bag
    provenance_path = folder / "label_provenance.json"
    provenance = json.loads(provenance_path.read_text())
    if provenance.get("model_predictions_used") is not False:
        raise ValueError(f"{bag}: references must be independent of crack-model predictions")
    index = list(csv.DictReader((folder / "index.csv").open()))
    references = {row["image"]: row for row in provenance["images"]}
    if (len(references) != len(provenance["images"]) or len(index) != len(references)
            or {row["file"] for row in index} != set(references)):
        raise ValueError(f"{bag}: annotation/index mismatch")
    selected = []
    next_time = -float("inf")
    for row in sorted(index, key=lambda row: float(row["t_rel_s"])):
        time = float(row["t_rel_s"])
        if time < next_time - 1e-6:
            continue
        name = row["file"]
        if Path(name).name != name or row["bag"] != bag:
            raise ValueError("Invalid frame name or bag")
        image_path = folder / name
        mask_path = folder / f"{Path(name).stem}_mask.png"
        with Image.open(image_path) as image:
            if image.size != (roi.shape[1], roi.shape[0]):
                raise ValueError("Image and ROI dimensions differ")
        with Image.open(mask_path) as mask:
            pixels = np.asarray(mask)
            if (mask.mode != "L" or pixels.shape != roi.shape
                    or not set(np.unique(pixels)).issubset({0, 255})):
                raise ValueError("Expected full-size binary grayscale reference masks")
        selected.append({"image": image_path, "mask": mask_path,
                         "time": time, "target": pixels > 127})
        next_time = time + 1 / args.cadence_hz
    odom_path = folder / "odometry.csv"
    odom = list(csv.DictReader(odom_path.open()))
    starts, ends, distances, eligible = coverage_windows(
        [row["time"] for row in selected],
        [float(row["t_rel_s"]) for row in odom],
        [float(row["cumulative_raw_xy_m"]) for row in odom],
        args.frame_window_s, args.min_window_distance_m)
    for i, row in enumerate(selected):
        row.update({"window_start_s": float(starts[i]), "window_end_s": float(ends[i]),
                    "distance_m": float(distances[i]), "distance_eligible": bool(eligible[i])})
    info = {
        "bag": bag, "source_frames": len(index), "evaluated_frames": len(selected),
        "distance_eligible_frames": int(eligible.sum()),
        "evaluated_distance_m": float(distances[eligible].sum()),
        "human_verified": bool(provenance.get("human_verified", False)),
        "annotation_revision": provenance.get("annotation_revision", "original"),
        "label_provenance_sha256": sha256(provenance_path),
        "odometry_sha256": sha256(odom_path),
        "reference_sha256": {row["mask"].name: sha256(row["mask"]) for row in selected},
    }
    return selected, info


def format_number(value):
    return "N/A" if value is None else f"{value:.4f}"


def make_table(rows, include_bag=False):
    columns = (["Bag"] if include_bag else []) + ["Model", "Dice", "IoU", "FP observations/m"]
    output = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        cells = ([row["bag"]] if include_bag else []) + [row["model"], format_number(row["dice"]),
                 format_number(row["iou"]), format_number(row["fp_per_m"])]
        output.append("| " + " | ".join(cells) + " |")
    return "\n".join(output) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1", type=Path, default=Path("models/crack_unet16_v1.pt"))
    parser.add_argument("--v2", type=Path)
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw/robot"))
    parser.add_argument("--bags", nargs="+", default=["garden_surfaces_1548", "corridor_groundtruth_1447"])
    parser.add_argument("--ground-mask", type=Path,
                        default=Path(__file__).resolve().parents[2] / "src/crack_detection/models/robot_mask_color.png")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cadence-hz", type=float, default=1.0)
    parser.add_argument("--frame-window-s", type=float, default=1.0)
    parser.add_argument("--min-window-distance-m", type=float, default=0.01)
    parser.add_argument("--min-component-pixels", type=int, default=150)
    parser.add_argument("--match-tolerance-px", type=float, default=2.0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--docs", type=Path, help="explicitly append the generated comparison to this document")
    parser.add_argument("--check-inputs", action="store_true", help="validate data/coverage only; do not load or run models")
    args = parser.parse_args()
    if (args.cadence_hz <= 0 or args.frame_window_s <= 0 or args.min_window_distance_m < 0
            or args.min_component_pixels < 1 or args.match_tolerance_px < 0):
        parser.error("Invalid evaluation settings")
    if len(set(args.bags)) != len(args.bags):
        parser.error("Duplicate test bags")
    root = resolve_path(args.raw_root)
    fixed = yaml.safe_load((root / "splits.yaml").read_text())
    if any(Path(bag).name != bag or fixed.get(bag) != "test" for bag in args.bags):
        parser.error("Every selected bag must be explicitly assigned to test")
    roi = np.asarray(Image.open(args.ground_mask).convert("L")) > 0
    bags = {bag: prepare_bag(root, bag, roi, args) for bag in args.bags}
    if args.check_inputs:
        keys = ("source_frames", "evaluated_frames", "distance_eligible_frames", "evaluated_distance_m")
        print(json.dumps({"model_execution": False,
                          "bags": {bag: {key: info[key] for key in keys}
                                   for bag, (_, info) in bags.items()}}, indent=2))
        return
    if args.v2 is None:
        parser.error("--v2 is required for model comparison")
    v1, v2 = resolve_path(args.v1), resolve_path(args.v2)
    if any("assistant_stopped" in path.resolve().parts for path in (v1, v2)):
        parser.error("Choose your own training run, not an archived assistant-started checkpoint")
    if not v1.is_file() or not v2.is_file() or v1.resolve() == v2.resolve():
        parser.error("Provide distinct, existing v1 and user-trained v2 checkpoints")
    out = args.out or v2.parent / "comparison_v1_v2"
    if out.exists():
        parser.error("Output exists; choose a new --out directory to preserve previous results")
    if args.docs is not None and not args.docs.is_file():
        parser.error("--docs must be an existing Markdown document")
    device = pick_device(args.device)
    summaries, per_image, checkpoints = [], [], {}
    for model_name, checkpoint_path in (("v1", v1), ("v2", v2)):
        model, checkpoint = load_checkpoint(checkpoint_path, device)
        threshold = float(checkpoint["threshold"])
        checkpoints[model_name] = {"file": str(checkpoint_path), "sha256": sha256(checkpoint_path),
                                    "architecture": checkpoint["config"]["model"],
                                    "threshold_from_validation": threshold}
        aggregate = Counter()
        aggregate_fp, aggregate_distance, aggregate_frames = 0, 0.0, 0
        for bag, (frames, info) in bags.items():
            counts = Counter()
            fp_observations = 0
            for row in frames:
                with Image.open(row["image"]) as image:
                    rgb = np.asarray(image.convert("RGB"))
                prediction = predict_image(model, rgb, device) >= threshold
                counts.update(pixel_counts(prediction, row["target"], roi))
                false = false_components(prediction, row["target"], roi,
                                         args.min_component_pixels, args.match_tolerance_px)
                if row["distance_eligible"]:
                    fp_observations += false
                per_image.append({"model": model_name, "bag": bag, "image": row["image"].name,
                                  "t_rel_s": row["time"], "fp_components": false,
                                  "distance_eligible": row["distance_eligible"],
                                  "window_start_s": row["window_start_s"], "window_end_s": row["window_end_s"],
                                  "window_distance_m": row["distance_m"]})
            distance = info["evaluated_distance_m"]
            summaries.append({"model": model_name, "bag": bag, "frames": len(frames),
                              **pixel_scores(counts), "fp_observations": fp_observations,
                              "evaluated_distance_m": distance,
                              "fp_per_m": fp_observations / distance if distance > 0 else None,
                              "threshold": threshold, **dict(counts)})
            aggregate.update(counts)
            aggregate_fp += fp_observations
            aggregate_distance += distance
            aggregate_frames += len(frames)
        summaries.append({"model": model_name, "bag": "overall", "frames": aggregate_frames,
                          **pixel_scores(aggregate), "fp_observations": aggregate_fp,
                          "evaluated_distance_m": aggregate_distance,
                          "fp_per_m": aggregate_fp / aggregate_distance if aggregate_distance > 0 else None,
                          "threshold": threshold, **dict(aggregate)})
        del model
    overall = [row for row in summaries if row["bag"] == "overall"]
    per_bag = [row for row in summaries if row["bag"] != "overall"]
    note = (
        "Diagnostic results against provisional AI reference masks. "
        "Thresholds are taken unchanged from each checkpoint's validation setting. "
        f"FP observations are 8-connected predicted components of at least {args.min_component_pixels} pixels "
        f"with no reference crack within {args.match_tolerance_px:g} pixels, sampled at up to {args.cadence_hz:g} Hz. "
        "They are repeated frame observations, not unique physical hazards. "
        f"Distance uses disjoint windows capped at {args.frame_window_s:g} s around selected frames and raw XY odometry; "
        f"windows travelling less than {args.min_window_distance_m:g} m are excluded from FP/m. "
        "Unobserved gaps and robot pixels are excluded. Dice/IoU are micro-averaged raw pixel overlaps; "
        "per-bag Dice/IoU are N/A when that bag has no positive reference pixels.\n"
    )
    comparison = make_table(overall) + "\n" + note
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "checkpoints": checkpoints,
              "ground_mask_sha256": sha256(args.ground_mask),
              "protocol": {"cadence_hz": args.cadence_hz, "frame_window_s": args.frame_window_s,
                           "min_window_distance_m": args.min_window_distance_m,
                           "min_component_pixels": args.min_component_pixels,
                           "match_tolerance_px": args.match_tolerance_px, "description": note},
              "reference_bags": {bag: info for bag, (_, info) in bags.items()}, "summary": summaries}
    out.mkdir(parents=True)
    (out / "comparison.md").write_text(comparison)
    (out / "per_bag_comparison.md").write_text(make_table(per_bag, include_bag=True) + "\n" + note)
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, rows in (("summary.csv", summaries), ("per_image.csv", per_image)):
        with (out / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if args.docs is not None:
        with args.docs.open("a") as stream:
            stream.write(f"\n\n## User-run v1/v2 results: {v2.parent.name}\n\n" + comparison)
            stream.write(f"\nDetailed results: `{out.resolve()}`.\n")
    print(comparison)
    print(f"Saved results: {out.resolve()}")


if __name__ == "__main__":
    main()
