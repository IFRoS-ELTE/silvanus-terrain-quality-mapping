"""Inspect saved video predictions and sample indoor alarms at up to 1 Hz.

No inference or training. Counts are candidate alarms; interpreting them as
false alarms requires a crack-free-floor assumption and visual review.
Keeps additional unannotated-bag diagnostics separate from fixed test scores.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
from scipy import ndimage
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

from crackseg.robot_evaluation import coverage_windows
from render_crack_video import panel
from terrainclf.bagframes import COLOUR_TOPIC, image_to_rgb


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_sheets(images, folder):
    for start in range(0, len(images), 12):
        selected = images[start:start + 12]
        sheet = Image.new("RGB", (1278, ((len(selected) + 2) // 3) * 192), (19, 25, 33))
        for i, image in enumerate(selected):
            sheet.paste(image, ((i % 3) * 426, (i // 3) * 192))
        sheet.save(folder / f"contact_{start//12+1:02d}.jpg", quality=95)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-dir", required=True, type=Path)
    args = parser.parse_args()
    root = args.render_dir
    out = root / "indoor_inspection"
    if out.exists():
        parser.error("Inspection folder already exists; preserving previous inspection")
    provenance = json.loads((root / "provenance.json").read_text())
    if not provenance.get("exact_binary_masks_saved"):
        parser.error("Render with --save-masks before inspecting")
    rows = list(csv.DictReader((root / "frame_summary.csv").open()))
    roi = np.asarray(Image.open(provenance["roi"]).convert("L")) > 127
    stats, selected, events = [], [], {}
    next_time = -float("inf")
    for index, row in enumerate(rows):
        assert int(row["video_frame"]) == index
        assert abs(float(row["video_time_s"]) - index / provenance["video_fps"]) < 1e-6
        path = root / row["prediction_mask"]
        with Image.open(path) as image:
            array = np.asarray(image)
            assert image.mode == "L" and array.shape == roi.shape
            assert set(np.unique(array)).issubset({0, 255})
        pred = array > 0
        assert not pred[~roi].any() and int(pred.sum()) == int(row["crack_pixels"])
        labels, _ = ndimage.label(pred, np.ones((3, 3), bool))
        areas = np.bincount(labels.ravel())[1:]
        item = {**row, "components_ge_150px": int((areas >= 150).sum()),
                "largest_component_pixels": int(areas.max()) if len(areas) else 0,
                "prediction_mask_sha256": digest(path)}
        stats.append(item)
        if pred.any():
            events[int(row["source_stamp_ns"])] = item
        if float(row["source_time_s"]) >= next_time - 1e-6:
            selected.append(item.copy())
            next_time = float(row["source_time_s"]) + 1.0
    assert len(rows) == provenance["video_frames"]
    lag = [float(r["source_time_s"]) - float(r["video_time_s"]) for r in rows]
    assert min(lag) >= -1e-6 and max(lag) < 0.1
    assert abs(provenance["video_duration_s"] - provenance["source_duration_s"]) <= 1 / provenance["video_fps"]
    out.mkdir()
    for name in ("sample_review", "nonempty_review"):
        (out / name).mkdir()
    wanted = {int(r["source_stamp_ns"]): r for r in selected}
    origin = int(rows[0]["source_stamp_ns"])
    odometry, sample_thumbs, event_thumbs = [], [], []
    source = Path(provenance["reader_input"])
    with AnyReader([source], default_typestore=get_typestore(Stores.ROS2_JAZZY)) as reader:
        connections = [c for c in reader.connections if c.topic in (COLOUR_TOPIC, "/odom")]
        if not any(c.topic == "/odom" for c in connections):
            raise ValueError("Odometry is required for the sampled alarm/metre diagnostic")
        for connection, stamp, raw in reader.messages(connections=connections):
            if connection.topic == "/odom":
                msg = reader.deserialize(raw, connection.msgtype)
                odometry.append({"stamp_ns": stamp, "t_rel_s": (stamp-origin)/1e9,
                                 "x": float(msg.pose.pose.position.x), "y": float(msg.pose.pose.position.y)})
                continue
            if stamp not in wanted and stamp not in events:
                continue
            item = wanted.get(stamp, events.get(stamp))
            rgb = image_to_rgb(reader.deserialize(raw, connection.msgtype))
            mask = np.asarray(Image.open(root / item["prediction_mask"])) > 0
            image = panel(rgb, mask, roi, Path(provenance["bag"]).stem,
                          float(item["source_time_s"]), provenance["saved_threshold"])
            filename = f"frame_{int(item['video_frame']):06d}.jpg"
            if stamp in wanted:
                image.save(out / "sample_review" / filename, quality=95)
                sample_thumbs.append(image.resize((426, 192), Image.Resampling.LANCZOS))
                wanted.pop(stamp)
            if stamp in events:
                image.save(out / "nonempty_review" / filename, quality=95)
                event_thumbs.append(image.resize((426, 192), Image.Resampling.LANCZOS))
                events.pop(stamp)
    assert not wanted and not events
    save_sheets(sample_thumbs, out / "sample_review")
    save_sheets(event_thumbs, out / "nonempty_review")
    # Keep only one record for each odometry bag timestamp.
    odometry = list({row["stamp_ns"]: row for row in odometry}.values())
    odometry.sort(key=lambda r: r["stamp_ns"])
    xy = np.array([[r["x"], r["y"]] for r in odometry])
    cumulative = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    for row, distance in zip(odometry, cumulative):
        row["cumulative_raw_xy_m"] = float(distance)
    starts, ends, distances, eligible = coverage_windows(
        [float(r["source_time_s"]) for r in selected], [r["t_rel_s"] for r in odometry], cumulative, 1.0, 0.01)
    for i, row in enumerate(selected):
        row.update({"window_start_s": float(starts[i]), "window_end_s": float(ends[i]),
                    "window_distance_m": float(distances[i]), "distance_eligible": bool(eligible[i])})
    for name, records in (("dense_predictions.csv", stats), ("sampled_predictions.csv", selected),
                          ("odometry.csv", odometry)):
        with (out / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    moving = [r for r in selected if r["distance_eligible"]]
    observations = sum(r["components_ge_150px"] for r in moving)
    distance = sum(r["window_distance_m"] for r in moving)
    video = root / f"{Path(provenance['bag']).stem}_crack_demo.mp4"
    decoded = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-threads", "2", "-i",
                              str(video), "-f", "null", "-"], capture_output=True, text=True, check=True)
    assert not decoded.stderr.strip(), decoded.stderr
    assert digest(provenance["checkpoint"]) == provenance["checkpoint_sha256"]
    assert digest(provenance["roi"]) == provenance["roi_sha256"]
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "bag": provenance["bag"],
        "checkpoint_sha256": provenance["checkpoint_sha256"], "saved_threshold": provenance["saved_threshold"],
        "video_frames": len(rows), "video_duration_s": provenance["video_duration_s"],
        "video_fps": provenance["video_fps"], "source_colour_messages": provenance["source_colour_messages"],
        "dense_frames_with_any_prediction": sum(int(r["crack_pixels"]) > 0 for r in rows),
        "dense_frames_with_component_ge_150px": sum(r["components_ge_150px"] > 0 for r in stats),
        "dense_total_predicted_pixels": sum(int(r["crack_pixels"]) for r in rows),
        "dense_peak_frame_pixels": max(int(r["crack_pixels"]) for r in rows),
        "dense_largest_component_pixels": max(r["largest_component_pixels"] for r in stats),
        "sampled_frames": len(selected), "sampled_frames_with_any_prediction": sum(int(r["crack_pixels"]) > 0 for r in selected),
        "sampled_frames_with_component_ge_150px": sum(r["components_ge_150px"] > 0 for r in selected),
        "sampled_moving_windows": len(moving), "sampled_candidate_component_observations": observations,
        "sampled_evaluated_distance_m": distance,
        "sampled_candidate_component_observations_per_m": observations / distance if distance else None,
        "protocol": "Up to 1-Hz source timestamps selected from the 15-fps saved video predictions; 8-connected "
                    "components >=150 pixels; fixed ROI; disjoint odometry windows capped at 1 s; movement <0.01 m excluded.",
        "reference_status": "No pixel-level ground-truth masks for this additional bag. Counts are candidate alarms. "
                            "Calling them false alarms assumes intact floor and requires visual review. Independent "
                            "human verification has not been performed. Dice and IoU are not available.",
        "dice": None, "iou": None, "human_verified": False,
        "verification": {"all_saved_masks_checked": True, "full_video_decode_passed": True,
                         "checkpoint_and_roi_unchanged": True, "max_source_video_offset_s": max(lag)},
        "model_execution_in_this_inspector": False, "training_started": False,
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
