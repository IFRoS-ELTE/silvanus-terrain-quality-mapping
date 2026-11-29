"""Stream a rosbag into a camera/prediction MP4 without extracting images.

Uses the checkpoint's saved threshold and the same full-resolution inference
as predict.py. Video time follows bag time; rendering speed is not a claim of
real-time model performance. Existing output directories are never replaced.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from functools import cache
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore
import torch

from crackseg.inference import load_checkpoint, predict_image
from terrainclf.bagframes import COLOUR_TOPIC, image_to_rgb


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reader_path(bag: Path) -> Path:
    """Read a lone MCAP directly, including Drive-renamed '*_0-001.mcap'."""
    if bag.is_file():
        return bag
    files = sorted(bag.glob("*.mcap"))
    if not files:
        raise ValueError(f"No MCAP files in {bag}")
    return files[0] if len(files) == 1 else bag


@cache
def font(size: int):
    path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default()


def panel(rgb, crack, ground, bag_name, seconds, threshold):
    height, width = rgb.shape[:2]
    overlay = rgb.copy()
    overlay[~ground] = (overlay[~ground] * 0.35).astype(np.uint8)
    overlay[crack] = (
        0.25 * overlay[crack].astype(np.float32) + 0.75 * np.array([255, 0, 0])
    ).astype(np.uint8)
    canvas = Image.new("RGB", (2 * width, height + 96), (19, 25, 33))
    canvas.paste(Image.fromarray(rgb), (0, 48))
    canvas.paste(Image.fromarray(overlay), (width, 48))
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 12), "Original camera", font=font(22), fill="white")
    draw.text((width + 16, 12), "Crack prediction (red)", font=font(22), fill="white")
    draw.line((width, 48, width, height + 48), fill=(150, 155, 165), width=1)
    draw.text((16, height + 60), f"{bag_name}  |  {seconds:05.1f} s  |  Playback 1x",
              font=font(17), fill=(220, 225, 235))
    draw.text((width + 16, height + 60),
              f"Saved threshold {threshold:.2f}  |  {int(crack.sum()):,} crack pixels",
              font=font(17), fill=(220, 225, 235))
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--mask", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--snapshot-times", type=float, nargs="+", default=[57.0, 64.0, 70.0])
    parser.add_argument("--save-masks", action="store_true",
                        help="save exact binary prediction masks for subsequent inspection")
    args = parser.parse_args()
    if args.fps <= 0 or not np.isfinite(args.fps):
        parser.error("--fps must be finite and positive")
    if any(not np.isfinite(t) or t < 0 for t in args.snapshot_times):
        parser.error("--snapshot-times must contain finite nonnegative times")
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}; choose a new folder")
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        parser.error("ffmpeg and ffprobe are required")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; no CPU fallback was started")
    torch.set_num_threads(4)
    source = reader_path(args.bag.resolve())
    checkpoint_hash = sha256(args.checkpoint)
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    threshold = float(checkpoint["threshold"])
    print(f"Model: {args.checkpoint}; threshold={threshold:.2f}; device={device}", flush=True)
    args.out.mkdir(parents=True)
    if args.save_masks:
        (args.out / "masks").mkdir()
    video = args.out / f"{args.bag.stem}_crack_demo.mp4"
    temporary_video = video.with_suffix(".partial.mp4")
    columns = ["video_frame", "video_time_s", "source_time_s", "source_stamp_ns", "crack_pixels",
               "prediction_mask"]
    writer_process = None
    frames = 0
    seen = 0
    first_ns = None
    last_rel = None
    ground = None
    shape = None
    snapshots = iter(sorted(set(args.snapshot_times)))
    next_snapshot = next(snapshots, None)
    peak_pixels = -1
    peak_source_time = None
    started = time.monotonic()
    with (args.out / "ffmpeg.log").open("w") as encoder_log, \
            (args.out / "frame_summary.csv").open("w", newline="") as csv_stream:
        rows = csv.DictWriter(csv_stream, fieldnames=columns)
        rows.writeheader()
        try:
            with AnyReader([source], default_typestore=get_typestore(Stores.ROS2_JAZZY)) as reader:
                connections = [c for c in reader.connections if c.topic == COLOUR_TOPIC]
                if not connections:
                    raise ValueError(f"Missing colour topic: {COLOUR_TOPIC}")
                for connection, stamp_ns, data in reader.messages(connections=connections):
                    seen += 1
                    first_ns = stamp_ns if first_ns is None else first_ns
                    rel = (stamp_ns - first_ns) / 1e9
                    last_rel = rel
                    if rel + 1e-9 < frames / args.fps:
                        continue
                    rgb = image_to_rgb(reader.deserialize(data, connection.msgtype))
                    if shape is None:
                        shape = rgb.shape
                        height, width = rgb.shape[:2]
                        with Image.open(args.mask) as image:
                            if image.size != (width, height):
                                raise ValueError("ROI size differs from camera; refusing to resize it silently")
                            ground = np.asarray(image.convert("L")) > 127
                        writer_process = subprocess.Popen([
                            "ffmpeg", "-hide_banner", "-loglevel", "warning", "-n",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2*width}x{height+96}",
                            "-r", str(args.fps), "-i", "pipe:0", "-an",
                            "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-threads", "2",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary_video),
                        ], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=encoder_log)
                    elif rgb.shape != shape:
                        raise ValueError("Camera dimensions changed within the bag")
                    prob = predict_image(model, rgb, device)
                    if not np.isfinite(prob).all():
                        raise ValueError("Non-finite model probabilities")
                    crack = (prob >= threshold) & ground
                    vis = panel(rgb, crack, ground, args.bag.stem, rel, threshold)
                    encoded_frame = vis.tobytes()
                    pixels = int(crack.sum())
                    mask_name = f"masks/frame_{frames:06d}.png" if args.save_masks else ""
                    if mask_name:
                        Image.fromarray(crack.astype(np.uint8) * 255).save(args.out / mask_name)
                    if pixels > peak_pixels:
                        peak_pixels, peak_source_time = pixels, rel
                        vis.save(args.out / "preview_peak_prediction.jpg", quality=95)
                    # Resample to a fixed time grid. Missing camera messages hold
                    # this source frame rather than shortening the playback.
                    while frames / args.fps <= rel + 1e-9:
                        writer_process.stdin.write(encoded_frame)
                        rows.writerow({"video_frame": frames, "video_time_s": f"{frames/args.fps:.6f}",
                                       "source_time_s": f"{rel:.9f}", "source_stamp_ns": stamp_ns,
                                       "crack_pixels": pixels, "prediction_mask": mask_name})
                        frames += 1
                    if next_snapshot is not None and rel >= next_snapshot:
                        vis.save(args.out / f"preview_{next_snapshot:04.0f}s.jpg", quality=95)
                        next_snapshot = next(snapshots, None)
                    if frames % 150 == 0:
                        print(f"Rendered {frames} frames; bag time {rel:.1f}s; elapsed {time.monotonic()-started:.0f}s",
                              flush=True)
            if writer_process is None:
                raise ValueError("No colour images in bag")
            writer_process.stdin.close()
            if writer_process.wait() != 0:
                raise RuntimeError(f"Video encoding failed; see {args.out / 'ffmpeg.log'}")
            temporary_video.rename(video)
        except BaseException:
            if writer_process is not None and writer_process.poll() is None:
                writer_process.kill()
                writer_process.wait()
            raise
    if sha256(args.checkpoint) != checkpoint_hash:
        raise RuntimeError("Checkpoint changed during rendering")
    info = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,nb_frames,avg_frame_rate:format=duration", "-of", "json", str(video),
    ], check=True, capture_output=True, text=True)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "bag": str(args.bag.resolve()), "reader_input": str(source), "topic": COLOUR_TOPIC,
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": checkpoint_hash,
        "checkpoint_epoch": checkpoint.get("epoch"), "saved_threshold": threshold,
        "annotation_revision": checkpoint["config"]["data"].get("annotation_revision"),
        "roi": str(args.mask.resolve()), "roi_sha256": sha256(args.mask),
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "precision": "float32; no autocast", "source_rgb_shape": shape,
        "source_colour_messages": seen, "source_duration_s": last_rel,
        "video_frames": frames, "video_fps": args.fps, "video_duration_s": frames / args.fps,
        "peak_predicted_crack_pixels": peak_pixels, "peak_source_time_s": peak_source_time,
        "exact_binary_masks_saved": args.save_masks,
        "sampling": "first source image at or after each fixed video time; no interpolation",
        "overlay": "75% red over pixels meeting saved threshold inside fixed ROI; no dilation or filtering",
        "ffprobe": json.loads(info.stdout), "render_wall_seconds": time.monotonic() - started,
        "qualitative_visualization_only": True, "training_started": False,
    }
    (args.out / "provenance.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.out / "README.md").write_text(
        f"# {args.bag.stem} crack demonstration\n\n"
        "Left: original RGB. Right: model predictions in red; excluded robot area darkened.\n"
        f"Saved threshold: {threshold:.2f}. Source: {args.bag.stem}.\n\n"
        f"Playback follows bag time at {args.fps:g} fps. This is an offline rendering, "
        "not a measured real-time throughput demonstration. Predictions are not ground truth.\n"
        "No accuracy scores are derived from this video. No weights, labels or source bag were changed.\n\n"
        "See provenance.json and frame_summary.csv for checkpoint identity and frame timing.\n"
    )
    print(f"Saved {video} ({frames} frames, {frames/args.fps:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
