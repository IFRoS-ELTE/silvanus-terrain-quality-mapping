#!/usr/bin/env python3
"""Render image-guided crack traces, then package reviewed AI reference labels.

No trained crack model is loaded. An AI reviewer supplies crack waypoints on
the original images. Shortest paths follow local image contrast within a small
corridor around each supplied segment. These are provisional AI references,
not independently human-verified ground truth.
"""

import argparse
import csv
import heapq
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import yaml
from PIL import Image
from scipy.ndimage import distance_transform_edt, maximum_filter

from package_crack_training_labels import checksum


def image_guided_segment(cost, start, end, radius, guide=None):
    """Eight-connected shortest path restricted to a tube around one segment."""
    height, width = cost.shape
    guide = guide if guide is not None else [start, end]
    bounds = guide + [start, end]
    x0 = max(0, min(point[0] for point in bounds) - radius)
    y0 = max(0, min(point[1] for point in bounds) - radius)
    x1 = min(width, max(point[0] for point in bounds) + radius + 1)
    y1 = min(height, max(point[1] for point in bounds) + radius + 1)
    a = (start[0] - x0, start[1] - y0)
    b = (end[0] - x0, end[1] - y0)
    tube = np.zeros((y1 - y0, x1 - x0), np.uint8)
    local_guide = np.array([(x - x0, y - y0) for x, y in guide], np.int32)
    cv2.polylines(tube, [local_guide], False, 1, radius * 2 + 1)
    local_cost = cost[y0:y1, x0:x1]
    distance = np.full(tube.shape, np.inf)
    distance[a[1], a[0]] = 0
    previous = {}
    queue = [(0.0, a[0], a[1])]
    while queue:
        length, x, y = heapq.heappop(queue)
        if length > distance[y, x]:
            continue
        if (x, y) == b:
            path = [(x, y)]
            while path[-1] != a:
                path.append(previous[path[-1]])
            return [(px + x0, py + y0) for px, py in reversed(path)]
        for dx, dy in ((-1, -1), (0, -1), (1, -1), (-1, 0),
                       (1, 0), (-1, 1), (0, 1), (1, 1)):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < tube.shape[1] and 0 <= ny < tube.shape[0]) or not tube[ny, nx]:
                continue
            step = (local_cost[y, x] + local_cost[ny, nx]) / 2
            candidate = length + step * (math.sqrt(2) if dx and dy else 1)
            if candidate < distance[ny, nx]:
                distance[ny, nx] = candidate
                previous[(nx, ny)] = (x, y)
                heapq.heappush(queue, (candidate, nx, ny))
    raise ValueError("No path between supplied waypoints")


def snap_endpoint(cost, point, radius, ground):
    """Prefer nearby dark ridges while retaining proximity to a visual endpoint."""
    x, y = point
    y0, y1 = max(0, y - radius), min(cost.shape[0], y + radius + 1)
    x0, x1 = max(0, x - radius), min(cost.shape[1], x + radius + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    score = cost[y0:y1, x0:x1] + 0.15 * np.hypot(xx - x, yy - y)
    score = np.where(ground[y0:y1, x0:x1], score, np.inf)
    if not np.isfinite(score).any():
        raise ValueError("Trace endpoint is outside the ground ROI")
    sy, sx = np.unravel_index(np.argmin(score), score.shape)
    return (int(x0 + sx), int(y0 + sy))


def contrast_supported_path(path, ridge, max_radius, minimum_contrast=3.0,
                            contrast_fraction=0.35, minimum_component_pixels=3):
    """Rasterize only dark image-supported pixels near a reviewed crack path.

    The input path is a visual guide, not an instruction to label every point.
    Low-contrast gaps remain unlabelled rather than being joined by a solid pen.
    Radius is a cap; it does not impose a uniform width on the crack.
    """
    if (not 0 < max_radius <= 7 or minimum_contrast <= 0
            or not 0 < contrast_fraction <= 1 or minimum_component_pixels < 1):
        raise ValueError("Invalid contrast-supported path settings")
    seed = np.zeros(ridge.shape, np.uint8)
    cv2.polylines(seed, [np.array(path, np.int32)], False, 1, 1, cv2.LINE_8)
    distance, nearest = distance_transform_edt(seed == 0, return_indices=True)
    local_peak = maximum_filter(ridge.astype(np.float32), size=3)[tuple(nearest)]
    supported = ((distance <= max_radius)
                 & (ridge >= np.maximum(minimum_contrast, contrast_fraction * local_peak)))
    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        supported.astype(np.uint8), connectivity=8)
    touching = set(np.unique(labels[(seed > 0) & supported])) - {0}
    keep = [n for n in touching if stats[n, cv2.CC_STAT_AREA] >= minimum_component_pixels]
    return np.isin(labels, keep).astype(np.uint8) * 255


def render(args):
    if args.out.exists():
        raise ValueError("Output exists; preserving previously generated/reviewed masks")
    spec = json.loads(args.spec.read_text())
    if spec.get("model_predictions_used") is not False:
        raise ValueError("References require an explicit model_predictions_used=false record")
    rows = list(csv.DictReader(args.index.open()))
    names = [row["file"] for row in rows]
    if (len(set(names)) != len(names) or len(spec["images"]) != len(names)
            or set(names) != {row["image"] for row in spec["images"]}):
        raise ValueError("Trace specification must match the selected index exactly")
    if any(row["bag"] != spec["bag"] for row in rows):
        raise ValueError("Wrong bag in index")
    ground = np.array(Image.open(args.ground_mask).convert("L")) > 0
    radius = int(spec.get("search_radius_px", 5))
    if not 1 <= radius <= 12:
        raise ValueError("Search radius must be 1 to 12 pixels")
    path_mode = spec.get("path_mode", "pinned_segments")
    width_mode = spec.get("width_mode", "fixed_pen")
    if width_mode not in {"fixed_pen", "contrast_supported"}:
        raise ValueError("Unknown width mode")
    if path_mode not in {"pinned_segments", "guide_corridor"}:
        raise ValueError("Unknown image-guided path mode")
    for subdir in ("masks", "overlays"):
        (args.out / subdir).mkdir(parents=True, exist_ok=True)
    records = []
    for row in spec["images"]:
        name = row["image"]
        if Path(name).name != name:
            raise ValueError("Image names must be basenames")
        rgb = np.array(Image.open(args.images / name).convert("RGB"))
        if rgb.shape[:2] != ground.shape:
            raise ValueError("Ground mask and original image sizes differ")
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if width_mode == "contrast_supported":
            gray = cv2.GaussianBlur(gray, (3, 3), 0.5)
        ridge = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        cost = 1.0 + 4.0 * np.exp(-ridge.astype(np.float64) / 7.0)
        mask = np.zeros(ground.shape, np.uint8)
        for trace in row.get("traces", []):
            points = trace["points"]
            thickness = int(trace["width_px"])
            if len(points) < 2 or not 1 <= thickness <= 7:
                raise ValueError("Each trace needs at least two points and width 1 to 7")
            if any(not (0 <= x < mask.shape[1] and 0 <= y < mask.shape[0]) for x, y in points):
                raise ValueError("Waypoint outside original image")
            trace_path_mode = trace.get("path_mode", row.get("path_mode", path_mode))
            if trace_path_mode not in {"pinned_segments", "guide_corridor"}:
                raise ValueError("Unknown per-trace image-guided path mode")
            if trace_path_mode == "guide_corridor":
                trace_radius = int(trace.get("search_radius_px", radius))
                if not 1 <= trace_radius <= 48:
                    raise ValueError("Trace corridor radius must be 1 to 48 pixels")
                anchors = sorted(set([0, len(points) - 1] + trace.get("anchor_indices", [])))
                if any(not isinstance(n, int) or n < 0 or n >= len(points) for n in anchors):
                    raise ValueError("Invalid visual anchor index")
                snap_radius = min(int(trace.get("endpoint_snap_radius", 7)), trace_radius)
                path = []
                for begin, finish in zip(anchors, anchors[1:]):
                    guide = points[begin:finish + 1]
                    start = snap_endpoint(cost, guide[0], snap_radius, ground)
                    end = snap_endpoint(cost, guide[-1], snap_radius, ground)
                    path.extend(image_guided_segment(np.where(ground, cost, np.inf), start, end,
                                                     trace_radius, guide=guide))
            else:
                path = []
                for a, b in zip(points, points[1:]):
                    path.extend(image_guided_segment(cost, a, b, radius))
            if width_mode == "contrast_supported":
                supported = contrast_supported_path(
                    path, ridge, max_radius=float(trace.get("max_radius_px", thickness)),
                    minimum_contrast=float(spec.get("minimum_contrast", 3.0)),
                    contrast_fraction=float(spec.get("contrast_fraction", 0.35)),
                    minimum_component_pixels=int(spec.get("minimum_component_pixels", 3)),
                )
                mask = np.maximum(mask, supported)
            else:
                cv2.polylines(mask, [np.array(path, np.int32)], False, 255, thickness, cv2.LINE_8)
        for polygon in row.get("exclude_polygons", []):
            cv2.fillPoly(mask, [np.array(polygon, np.int32)], 0)
        mask[~ground] = 0
        if bool(mask.any()) != row["positive"]:
            raise ValueError("Mask presence differs from the selected frame label")
        mask_path = args.out / "masks" / f"{Path(name).stem}_mask.png"
        Image.fromarray(mask).save(mask_path)
        overlay = rgb.copy()
        active = mask > 0
        overlay[active] = (0.55 * rgb[active] + 0.45 * np.array([255, 0, 0])).astype(np.uint8)
        Image.fromarray(overlay).save(args.out / "overlays" / f"{Path(name).stem}.jpg", quality=95)
        records.append({
            "image": name, "mask": mask_path.name,
            "label_type": "ai_visual_crack_trace" if row["positive"] else "ai_visual_background",
            "crack_pixels": int(active.sum()), "model_predictions_used": False,
            "image_sha256": checksum(args.images / name), "mask_sha256": checksum(mask_path),
            "review_note": row.get("note", ""),
        })
    shutil.copy2(args.spec, args.out / "trace_spec.json")
    shutil.copy2(args.index, args.out / "index.csv")
    has_cracks = any(row["crack_pixels"] > 0 for row in records)
    provenance = {
        "status": "provisional_ai_visual_references", "bag": spec["bag"],
        "annotation_revision": spec.get("revision", "initial"),
        "revision_reason": spec.get("revision_reason"),
        "review_protocol": spec.get("review_protocol"),
        "uncertainty_record": "per-image uncertain_regions in trace_spec.json",
        "visual_reviewer": spec["visual_reviewer"], "model_predictions_used": False,
        "independent_of_crack_models": True, "human_verified": False,
        "independent_ground_truth": False,
        "intended_use": "provisional reference experiments; disclose AI label origin",
        "method": {
            "waypoints": ("AI visual tracing of original RGB images; no crack-model predictions"
                          if has_cracks else "None: all original images visually screened as background"),
            "refinement": "8-connected shortest paths within supplied visual trace corridors" if has_cracks else None,
            "cost": "1 + 4 * exp(-11x11 elliptical grayscale blackhat / 7)" if has_cracks else None,
            "ridge_preprocessing": ("3x3 Gaussian blur, sigma=0.5" if width_mode == "contrast_supported"
                                    else "original grayscale"),
            "search_radius_px": radius if has_cracks else None,
            "path_mode": path_mode if has_cracks else None,
            "corridor_options": ("per-image/trace mode overrides and per-trace radii in trace_spec.json; corridor-mode endpoints snap within 7 pixels"
                                 if has_cracks and path_mode == "guide_corridor" else None),
            "widths": (("Image-contrast support within reviewed per-trace radius caps; unsupported gaps remain empty"
                        if width_mode == "contrast_supported" else
                        "per-trace approximate raster widths in original image pixels") if has_cracks else None),
            "width_mode": width_mode,
            "contrast_support": ({"minimum_contrast": spec.get("minimum_contrast", 3.0),
                                  "contrast_fraction": spec.get("contrast_fraction", 0.35),
                                  "minimum_component_pixels": spec.get("minimum_component_pixels", 3),
                                  "radius": "per-trace max_radius_px in trace specification"}
                                 if width_mode == "contrast_supported" else None),
            "limitations": ("Fine branches and exact crack borders may remain imperfect; no human verification"
                            if has_cracks else "AI visual absence-of-crack assessment; no human verification"),
            "ground_mask": str(args.ground_mask), "ground_mask_sha256": checksum(args.ground_mask),
            "generator_sha256": checksum(Path(__file__)),
            "trace_spec_sha256": checksum(args.spec),
        },
        "created_utc": datetime.now(timezone.utc).isoformat(), "images": records,
    }
    (args.out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Rendered {len(records)} provisional AI reference masks in {args.out}")


def package(args):
    provenance = json.loads((args.annotations / "provenance.json").read_text())
    bag = provenance["bag"]
    if Path(bag).name != bag or bag in {".", ".."}:
        raise ValueError("Invalid bag directory name")
    if provenance["status"] != "provisional_ai_visual_references":
        raise ValueError("Expected image-trace reference provenance")
    if (provenance.get("model_predictions_used") is not False
            or provenance.get("independent_of_crack_models") is not True):
        raise ValueError("Held-out reference masks cannot come from crack-model predictions")
    if not args.reviewed or args.reviewer != provenance["visual_reviewer"]:
        raise ValueError("All originals and overlays must be visually reviewed by the named reviewer")
    if checksum(args.annotations / "trace_spec.json") != provenance["method"]["trace_spec_sha256"]:
        raise ValueError("Trace specification changed after rendering")
    ground_path = Path(provenance["method"]["ground_mask"])
    if checksum(ground_path) != provenance["method"]["ground_mask_sha256"]:
        raise ValueError("Ground ROI changed after rendering")
    ground = np.array(Image.open(ground_path).convert("L")) > 0
    splits_file = args.robot_root / "splits.yaml"
    split = (yaml.safe_load(splits_file.read_text()) or {}).get(bag)
    if split not in {"val", "test"}:
        raise ValueError("Reference bag must be explicitly assigned to val or test")
    destination = args.robot_root / bag
    if destination.exists() or args.archive.exists():
        raise ValueError("Output exists; preserving existing dataset/archive")
    context_files = args.context_file
    context_names = {path.name for path in context_files}
    if (len(context_names) != len(context_files)
            or not context_names.issubset({"odometry.csv", "odometry_provenance.json", "source_bag_metadata.yaml"})
            or any(not path.is_file() for path in context_files)):
        raise ValueError("Context files must be unique existing odometry/source-metadata files")
    for path in context_files:
        if path.name == "odometry_provenance.json" and json.loads(path.read_text()).get("bag") != bag:
            raise ValueError("Odometry context must come from the reference bag")
    index_rows = list(csv.DictReader((args.annotations / "index.csv").open()))
    by_name = {row["file"]: row for row in index_rows}
    records = provenance["images"]
    if (not records or len(by_name) != len(index_rows)
            or len({r["image"] for r in records}) != len(records)
            or set(by_name) != {r["image"] for r in records}
            or any(row["bag"] != bag for row in index_rows)):
        raise ValueError("Index and reference records differ")
    pairs = []
    for row in records:
        if row.get("model_predictions_used") is not False:
            raise ValueError("Crack-model predictions are prohibited in reference masks")
        if any(Path(row[key]).name != row[key] for key in ("image", "mask")):
            raise ValueError("Reference filenames must be basenames")
        if row["mask"] != f"{Path(row['image']).stem}_mask.png":
            raise ValueError("Reference mask name must match the robot converter convention")
        image_path = args.images / row["image"]
        mask_path = args.annotations / "masks" / row["mask"]
        if checksum(image_path) != row["image_sha256"] or checksum(mask_path) != row["mask_sha256"]:
            raise ValueError("Source image/mask changed after annotation")
        with Image.open(image_path) as im:
            size = im.size
        with Image.open(mask_path) as im:
            pixels = np.array(im)
            if im.mode != "L" or im.size != size or not set(np.unique(pixels)).issubset({0, 255}):
                raise ValueError("Expected binary full-size grayscale reference masks")
        expected_positive = row["label_type"] == "ai_visual_crack_trace"
        if row["label_type"] not in {"ai_visual_crack_trace", "ai_visual_background"}:
            raise ValueError("Unknown reference label type")
        if bool(pixels.any()) != expected_positive or int((pixels > 0).sum()) != row["crack_pixels"]:
            raise ValueError("Reference class/count differs from the recorded mask")
        if pixels.shape != ground.shape or np.any(pixels[~ground]):
            raise ValueError("Reference masks must respect the recorded ground ROI")
        row.update({"t_rel_s": by_name[row["image"]]["t_rel_s"], "split": split,
                    "visual_reviewer": args.reviewer, "human_verified": False,
                    "independent_ground_truth": False})
        pairs.append((image_path, mask_path))
    destination.mkdir()
    for image_path, mask_path in pairs:
        shutil.copy2(image_path, destination / image_path.name)
        shutil.copy2(mask_path, destination / mask_path.name)
    for name in ("trace_spec.json", "index.csv"):
        shutil.copy2(args.annotations / name, destination / name)
    for path in context_files:
        shutil.copy2(path, destination / path.name)
    positives = sum(row["crack_pixels"] > 0 for row in records)
    provenance.update({"split": split, "visual_review_complete": True,
                       "intended_use": f"provisional {split} reference experiments; disclose AI label origin",
                       "annotation_scope": json.loads((args.annotations / "trace_spec.json").read_text()).get(
                           "scope", "selected frames recorded in index.csv"),
                       "context_files": [{"file": path.name, "sha256": checksum(path)} for path in context_files],
                       "visual_review_scope": ("all original/overlay pairs and all selected background images"
                                               if positives else
                                               "all original images visually screened; all masks verified empty"),
                       "packaged_utc": datetime.now(timezone.utc).isoformat()})
    (destination / "label_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    with (destination / "annotation_manifest.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    method_description = (
        "The assistant traced visible cracks from original images, with local image-contrast\n"
        "path refinement and approximate per-trace widths. Background images were visually\n"
        "screened and have explicit empty masks.\n"
        if positives else
        "The assistant visually inspected every original image and found no visible cracks.\n"
        "All masks are explicitly empty. Tile grout, scuffs, shadows, objects and the robot\n"
        "remain background. No crack tracing or image-path refinement was needed.\n"
    )
    (destination / "README.md").write_text(
        f"# {bag}: provisional AI reference labels ({split})\n\n"
        f"{len(records)} original RGB images and full-size binary masks. White255 is crack;\n"
        "black0 is background. Original coordinates and timestamps are preserved.\n"
        "The colour ground ROI excludes the bottom gripper region.\n\n"
        + method_description
        + "No crack-model predictions were used.\n"
        "These references are not independently human-verified ground truth. Fine branches\n"
        "and pixel borders may remain imperfect. Disclose AI label origin in experimental\n"
        "scores; human verification is still needed for definitive ground-truth claims.\n"
        "See trace_spec.json, annotation_manifest.csv and label_provenance.json.\n"
    )
    args.archive.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.archive, "x", ZIP_DEFLATED) as archive:
        archive.write(splits_file, "robot/splits.yaml")
        for path in sorted(destination.iterdir()):
            archive.write(path, f"robot/{bag}/{path.name}")
    with ZipFile(args.archive) as archive:
        if archive.testzip() is not None:
            raise ValueError("Backup archive failed integrity check")
    print(f"Packaged {split}: {positives} positive, {len(records) - positives} negative reference frames")
    print(f"Dataset: {destination.resolve()}")
    print(f"Backup: {args.archive.resolve()} ({args.archive.stat().st_size / 1024**2:.1f} MiB)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    renderer = subcommands.add_parser("render")
    for name in ("images", "index", "spec", "out"):
        renderer.add_argument(f"--{name}", type=Path, required=True)
    renderer.add_argument("--ground-mask", type=Path,
                          default=Path("src/crack_detection/models/robot_mask_color.png"))
    packager = subcommands.add_parser("package")
    for name in ("images", "annotations", "robot-root", "archive"):
        packager.add_argument(f"--{name}", type=Path, required=True)
    packager.add_argument("--reviewer", required=True)
    packager.add_argument("--reviewed", action="store_true")
    packager.add_argument("--context-file", type=Path, action="append", default=[],
                          help="optional odometry.csv, odometry_provenance.json or source_bag_metadata.yaml")
    args = parser.parse_args()
    (render if args.command == "render" else package)(args)


if __name__ == "__main__":
    main()
