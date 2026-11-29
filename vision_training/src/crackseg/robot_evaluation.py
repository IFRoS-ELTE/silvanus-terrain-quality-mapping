"""Pure calculations for sampled-frame robot evaluation (no model execution).

FP/m means false connected-component observations per evaluated metre,
at a declared sampling cadence. It does not deduplicate physical hazards.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt, label


def coverage_windows(frame_times, odom_times, odom_distance, window_s=1.0,
                     min_distance_m=0.01):
    """Assign disjoint, capped time windows and interpolate raw odometry.

    Gaps between selected frames stay excluded. Midpoints prevent overlapping
    windows from counting the same distance twice. Stationary/near-stationary
    windows are excluded from FP/m, while their pixel metrics remain available.
    """
    times = np.asarray(frame_times, dtype=float)
    ot = np.asarray(odom_times, dtype=float)
    od = np.asarray(odom_distance, dtype=float)
    if (times.ndim != 1 or not len(times) or ot.ndim != 1 or od.shape != ot.shape
            or len(ot) < 2 or window_s <= 0 or min_distance_m < 0):
        raise ValueError("Invalid frame/odometry arrays or coverage settings")
    if (not all(np.isfinite(x).all() for x in (times, ot, od))
            or np.any(np.diff(times) <= 0) or np.any(np.diff(ot) <= 0)
            or np.any(np.diff(od) < 0)):
        raise ValueError("Times and cumulative odometry must be finite and monotonic")
    if times[0] < ot[0] or times[-1] > ot[-1]:
        raise ValueError("Odometry must cover all evaluated frame timestamps")
    starts = np.maximum(times - window_s / 2, max(0.0, ot[0]))
    ends = np.minimum(times + window_s / 2, ot[-1])
    midpoints = (times[:-1] + times[1:]) / 2
    starts[1:] = np.maximum(starts[1:], midpoints)
    ends[:-1] = np.minimum(ends[:-1], midpoints)
    distances = np.interp(ends, ot, od) - np.interp(starts, ot, od)
    eligible = (ends > starts) & (distances > 0) & (distances >= min_distance_m)
    return starts, ends, distances, eligible


def pixel_counts(prediction, target, roi):
    pred, gt, valid = (np.asarray(x, dtype=bool) for x in (prediction, target, roi))
    if pred.shape != gt.shape or pred.shape != valid.shape:
        raise ValueError("Prediction, reference and ROI shapes differ")
    return {
        "tp": int((pred & gt & valid).sum()),
        "fp": int((pred & ~gt & valid).sum()),
        "fn": int((~pred & gt & valid).sum()),
    }


def pixel_scores(counts):
    tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
    # A crack-free bag has no positive reference pixels on which to measure
    # crack overlap. Report N/A rather than presenting a trivial perfect Dice.
    if tp + fn == 0:
        return {"dice": None, "iou": None}
    return {"dice": 2 * tp / (2 * tp + fp + fn),
            "iou": tp / (tp + fp + fn)}


def false_components(prediction, target, roi, min_pixels=150, tolerance_px=2):
    """Count 8-connected predicted components with no nearby reference crack.

    Pixel Dice/IoU use every thresholded pixel; only this detection count has
    an area cutoff. A component overlapping the reference's Euclidean
    tolerance region is not counted as a false observation.
    """
    if min_pixels < 1 or tolerance_px < 0:
        raise ValueError("Invalid component area or matching tolerance")
    pred, gt, valid = (np.asarray(x, dtype=bool) for x in (prediction, target, roi))
    if pred.shape != gt.shape or pred.shape != valid.shape:
        raise ValueError("Prediction, reference and ROI shapes differ")
    pred, gt = pred & valid, gt & valid
    labels, count = label(pred, structure=np.ones((3, 3), dtype=bool))
    if count == 0:
        return 0
    areas = np.bincount(labels.ravel(), minlength=count + 1)
    candidates = areas >= min_pixels
    candidates[0] = False
    if gt.any():
        near = (distance_transform_edt(~gt) <= tolerance_px) & valid
        candidates[np.unique(labels[near])] = False
    return int(candidates.sum())
