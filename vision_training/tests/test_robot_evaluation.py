import numpy as np
import pytest

from crackseg.robot_evaluation import coverage_windows, false_components, pixel_counts, pixel_scores


def test_sparse_frames_exclude_unobserved_distance():
    starts, ends, distance, eligible = coverage_windows(
        [2, 10], [0, 12], [0, 24], window_s=1)
    np.testing.assert_allclose(starts, [1.5, 9.5])
    np.testing.assert_allclose(ends, [2.5, 10.5])
    np.testing.assert_allclose(distance, [2, 2])
    assert eligible.all() and distance.sum() == 4


def test_overlapping_windows_partition_distance():
    starts, ends, distance, _ = coverage_windows([2, 2.5], [0, 5], [0, 5])
    assert ends[0] == starts[1] == 2.25
    assert distance.sum() == pytest.approx(1.5)


def test_stationary_window_is_ineligible():
    _, _, distance, eligible = coverage_windows([1, 3], [0, 2, 4], [0, 0, 2])
    np.testing.assert_allclose(distance, [0, 1])
    assert eligible.tolist() == [False, True]


def test_missing_trajectory_coverage_is_rejected():
    with pytest.raises(ValueError, match="cover"):
        coverage_windows([0, 3], [1, 4], [0, 3])


def test_roi_is_applied_to_pixels_and_components():
    pred = np.zeros((8, 8), bool)
    pred[0:2, 0:2] = True
    pred[5:7, 5:7] = True
    gt = np.zeros_like(pred)
    gt[0:2, 0:2] = True
    roi = np.ones_like(pred)
    roi[4:] = False
    assert pixel_counts(pred, gt, roi) == {"tp": 4, "fp": 0, "fn": 0}
    assert pixel_scores(pixel_counts(pred, gt, roi)) == {"dice": 1, "iou": 1}
    assert false_components(pred, gt, roi, min_pixels=4, tolerance_px=0) == 0


def test_component_area_and_reference_tolerance():
    pred = np.zeros((20, 20), bool)
    pred[1:3, 1:3] = True
    pred[10:12, 10:12] = True
    pred[17, 17] = True
    gt = np.zeros_like(pred)
    gt[1:3, 4] = True
    roi = np.ones_like(pred)
    assert false_components(pred, gt, roi, min_pixels=4, tolerance_px=2) == 1
    assert false_components(pred, gt, roi, min_pixels=4, tolerance_px=0) == 2
    assert pixel_scores({"tp": 0, "fp": 8, "fn": 0}) == {"dice": None, "iou": None}
