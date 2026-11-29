"""Reference rendering must not paint unsupported pixels along a guide."""

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))
spec = importlib.util.spec_from_file_location("reference_renderer", TOOLS / "annotate_crack_references.py")
renderer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)
sys.path.pop(0)


def test_a_visual_guide_does_not_paint_a_featureless_image():
    mask = renderer.contrast_supported_path([(2, 10), (20, 10)],
                                           np.zeros((24, 24)), max_radius=3)
    assert not mask.any()


def test_visible_dark_band_is_kept_but_unsupported_gap_is_not_bridged():
    ridge = np.zeros((24, 24))
    ridge[10:12, 2:9] = 20
    ridge[10:12, 13:21] = 20
    mask = renderer.contrast_supported_path([(2, 11), (20, 11)], ridge, max_radius=2)
    assert (mask[10:12, 2:9] == 255).all()
    assert (mask[10:12, 13:21] == 255).all()
    assert not mask[:, 9:13].any()
    assert not mask[ridge == 0].any()


def test_nearby_dark_spot_without_contact_with_reviewed_path_is_excluded():
    ridge = np.zeros((24, 24))
    ridge[10, 2:9] = 20
    ridge[12, 15:19] = 30
    mask = renderer.contrast_supported_path([(2, 10), (20, 10)], ridge, max_radius=3)
    assert (mask[10, 2:9] == 255).all()
    assert not mask[12, 15:19].any()


def test_unbounded_width_is_rejected():
    with pytest.raises(ValueError, match="settings"):
        renderer.contrast_supported_path([(2, 10), (20, 10)],
                                        np.ones((24, 24)), max_radius=100)
