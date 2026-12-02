import numpy as np
import pytest

from .calibrate import calibrate
from .calibration_check import check, views
from .fit_mount import fit
from .mount import Mount
from .sync import PairBuffer


def test_pair_order_and_duplicate_depth():
    sync = PairBuffer(5, 2)
    assert sync.push("depth", 104, "a") is None
    assert sync.push("rgb", 100, "b") == (100, 4, "b", "a")
    assert sync.push("depth", 104, "duplicate") is None
    sync.push("depth", 102, "late")
    sync.push("rgb", 105, "next")
    assert sync.push("depth", 108, "new") == (105, 3, "next", "new")
    assert sync.dropped == 2


def test_capacity_oldest_and_exact_tolerance():
    sync = PairBuffer(0, 2)
    for t in [22, 21, 23]:
        sync.push("rgb", t, t)
    assert set(sync.streams["rgb"]) == {22, 23}
    sync.push("depth", 21, "old")
    assert sync.push("depth", 23, "paired") == (23, 0, 23, "paired")
    assert not sync.streams["rgb"] and not sync.streams["depth"]
    sync.advance(30)
    assert sync.push("rgb", 30, "already missing") is None
    assert sync.dropped == 4


def test_rendered_calibration_and_duplicate_view(tmp_path):
    result = check()
    assert max(abs(v) for v in result["error_px"].values()) < 4
    files, _, settings = views(tmp_path)
    with pytest.raises(ValueError, match="duplicate"):
        calibrate([files[0]] * 5, *settings)
    with pytest.raises(ValueError, match="five"):
        calibrate(files[:3], *settings)


def test_mount_field_order():
    data = {
        "parent_frame": "body",
        "child_frame": "optical",
        "translation_m": [0, 0, 0.51],
        "quaternion_xyzw": [-0.5, 0.5, -0.5, 0.5],
    }
    mount = Mount(data)
    np.testing.assert_allclose(mount.body_from_optical[:3, 2], [1, 0, 0])
    np.testing.assert_allclose(mount.body_from_optical[:3, 0], [0, -1, 0])
    np.testing.assert_allclose(
        mount.optical_from_body @ mount.body_from_optical, np.eye(4), atol=1e-12
    )
    with pytest.raises(ValueError):
        Mount(dict(data, quaternion_xyzw=[0.1, 0.1, 0.1, 0.1]))


def test_surveyed_mount_robust_to_one_misidentified_point():
    mount = Mount(
        {
            "parent_frame": "body",
            "child_frame": "camera",
            "translation_m": [0.12, -0.05, 0.51],
            "quaternion_xyzw": [-0.5, 0.5, -0.5, 0.5],
        }
    )
    optical = np.random.default_rng(41873).uniform(
        [-0.4, -0.25, 0.8], [0.4, 0.25, 2.5], (24, 3)
    )
    points = (
        optical @ mount.body_from_optical[:3, :3].T + mount.body_from_optical[:3, 3]
    )
    pixels = optical[:, :2] / optical[:, 2:] * [570.0, 585.0] + [315.0, 242.0]
    pixels[0] += [55, -30]
    survey = {
        "parent_frame": "body",
        "child_frame": "camera",
        "body_points_m": points,
        "image_uv_px": pixels,
    }
    result = fit({"fx": 570, "fy": 585, "cx": 315, "cy": 242}, survey)
    assert 0 not in result["inlier_indices"]
    np.testing.assert_allclose(
        Mount(result).body_from_optical, mount.body_from_optical, atol=1e-6
    )
