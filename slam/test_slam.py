import csv
import json

import cv2
import numpy as np
import pytest

from .geometry import Camera, decode_pose, estimate, inverse, transform, triangulate
from .io import image_path, run
from .map import FrozenMap
from .optimization import Edge, bundle_adjust, relax_graph
from .tracker import Frame, Landmark

CAM = Camera(320, 240, 220.0, 221.0, 159.5, 119.5, 1000.0)


def synthetic_view(points, pose, descriptors):
    xyz = transform(inverse(pose), points)
    return Frame(
        0,
        CAM.project(xyz),
        descriptors.copy(),
        xyz,
        np.arange(len(xyz)),
        np.zeros(1024),
        pose.copy(),
    )


def scene():
    rng = np.random.default_rng(27)
    points = rng.uniform([-1.15, -0.78, 2.25], [1.2, 0.82, 4.0], (100, 3))
    desc = rng.integers(0, 255, (len(points), 32), dtype=np.uint8)
    return points, desc


def test_geometry_outliers_and_degeneracy():
    p, descriptors = scene()
    pose = decode_pose([0.02, -0.09, 0.07, 0.31, -0.04, 0.05])
    a, b = (
        synthetic_view(p, np.eye(4), descriptors),
        synthetic_view(p, pose, descriptors),
    )
    np.testing.assert_allclose(CAM.unproject(a.uv, a.xyz[:, 2]), p, atol=1e-12)
    np.testing.assert_allclose(triangulate(CAM, pose, a.uv, b.uv), p, atol=1e-10)
    assert not np.isfinite(triangulate(CAM, np.eye(4), a.uv, a.uv)).any()
    b.uv[:21] = b.uv[:21][::-1]
    relation = estimate(CAM, a, b, strict=True)
    assert relation is not None and 74 <= len(relation.ref) <= 81
    np.testing.assert_allclose(relation.ref_from_current, pose, atol=5e-3)
    b.uv[:] = [51, 60]
    assert estimate(CAM, a, b, strict=True) is None


def test_bundle_adjustment_metric_gauge_and_graph():
    p, desc = scene()
    a = synthetic_view(p, np.eye(4), desc)
    true_pose = decode_pose([0.0, 0.01, 0.0, 0.2, 0.0, 0.0])
    b = synthetic_view(p, true_pose, desc)
    b.pose = decode_pose([0.0, 0.025, 0.0, 0.24, 0.01, 0.0])
    landmarks = [Landmark(a, x.copy(), 2) for x in p]
    adjustment = bundle_adjust(CAM, [a, b], landmarks)
    assert adjustment[3] < adjustment[2] * 0.55
    assert np.linalg.norm(true_pose[:3, 3] - b.pose[:3, 3]) < 0.025
    np.testing.assert_array_equal(a.pose, np.eye(4))
    c = synthetic_view(p, np.eye(4), desc)
    c.pose[0, 3] = 0.18
    edges = [
        Edge(0, 1, b.pose.copy()),
        Edge(1, 2, inverse(b.pose) @ c.pose),
        Edge(0, 2, np.eye(4), True),
    ]
    relax_graph([a, b, c], edges)
    assert np.linalg.norm(c.pose[:3, 3]) < 0.07


def test_recorded_revisit_with_interruption(tmp_path):
    folder = tmp_path / "observations"
    folder.mkdir()
    (folder / "calibration.json").write_text(json.dumps(CAM.__dict__))
    rng = np.random.default_rng(9)
    wall = rng.integers(0, 256, (240, 700), np.uint8)
    wall = cv2.GaussianBlur(wall, (3, 3), 0.6)
    depth = np.full((240, 320), 2200, np.uint16)
    assert cv2.imwrite(str(folder / "depth.png"), depth)
    offsets = list(range(0, 141, 10)) + list(range(130, -1, -10))
    with (folder / "frames.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("capture_ns", "delivery_ns", "rgb", "depth"))
        for i, offset in enumerate(offsets):
            stamp = i * 300_000_000
            name = f"{i}.png"
            assert cv2.imwrite(str(folder / name), wall[:, offset : offset + 320])
            writer.writerow(
                (
                    stamp,
                    stamp + 500_000,
                    name if i != 16 else "",
                    "depth.png" if i != 16 else "",
                )
            )
    dst = tmp_path / "estimate"
    result = run(folder, dst, keyframe_distance=0.085)
    assert result["valid"] == len(offsets) - 1 and result["states"]["relocalized"] >= 1
    assert result["loop_closures"] > 0 and result["bundle_adjustments"] > 0
    poses = np.atleast_2d(np.loadtxt(dst / "trajectory.csv", delimiter=",", skiprows=1))
    ref = np.array(
        [offsets[round(stamp / 300_000_000)] * 0.01 for stamp in poses[:, 0]]
    )
    assert np.max(np.abs(poses[:, 1] - ref)) < 0.07
    assert np.max(np.abs(poses[:, 2:4])) < 0.07
    assert result["states"]["lost"] == 1
    with np.load(dst / "map.npz", allow_pickle=False) as saved:
        assert (
            saved["keyframes"] == result["keyframes"]
            and saved["0_descriptors"].shape[1] == 32
        )
    frozen = FrozenMap(dst / "map.npz", CAM)
    # A fresh observation at a camera offset absent from the training frames.
    position, _, inliers = frozen.locate(0, wall[:, 55:375], depth)
    assert abs(position[0, 3] - 0.55) < 0.045 and inliers >= 16
    assert frozen.locate(1, np.zeros_like(depth, dtype=np.uint8), depth) is None
    with pytest.raises(ValueError):
        run(folder, dst)
    with pytest.raises(ValueError):
        image_path(folder, "../reference/trajectory.csv")
