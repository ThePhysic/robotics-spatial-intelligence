import csv
import json

import cv2
import numpy as np
import pytest

from .experiments import alternate_inputs
from .geometry import Camera, decode_pose, estimate, inverse, transform, triangulate
from .io import HEADERS, image_path, pose_row, run
from .loop_validation import evaluate
from .map import FrozenMap
from .optimization import Edge, bundle_adjust, relax_graph
from .tracker import Frame, Landmark, Tracker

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


def test_registration_preserves_measured_depth_and_established_associations():
    points, desc = scene()
    a = synthetic_view(points, np.eye(4), desc)
    b = synthetic_view(points, decode_pose([0, 0, 0, 0.25, 0, 0]), desc)
    tracker = Tracker(CAM)
    # Preserve mapped features from an earlier tracking reference with and without depth.
    tracker.landmarks = [Landmark(b, b.xyz[j].copy()) for j in (1, 50)]
    a.ids[:] = b.ids[:] = -1
    a.xyz[1:50] = np.nan
    b.xyz[1:50] = np.nan
    b.ids[1] = 0
    b.ids[50] = 1
    tracker.register(b, a)
    assert b.ids[1] == 0 and b.ids[50] == 1 and a.ids[1] == -1
    assert np.isnan(a.xyz[1:50]).all() and np.isnan(b.xyz[1:50]).all()
    assert np.all(a.ids[2:50] >= 0)
    np.testing.assert_array_equal(a.ids[2:50], b.ids[2:50])
    for j in range(2, 50):
        np.testing.assert_allclose(
            tracker.landmarks[a.ids[j]].position(), points[j], atol=1e-9
        )


def test_bundle_adjustment_requires_scale_and_an_observed_anchor():
    points, desc = scene()
    a = synthetic_view(points, np.eye(4), desc)
    b = synthetic_view(points, decode_pose([0, 0, 0, 0.25, 0, 0]), desc)
    landmarks = [Landmark(a, point.copy()) for point in points]
    anchor = synthetic_view(points, np.eye(4), desc)
    anchor.ids[:] = -1
    assert bundle_adjust(CAM, [anchor, a, b], landmarks) is None
    a.xyz[:] = b.xyz[:] = np.nan
    assert bundle_adjust(CAM, [a, b], landmarks) is None


def test_keyframe_registration_rejects_rotational_disagreement():
    points, desc = scene()
    a = synthetic_view(points, np.eye(4), desc)
    b = synthetic_view(points, decode_pose([0, 0, 0, 0.25, 0, 0]), desc)
    tracker = Tracker(CAM)
    tracker.landmarks = [Landmark(a, point.copy()) for point in points]
    b.ids[:] = -1
    # The image supports a pure translation, but the accepted recovery pose faces elsewhere.
    b.pose = decode_pose([0, 0, 0.7, 0.25, 0, 0])
    tracker.register(b, a)
    assert np.all(b.ids >= len(points))


def test_invalid_input_can_be_corrected_at_same_timestamp():
    tracker = Tracker(CAM)
    bad = np.empty((2, 2), np.uint8)
    with pytest.raises(ValueError, match="gray image"):
        tracker.update(42, bad, bad)
    with pytest.raises(TypeError, match="integer nanoseconds"):
        tracker.update(float("nan"))
    assert tracker.update(42)[0] == "lost"
    with pytest.raises(ValueError, match="strictly increasing"):
        tracker.update(42)
    with pytest.raises(ValueError, match="pixel counts"):
        Camera(**{**CAM.__dict__, "width": float("nan")})
    with pytest.raises(ValueError, match="keyframe distance"):
        Tracker(CAM, keyframe_distance=float("nan"))


def test_saved_map_validates_pose_and_completion(tmp_path):
    points, desc = scene()
    frame = synthetic_view(points, np.eye(4), desc)
    fields = {f"0_{k}": v for k, v in vars(frame).items()}
    path = tmp_path / "map.npz"
    fields["0_pose"][0, 0] = -1
    np.savez(path, schema=1, keyframes=1, intrinsics=CAM.matrix, **fields)
    with pytest.raises(ValueError, match="invalid keyframe"):
        FrozenMap(path, CAM)
    (tmp_path / "INCOMPLETE").touch()
    with pytest.raises(ValueError, match="incomplete"):
        FrozenMap(path, CAM)


def test_loop_recall_requires_the_matched_reference_to_be_a_close_revisit(tmp_path):
    session, estimate_dir = tmp_path / "session", tmp_path / "estimate"
    reference = session / "reference"
    reference.mkdir(parents=True)
    estimate_dir.mkdir()
    seconds = 1_000_000_000
    xs = [0.0, 2.0, 3.0, 2.0, 1.0, 0.2]
    trajectory = [
        pose_row(i * seconds, decode_pose([0, 0, 0, x, 0, 0])) for i, x in enumerate(xs)
    ]

    def write(path, header, rows):
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)

    write(reference / "trajectory.csv", HEADERS["trajectory"], trajectory)
    write(estimate_dir / "keyframes.csv", HEADERS["keyframes"], trajectory)
    # Both relative poses are accurate. Only the match against time zero is a close revisit.
    for matched, expected_recall in [(1, 0.0), (0, 1.0)]:
        row = (
            5 * seconds,
            matched * seconds,
            22,
            0,
            0,
            xs[5] - xs[matched],
            0,
            0,
            0,
            0,
            0,
            1,
        )
        write(estimate_dir / "loops.csv", HEADERS["loops"], [row])
        report = evaluate(session, estimate_dir)
        assert report["precision"] == 1 and report["revisit_keyframes"] == 1
        assert report["revisit_keyframe_recall"] == expected_recall


def test_fault_window_handles_identical_input_paths_at_different_times(tmp_path):
    source = tmp_path / "observations"
    source.mkdir()
    (source / "calibration.json").write_text(json.dumps(CAM.__dict__))
    raw = np.full((CAM.height, CAM.width), 200, dtype=np.uint8)
    assert cv2.imwrite(str(source / "rgb.png"), raw)
    assert cv2.imwrite(str(source / "depth.png"), raw.astype(np.uint16))
    (source / "frames.csv").write_text(
        "capture_ns,delivery_ns,rgb,depth\n0,0,rgb.png,depth.png\n"
        "7000000000,7000000000,rgb.png,depth.png\n"
    )
    destination = tmp_path / "blurred"
    alternate_inputs(source, destination, "lighting_and_blur")
    with (destination / "frames.csv").open() as stream:
        before, during = list(csv.DictReader(stream))
    assert before["depth"] == during["depth"]
    for row, expected in [(before, 200), (during, 70)]:
        pixels = cv2.imread(str(destination / row["rgb"]), cv2.IMREAD_GRAYSCALE)
        np.testing.assert_array_equal(pixels, np.full_like(raw, expected))
    with pytest.raises(ValueError, match="separate"):
        run(source, tmp_path)
    assert not (tmp_path / "INCOMPLETE").exists()
