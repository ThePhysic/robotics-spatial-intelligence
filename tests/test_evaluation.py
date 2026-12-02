import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from evaluation.data import FRAMES, POSE, associate, image_path, table, timed
from evaluation.trajectory import interpolate, rigid_alignment, score
from integrations.agent import execute, observe
from integrations.p3 import export


def test_association_resolves_competing_and_out_of_order_times():
    assert associate([12, 10, 17, 30], [14, 10], 3) == {10: 10, 12: 14}
    assert associate([20], [19, 21], 1) == {20: 19}


def test_motion_capture_rounded_stamps(tmp_path):
    path = tmp_path / "groundtruth.txt"
    path.write_text("# comment\n10.000000001 a\n10.000000001 b\n")
    assert timed(path, keep_first=True) == {10_000_000_001: ["a"]}
    with pytest.raises(ValueError):
        timed(path)


def test_finite_gap_and_rotation_interpolation():
    a, b = np.eye(4), np.eye(4)
    b[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    b[0, 3] = 2
    ref = {10: a, 30: b}
    assert interpolate(ref, [10, 30], 9) is None
    assert interpolate(ref, [10, 30], 20, max_gap=19) is None
    half = interpolate(ref, [10, 30], 20, max_gap=20)
    assert half[0, 3] == 1
    assert Rotation.from_matrix(half[:3, :3]).magnitude() == pytest.approx(np.pi / 4)


def test_global_alignment_is_proper_and_preserves_scale():
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    r = Rotation.from_euler("y", 0.75).as_matrix()
    y = x @ r.T + [4, 1, 2]
    fitted, t = rigid_alignment(x, y)
    np.testing.assert_allclose(x @ fitted.T + t, y, atol=1e-10)
    fitted, _ = rigid_alignment(-x, y)
    assert np.linalg.det(fitted) == pytest.approx(1)


def fixture(tmp):
    obs = tmp / "observations"
    obs.mkdir()
    ref = tmp / "reference"
    ref.mkdir()
    estimate = tmp / "estimate"
    estimate.mkdir()
    rows = [
        [i * 1_000_000_000, *p, 0, 0, 0, 1]
        for i, p in enumerate([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    ]
    table(ref / "trajectory.csv", POSE, rows)
    table(estimate / "online.csv", POSE, [r for i, r in enumerate(rows) if i != 2])
    table(estimate / "keyframes.csv", POSE, [rows[0]])
    table(
        estimate / "states.csv",
        ["capture_ns", "state"],
        [(r[0], "lost" if i == 2 else "tracking") for i, r in enumerate(rows)],
    )
    table(
        obs / "frames.csv",
        FRAMES,
        [
            (r[0], r[0], "im.png" if i != 2 else "", "z.png" if i != 2 else "")
            for i, r in enumerate(rows)
        ],
    )
    return obs


def test_trajectory_losses_and_agent_observation(tmp_path):
    fixture(tmp_path)
    scored = score(tmp_path, tmp_path / "estimate/online.csv")
    assert scored["coverage"] == 0.75 and scored["rpe_pairs"] == 1
    assert scored["ate_se3_rmse_m"] < 1e-12
    assert scored["untracked_intervals_ns"] == [[2 * 10**9, 2 * 10**9]]
    assert observe(tmp_path, 2 * 10**9)["pose"] is None
    assert observe(tmp_path, -1)["camera"] is None


def test_export_preserves_sensor_times_and_gaps(tmp_path):
    obs = fixture(tmp_path)
    (obs / "im.png").write_bytes(b"color")
    (obs / "z.png").write_bytes(b"depth")
    (obs / "calibration.json").write_text("{}")
    bundle = tmp_path / "export"
    assert export(obs, bundle)["exposures"] == 3
    rows = [
        json.loads(s)
        for s in (bundle / "work/tum-sensors.jsonl").read_text().splitlines()
    ]
    assert [r["relative_s"] for r in rows] == [0, 1, 3]
    assert all((bundle / r["rgb_path"]).read_bytes() == b"color" for r in rows)
    with pytest.raises(ValueError):
        image_path(obs, "../reference/trajectory.csv")
    with pytest.raises(ValueError):
        execute(Path("invalid"), tmp_path / "run", "advance", 9)


@pytest.mark.parametrize("marker_in", ["session", "observations"])
def test_incomplete_sensor_input_creates_no_derived_output(tmp_path, marker_in):
    from evaluation.baseline import run as baseline
    from slam.io import run as track

    obs = fixture(tmp_path)
    marker = (tmp_path if marker_in == "session" else obs) / "INCOMPLETE"
    marker.touch()
    for name, consumer in (("slam", track), ("opencv", baseline), ("p3", export)):
        dest = tmp_path / name
        with pytest.raises(ValueError, match="incomplete source"):
            consumer(obs, dest)
        assert not dest.exists()
    with pytest.raises(ValueError, match="incomplete source"):
        score(tmp_path, tmp_path / "estimate/online.csv")


def test_incomplete_estimate_excluded_from_scoring(tmp_path):
    fixture(tmp_path)
    (tmp_path / "estimate/INCOMPLETE").touch()
    with pytest.raises(ValueError, match="incomplete source"):
        score(tmp_path, tmp_path / "estimate/online.csv")
