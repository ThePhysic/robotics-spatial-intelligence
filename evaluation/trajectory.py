"""Metric trajectory scoring with bounded reference interpolation."""

import argparse
import bisect
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .data import POSE, read_csv, read_frames, require_finalized

LOCALIZED = {"tracking", "degraded", "relocalized"}


def validate_states(states, schedule, pose_times):
    if [int(s["capture_ns"]) for s in states] != schedule:
        raise ValueError("tracking states disagree with the acquisition timeline")
    if any(
        s["state"] not in LOCALIZED | {"initializing", "lost", "missing"}
        for s in states
    ):
        raise ValueError("unknown tracking state")
    supported = {int(s["capture_ns"]) for s in states if s["state"] in LOCALIZED}
    if supported != set(pose_times):
        raise ValueError("tracking states disagree with emitted poses")


def poses(path):
    result = {}
    for row in read_csv(path):
        t = int(row["capture_ns"])
        v = np.array([float(row[k]) for k in POSE[1:]])
        if (
            t in result
            or not np.isfinite(v).all()
            or abs(np.linalg.norm(v[3:]) - 1) > 0.01
        ):
            raise ValueError(f"invalid or duplicate pose at {t} in {path}")
        p = np.eye(4)
        p[:3, :3] = Rotation.from_quat(v[3:]).as_matrix()
        p[:3, 3] = v[:3]
        result[t] = p
    return result


def interpolate(ref, stamps, t, max_gap=50_000_000):
    if t in ref:
        return ref[t]
    j = bisect.bisect_left(stamps, t)
    if j == 0 or j == len(stamps):
        return None
    a, b = stamps[j - 1 : j + 1]
    if b - a > max_gap:
        return None
    w = (t - a) / (b - a)
    pose = np.eye(4)
    pose[:3, :3] = Slerp(
        [0.0, 1.0], Rotation.from_matrix([ref[a][:3, :3], ref[b][:3, :3]])
    )(w).as_matrix()
    pose[:3, 3] = (1 - w) * ref[a][:3, 3] + w * ref[b][:3, 3]
    return pose


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else None


def rigid_alignment(src, dst):
    x, y = src.mean(axis=0), dst.mean(axis=0)
    u, _, vt = np.linalg.svd((src - x).T @ (dst - y))
    rot = vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    return rot, y - rot @ x


def score(session, estimate):
    require_finalized(session, session / "observations", estimate.parent)
    frames = read_frames(session / "observations")
    expected = [int(r["capture_ns"]) for r in frames]
    ref = poses(session / "reference/trajectory.csv")
    est = poses(estimate)
    paired = {int(r["capture_ns"]) for r in frames if r["rgb"] and r["depth"]}
    if not est.keys() <= paired:
        raise ValueError("estimate timestamp lacks a scheduled RGB-D pair")
    clocks = sorted(ref)
    matched = {
        t: p for t in sorted(est) if (p := interpolate(ref, clocks, t)) is not None
    }
    intervals = []
    for index, t in enumerate(expected):
        if t not in est:
            if index == 0 or expected[index - 1] in est:
                intervals.append([t, t])
            intervals[-1][1] = t
    result = {
        "scheduled": len(expected),
        "estimated": len(est),
        "coverage": len(est) / len(expected),
        "reference_matches": len(matched),
        "untracked_intervals_ns": intervals,
        "ate_se3_rmse_m": None,
        "ate_first_pose_rmse_m": None,
        "rpe_1s_translation_rmse_m": None,
        "rpe_1s_rotation_rmse_deg": None,
        "rpe_pairs": 0,
    }
    metadata = session / "dataset.json"
    marker_reference = (
        metadata.exists() and json.loads(metadata.read_text())["family"] == "bonn"
    )
    if marker_reference:
        result["orientation_reference"] = (
            "Aligned camera and marker positions only. An unverified marker-to-camera "
            "extrinsic leaves a possible position offset and precludes optical pose errors."
        )
    if not matched:
        return result
    times = list(matched)
    x = np.stack([est[t][:3, 3] for t in times])
    y = np.stack([matched[t][:3, 3] for t in times])
    if (
        len(times) >= 3
        and min(np.linalg.matrix_rank(z - z.mean(axis=0), tol=1e-8) for z in (x, y))
        >= 2
    ):
        rot, tr = rigid_alignment(x, y)
        result["ate_se3_rmse_m"] = rms(np.linalg.norm(x @ rot.T + tr - y, axis=1))
    if marker_reference:
        return result
    first = matched[times[0]] @ np.linalg.inv(est[times[0]])
    result["ate_first_pose_rmse_m"] = rms(
        np.linalg.norm(x @ first[:3, :3].T + first[:3, 3] - y, axis=1)
    )
    lengths, angles = [], []
    for t in times:
        target = t + 1_000_000_000
        j = bisect.bisect_left(times, target)
        s = min(times[max(0, j - 1) : j + 1], key=lambda v: abs(v - target))
        if abs(s - target) > 50_000_000:
            continue
        actual = np.linalg.solve(matched[t], matched[s])
        predicted = np.linalg.solve(est[t], est[s])
        error = np.linalg.solve(actual, predicted)
        lengths.append(np.linalg.norm(error[:3, 3]))
        angles.append(np.rad2deg(Rotation.from_matrix(error[:3, :3]).magnitude()))
    result.update(
        rpe_1s_translation_rmse_m=rms(lengths),
        rpe_1s_rotation_rmse_deg=rms(angles),
        rpe_pairs=len(angles),
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("estimate", type=Path)
    a = parser.parse_args()
    print(json.dumps(score(a.session, a.estimate), indent=2, allow_nan=False))
