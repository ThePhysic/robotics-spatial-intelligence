"""Compare recorded sensor timing and localization across the indoor simulation, TUM and Bonn."""

import argparse
import hashlib
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .data import read_csv
from .trajectory import interpolate, poses, score


def distribution(values):
    if not len(values):
        return None
    x = np.asarray(values, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("non-finite timing sample")
    return {
        "count": len(x),
        "median": float(np.median(x)),
        "p95": float(np.percentile(x, 95)),
        "max": float(np.max(x)),
    }


def cadence(stamps):
    if any(b <= a for a, b in pairwise(stamps)):
        raise ValueError("acquisitions must be unique and increasing")
    if len(stamps) < 2:
        return {
            "samples": len(stamps),
            "duration_s": None,
            "hz": None,
            "interval_ms": None,
        }
    delta = np.diff(np.array(stamps, dtype=np.int64))
    duration = (stamps[-1] - stamps[0]) * 1e-9
    return {
        "samples": len(stamps),
        "duration_s": duration,
        "hz": (len(stamps) - 1) / duration,
        "interval_ms": distribution(delta / 1e6),
    }


def timing(frames, meta, association):
    stamps = [int(r["capture_ns"]) for r in frames]
    valid = [r for r in frames if r["rgb"] and r["depth"]]
    captures = [int(r["capture_ns"]) for r in valid]
    result = {
        "selected_acquisitions": cadence(stamps),
        "usable_pairs": cadence(captures),
        "unpaired_acquisitions": len(stamps) - len(captures),
    }
    if meta is None:
        offsets = np.zeros(len(valid))
        delays = [(int(r["delivery_ns"]) - int(r["capture_ns"])) / 1e6 for r in valid]
        if any(d < 0 for d in delays):
            raise ValueError("delivery precedes capture")
        result.update(
            source_rgb_hz=result["selected_acquisitions"]["hz"],
            original_rgb_slots=len(frames),
            selected_stride=1,
            skew_source="shared capture event for aligned simulator RGB and depth",
            capture_to_delivery_ms=distribution(delays),
        )
    else:
        mapped = {int(r["capture_ns"]): r for r in association}
        if set(mapped) != set(captures) or len(mapped) != len(association):
            raise ValueError(
                "synchronizer associations must match usable RGB-D pairs exactly"
            )
        offsets = [(int(mapped[t]["depth_ns"]) - t) / 1e6 for t in captures]
        if any(
            int(mapped[t]["depth_ns"]) - t != int(mapped[t]["offset_ns"])
            for t in captures
        ):
            raise ValueError(
                "saved depth-minus-RGB offset disagrees with source timestamps"
            )
        if meta["selected"] != len(stamps) or meta["paired"] != len(valid):
            raise ValueError("prepared dataset metadata disagrees with manifest")
        # Both selected sequences retain the original first and last RGB exposure.
        # Check this condition before dividing original frame count by the observed span.
        n, stride = meta["rgb_frames"], meta["stride"]
        if stride < 1 or len(stamps) != len(range(0, n, stride)):
            raise ValueError("selection count disagrees with source stride")
        raw_hz = None
        if n > 1 and (n - 1) % stride == 0:
            raw_hz = (n - 1) / result["selected_acquisitions"]["duration_s"]
        result.update(
            source_rgb_hz=raw_hz,
            original_rgb_slots=n,
            selected_stride=stride,
            skew_source="depth timestamp minus RGB timestamp on selected matched pairs",
            capture_to_delivery_ms=None,
        )
    result["signed_depth_minus_rgb_ms"] = distribution(offsets)
    result["absolute_rgb_depth_skew_ms"] = distribution(np.abs(offsets))
    return result


def reference_motion(session, stamps):
    ref = poses(session / "reference" / "trajectory.csv")
    clocks = sorted(ref)
    points = [interpolate(ref, clocks, t) for t in stamps]
    traveled = angle = duration = 0.0
    segments = 0
    for i in range(1, len(points)):
        if points[i - 1] is None or points[i] is None:
            continue
        dt = (stamps[i] - stamps[i - 1]) / 1e9
        if dt > 0.5:
            continue
        delta = np.linalg.solve(points[i - 1], points[i])
        traveled += np.linalg.norm(delta[:3, 3])
        angle += np.rad2deg(Rotation.from_matrix(delta[:3, :3]).magnitude())
        duration += dt
        segments += 1
    return {
        "interpolated_samples": sum(p is not None for p in points),
        "covered_segments": segments,
        "covered_segment_time_s": duration,
        "sum_translation_m": float(traveled),
        "sum_rotation_deg": float(angle),
        "mean_speed_mps": float(traveled / duration) if duration else None,
    }


def compare_session(session, estimate):
    if (estimate / "INCOMPLETE").exists():
        raise ValueError("estimate is incomplete")
    observations = session / "observations"
    frames = read_csv(observations / "frames.csv")
    stamps = [int(r["capture_ns"]) for r in frames]
    meta_file = session / "dataset.json"
    meta = json.loads(meta_file.read_text()) if meta_file.is_file() else None
    if meta is None and not (session / "scenario.cfg").is_file():
        raise ValueError("unrecognized session metadata")
    association = read_csv(observations / "association.csv") if meta else []
    camera = json.loads((observations / "calibration.json").read_text())
    clocks = timing(frames, meta, association)
    traj = estimate / "trajectory.csv"
    metrics = score(session, traj)
    valid_stamps = poses(traj).keys()
    paired = {int(r["capture_ns"]) for r in frames if r["rgb"] and r["depth"]}
    if not valid_stamps <= paired:
        raise ValueError("estimate published for missing sensor pair")
    states = read_csv(estimate / "states.csv")
    if [int(r["capture_ns"]) for r in states] != stamps:
        raise ValueError("state trace differs from the acquisition timeline")
    compute = [
        float(r["processing_ms"])
        for r in states
        if int(r["capture_ns"]) in valid_stamps
    ]
    unlocalized = paired - valid_stamps
    failed = [
        float(r["processing_ms"]) for r in states if int(r["capture_ns"]) in unlocalized
    ]
    files = {
        "observations/frames.csv": observations / "frames.csv",
        "observations/calibration.json": observations / "calibration.json",
        "reference/trajectory.csv": session / "reference" / "trajectory.csv",
        "estimate/trajectory.csv": traj,
        "estimate/states.csv": estimate / "states.csv",
    }
    if meta:
        files["observations/association.csv"] = observations / "association.csv"
        files["dataset.json"] = meta_file
    else:
        files["scenario.cfg"] = session / "scenario.cfg"
    return {
        "sequence": meta["sequence"] if meta else "seeded indoor ground loop",
        "calibration": camera,
        "timing": clocks,
        "reference_motion": reference_motion(session, stamps),
        "replay_decode_through_return_valid_pose_ms": distribution(compute),
        "replay_decode_through_return_failed_pair_ms": distribution(failed),
        "physical_capture_to_live_pose_ms": None,
        "paired_without_pose": len(unlocalized),
        "localization": metrics,
        "input_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in files.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulation", type=Path)
    parser.add_argument("tum", type=Path)
    parser.add_argument("bonn", type=Path)
    parser.add_argument("--tum-estimate", type=Path)
    parser.add_argument("--bonn-estimate", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {
        "protocol": "Complete selected acquisition timelines; rates use first-to-last exposure intervals. "
        "Estimator time uses workstation monotonic time around decode through return on replay. "
        "No sensor transport or queueing boundary in the public archives. "
        "Reference motion sums at selected acquisitions, skipping unavailable references or gaps >0.5s.",
        "simulation": compare_session(args.simulation, args.simulation / "estimate"),
        "tum": compare_session(args.tum, args.tum_estimate or args.tum / "estimate"),
        "bonn": compare_session(
            args.bonn, args.bonn_estimate or args.bonn / "estimate"
        ),
    }
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")
