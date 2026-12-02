"""Observation adapter, incremental diagnostics, trajectory and sparse-map serialization."""

import csv
import json
import os
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import Camera, inverse
from .tracker import Tracker

POSE = ("capture_ns", "tx", "ty", "tz", "qx", "qy", "qz", "qw")
HEADERS = {
    "trajectory": POSE,
    "online": POSE,
    "keyframes": POSE,
    "states": (
        "capture_ns",
        "state",
        "features",
        "matches",
        "inliers",
        "keyframes",
        "landmarks",
        "reprojection_px",
        "processing_ms",
    ),
    "tracks": ("capture_ns", "u", "v", "landmark_id"),
    "landmarks": ("id", "x", "y", "z", "observations", "first_ns"),
    "loops": (
        "capture_ns",
        "matched_ns",
        "inliers",
        "reprojection_px",
        "pose_correction_m",
        "matched_tx",
        "matched_ty",
        "matched_tz",
        "matched_qx",
        "matched_qy",
        "matched_qz",
        "matched_qw",
    ),
    "optimization": (
        "capture_ns",
        "landmarks",
        "observations",
        "before_px",
        "after_px",
        "runtime_ms",
    ),
    "recognition": ("capture_ns", "purpose", "candidate_count", "verified"),
    "invalid": ("capture_ns", "reason"),
}


def pose_row(stamp, pose):
    return (stamp, *pose[:3, 3], *Rotation.from_matrix(pose[:3, :3]).as_quat())


def read_camera(path):
    doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if doc.get("model", "pinhole") != "pinhole" or np.any(doc.get("distortion", 0)):
        raise ValueError(
            "rectify distorted inputs in the sensor adapter before tracking"
        )
    return Camera(**{k: doc[k] for k in Camera.__dataclass_fields__})


def image_path(folder, name):
    # A manifest may refer only to observations inside its acquisition directory.
    path = (folder / name).resolve()
    if not path.is_relative_to(folder):
        raise ValueError(f"image path escapes observations directory: {name}")
    return path


def run(observations, output, **options):
    observations, output = Path(observations).resolve(), Path(output).resolve()
    for source in (observations, observations.parent):
        if (source / "INCOMPLETE").exists():
            raise ValueError(f"incomplete source recording: {source}")
    if output.is_relative_to(observations) or observations.is_relative_to(output):
        raise ValueError("output must be separate from input observations")
    camera = read_camera(observations / "calibration.json")
    output.mkdir(parents=True, exist_ok=True)
    for filename in [
        *(name + ".csv" for name in HEADERS),
        "map.npz",
        "summary.json",
        "INCOMPLETE",
    ]:
        if (output / filename).exists():
            raise ValueError(f"output artifact already exists: {output / filename}")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    tracker = Tracker(camera, **options)
    records = []
    counts = {}
    elapsed = []
    with (output / "INCOMPLETE").open("x", encoding="utf-8") as marker:
        marker.write("Session still recording or interrupted.\n")
    with ExitStack() as files:
        writers = {}
        for name, header in HEADERS.items():
            file = files.enter_context(
                (output / (name + ".csv")).open("w", newline="", encoding="utf-8")
            )
            writers[name] = csv.writer(file)
            writers[name].writerow(header)
        with (observations / "frames.csv").open(
            encoding="utf-8-sig", newline=""
        ) as manifest:
            reader = csv.DictReader(manifest)
            if not {"capture_ns", "delivery_ns", "rgb", "depth"}.issubset(
                reader.fieldnames or []
            ):
                raise ValueError("frames.csv is missing required columns")
            for row in reader:
                started = perf_counter()
                stamp = int(row["capture_ns"])
                delivery = int(row["delivery_ns"])
                if delivery < stamp:
                    raise ValueError("delivery precedes acquisition")
                gray = depth = None
                if row["rgb"] and row["depth"]:
                    gray = cv2.imread(
                        os.fspath(image_path(observations, row["rgb"])),
                        cv2.IMREAD_GRAYSCALE,
                    )
                    depth = cv2.imread(
                        os.fspath(image_path(observations, row["depth"])),
                        cv2.IMREAD_UNCHANGED,
                    )
                    shape = (camera.height, camera.width)
                    if gray is None or depth is None:
                        writers["invalid"].writerow((stamp, "unreadable image"))
                        gray = depth = None
                    elif (
                        gray.shape != shape
                        or depth.shape != shape
                        or depth.dtype != np.uint16
                    ):
                        writers["invalid"].writerow(
                            (stamp, "invalid image dimensions or depth type")
                        )
                        gray = depth = None
                elif row["rgb"] or row["depth"]:
                    writers["invalid"].writerow((stamp, "incomplete RGB-D pair"))
                state, frame, match = tracker.update(stamp, gray, depth)
                ms = (perf_counter() - started) * 1e3
                elapsed.append(ms)
                counts[state] = counts.get(state, 0) + 1
                valid = state in ("tracking", "degraded", "relocalized")
                if valid:
                    anchor = tracker.keyframes[-1]
                    records.append((stamp, anchor, inverse(anchor.pose) @ frame.pose))
                    writers["online"].writerow(pose_row(stamp, frame.pose))
                    if match:
                        for i in match.current:
                            if frame.ids[i] >= 0:
                                writers["tracks"].writerow(
                                    (stamp, *frame.uv[i], frame.ids[i])
                                )
                writers["states"].writerow(
                    (
                        stamp,
                        state,
                        len(frame.uv) if frame else 0,
                        match.candidates if match else 0,
                        len(match.ref) if match else 0,
                        len(tracker.keyframes),
                        len(tracker.landmarks),
                        match.reprojection if match else "",
                        ms,
                    )
                )
            if not elapsed:
                raise ValueError("empty acquisition schedule")
        for stamp, anchor, local in records:
            writers["trajectory"].writerow(pose_row(stamp, anchor.pose @ local))
        for kf in tracker.keyframes:
            writers["keyframes"].writerow(pose_row(kf.timestamp, kf.pose))
        for i, point in enumerate(tracker.landmarks):
            writers["landmarks"].writerow(
                (i, *point.position(), point.observations, point.anchor.timestamp)
            )
        writers["loops"].writerows(tracker.loops)
        writers["optimization"].writerows(tracker.adjustments)
        writers["recognition"].writerows(tracker.attempts)
    # Descriptor map can be inspected and loaded without executable pickled Python objects.
    payload = {}
    for i, kf in enumerate(tracker.keyframes):
        for field in (
            "pose",
            "xyz",
            "uv",
            "descriptors",
            "ids",
            "timestamp",
            "appearance",
        ):
            payload[f"{i}_{field}"] = getattr(kf, field)
    np.savez_compressed(
        output / "map.npz",
        schema=1,
        keyframes=len(tracker.keyframes),
        intrinsics=camera.matrix,
        **payload,
    )
    summary = {
        "frames": len(elapsed),
        "valid": len(records),
        "states": counts,
        "keyframes": len(tracker.keyframes),
        "landmarks": len(tracker.landmarks),
        "loop_closures": len(tracker.loops),
        "bundle_adjustments": len(tracker.adjustments),
        "median_ms": float(np.median(elapsed)) if elapsed else None,
        "p95_ms": float(np.percentile(elapsed, 95)) if elapsed else None,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (output / "INCOMPLETE").unlink()
    return summary
