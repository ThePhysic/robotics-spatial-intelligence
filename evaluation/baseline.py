"""Run OpenCV dense photometric + ICP odometry with the same visual inputs."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .data import POSE, image_path, read_frames, require_finalized, table


def run(observations, output):
    require_finalized(observations, observations.parent)
    output.mkdir(parents=True, exist_ok=False)
    (output / "INCOMPLETE").write_text("Odometry evaluation in progress.\n")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(17)
    k = json.loads((observations / "calibration.json").read_text())
    matrix = np.array(
        [[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]], dtype=np.float32
    )
    odometry = cv2.rgbd.RgbdICPOdometry_create(matrix)
    transform = np.eye(4)
    previous = None
    trajectory, states = [], []
    for row in read_frames(observations):
        t = int(row["capture_ns"])
        start = time.perf_counter()
        status = "missing"
        if row["rgb"] and row["depth"]:
            image = cv2.imread(
                str(image_path(observations, row["rgb"])), cv2.IMREAD_GRAYSCALE
            )
            raw = cv2.imread(
                str(image_path(observations, row["depth"])), cv2.IMREAD_UNCHANGED
            )
            if (
                image is None
                or raw is None
                or raw.dtype != np.uint16
                or raw.shape != image.shape
            ):
                raise ValueError("expected aligned grayscale and metric uint16 depth")
            depth = raw.astype(np.float32) / k["depth_scale"]
            depth[raw == 0] = np.nan
            current = (image, depth, None)
            if previous is None:
                valid = np.any(
                    (depth > odometry.getMinDepth()) & (depth < odometry.getMaxDepth())
                )
            else:
                valid, step = odometry.compute(*previous, *current)
                if valid:
                    transform = transform @ np.linalg.inv(step)
            status = "tracking" if valid else "lost"
            if valid:
                trajectory.append(
                    [
                        t,
                        *transform[:3, 3],
                        *Rotation.from_matrix(transform[:3, :3]).as_quat(),
                    ]
                )
                # Retain the last localized view across rejected increments.
                previous = current
        states.append([t, status, (time.perf_counter() - start) * 1000])
    table(output / "trajectory.csv", POSE, trajectory)
    table(output / "states.csv", ["capture_ns", "state", "processing_ms"], states)
    (output / "INCOMPLETE").unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observations", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.observations, a.output)
