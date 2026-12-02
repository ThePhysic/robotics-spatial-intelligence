"""Controlled residual benchmark on a reproducible three-camera local BA window."""

import json
import platform
import sys
from time import perf_counter_ns

import cv2
import numpy as np
import scipy
from scipy.spatial.transform import Rotation

from .geometry import Camera
from .optimization import observation_residual


def scalar(camera, params, points, camera_indices, point_indices, uv, z):
    poses = Rotation.from_rotvec(params[:, :3]).as_matrix()
    rows = []
    for k, i, pixel, measured in zip(camera_indices, point_indices, uv, z):
        x, y, d = poses[k] @ points[i] + params[k, 3:]
        rows.append(
            [
                camera.fx * x / max(0.05, d) + camera.cx - pixel[0],
                camera.fy * y / max(0.05, d) + camera.cy - pixel[1],
                (d - measured) / (0.025 + 0.012 * measured)
                if np.isfinite(measured)
                else 0.0,
            ]
        )
    return np.ravel(rows)


def main():
    seed = 971
    rng = np.random.default_rng(seed)
    camera = Camera(640, 480, 520.0, 520.0, 319.5, 239.5, 1000.0)
    poses = rng.normal(0.0, 0.04, (3, 6))
    points = rng.uniform([-1, -1, 2], [1, 1, 4], (80, 3))
    cam_idx, pt_idx = np.indices((3, 80)).reshape(2, -1)
    uv = rng.uniform(0.0, 400.0, (240, 2))
    z = rng.uniform(1.8, 3.8, 240)
    z[::4] = np.nan
    args = (camera, poses, points, cam_idx, pt_idx, uv, z)
    difference = np.max(np.abs(scalar(*args) - observation_residual(*args)))
    assert difference < 1e-10
    samples = {"scalar_us": [], "batch_us": []}
    for f in [scalar, observation_residual]:
        for _ in range(10):
            f(*args)
    for repetition in range(51):
        methods = [("scalar_us", scalar), ("batch_us", observation_residual)]
        for name, function in methods if repetition % 2 else reversed(methods):
            start = perf_counter_ns()
            for _ in range(12):
                function(*args)
            samples[name].append((perf_counter_ns() - start) / 12000.0)
    print(
        json.dumps(
            {
                "workload": "3 poses, 80 points, 240 RGB-D residual triples",
                "seed": seed,
                "cpu": platform.processor(),
                "os": platform.platform(),
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "opencv": cv2.__version__,
                "samples": 51,
                "calls_per_sample": 12,
                "max_absolute_difference": difference,
                **{
                    k: {
                        "median": float(np.median(v)),
                        "p95": float(np.percentile(v, 95)),
                    }
                    for k, v in samples.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
