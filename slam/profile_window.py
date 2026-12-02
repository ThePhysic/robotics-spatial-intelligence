"""Profile the BA solver on the final three keyframes of an actual replay."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from . import optimization
from .benchmark import scalar
from .geometry import inverse, transform
from .io import read_camera
from .map import FrozenMap
from .tracker import Landmark


def compare(session, estimate, repeats=7):
    camera = read_camera(session / "observations" / "calibration.json")
    positions = {}
    with (estimate / "landmarks.csv").open() as f:
        for row in csv.DictReader(f):
            positions[int(row["id"])] = np.array([float(row[k]) for k in "xyz"])
    original = optimization.observation_residual
    timings = {"scalar": [], "batch": []}
    outputs = {}
    try:
        for repeat in range(repeats + 1):
            methods = [("scalar", scalar), ("batch", original)]
            for name, method in methods[:: 1 if repeat % 2 else -1]:
                frames = FrozenMap(estimate / "map.npz", camera).tracker.keyframes[-3:]
                observed = set(np.concatenate([f.ids[f.ids >= 0] for f in frames]))
                landmarks = {
                    i: Landmark(
                        frames[0], transform(inverse(frames[0].pose), positions[i])
                    )
                    for i in observed
                }
                calls, residual_ms = 0, 0.0

                def measured(*args, selected=method):
                    nonlocal calls, residual_ms
                    start = perf_counter()
                    values = selected(*args)
                    calls += 1
                    residual_ms += (perf_counter() - start) * 1000
                    return values

                optimization.observation_residual = measured
                start = perf_counter()
                result = optimization.bundle_adjust(camera, frames, landmarks)
                duration = (perf_counter() - start) * 1000
                if result is None:
                    raise ValueError(
                        "a replay with a covisible three-keyframe window is required"
                    )
                if repeat:
                    timings[name].append((duration, residual_ms, calls))
                outputs[name] = (result, [f.pose.copy() for f in frames])
    finally:
        optimization.observation_residual = original
    diffs = [
        np.linalg.solve(a, b) for a, b in zip(outputs["scalar"][1], outputs["batch"][1])
    ]
    return {
        "repeats": repeats,
        "warmup": 1,
        "keyframes": 3,
        "point_count": outputs["batch"][0][0],
        "observation_count": outputs["batch"][0][1],
        "os_cache": "map loaded before each timed solve, one warm-up per method",
        "seed": "recorded keyframe measurements; no randomness in solver",
        "median_by_method": {
            k: dict(
                zip(
                    ("solve_ms", "residual_ms", "residual_calls"),
                    np.median(v, axis=0).tolist(),
                )
            )
            for k, v in timings.items()
        },
        "max_pose_translation_difference_m": max(
            float(np.linalg.norm(d[:3, 3])) for d in diffs
        ),
        "max_pose_rotation_difference_deg": max(
            float(np.rad2deg(Rotation.from_matrix(d[:3, :3]).magnitude()))
            for d in diffs
        ),
        "rms_px": {k: v[0][3] for k, v in outputs.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("estimate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.session, args.estimate), indent=2))
