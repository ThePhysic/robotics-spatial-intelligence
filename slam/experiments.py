"""Controlled estimator ablations on a recorded simulator run; ground truth is evaluation-only."""

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import scipy
from scipy.spatial.transform import Rotation

from evaluation.data import read_csv, require_finalized
from evaluation.trajectory import poses, score

from .io import run

VARIANTS = (
    "default",
    "focal_plus_10pct",
    "lighting_and_blur",
    "sparse_keyframes",
    "no_ba",
    "no_loop",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def alternate_inputs(source, dst, name):
    def link(original, target):
        try:
            os.link(original, target)
        except OSError:
            shutil.copyfile(original, target)

    dst.mkdir()
    cal = json.loads((source / "calibration.json").read_text())
    if name == "focal_plus_10pct":
        for field in ("fx", "fy"):
            cal[field] *= 1.1
    (dst / "calibration.json").write_text(json.dumps(cal))
    rows = read_csv(source / "frames.csv")
    if not rows:
        raise ValueError("empty acquisition schedule")
    for row in rows:
        for field in ("rgb", "depth"):
            if not row[field]:
                continue
            p = (source / row[field]).resolve()
            if not p.is_relative_to(source.resolve()):
                raise ValueError("path escapes source")
            degrade = (
                name == "lighting_and_blur"
                and field == "rgb"
                and 7_000_000_000 <= int(row["capture_ns"]) < 13_000_000_000
            )
            # The same file may be acquired inside and outside the fault window.
            relative = Path("degraded" if degrade else "original") / p.relative_to(
                source.resolve()
            )
            row[field] = relative.as_posix()
            dest = dst / relative
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            if degrade:
                # Fixed horizontal exposure kernel and brightness attenuation over a six-second turn.
                rgb = cv2.imread(str(p))
                kernel = np.zeros((9, 9), np.float32)
                kernel[4, :] = 1 / 9
                degraded = np.rint(0.35 * cv2.filter2D(rgb, -1, kernel)).astype(
                    np.uint8
                )
                if not cv2.imwrite(str(dest), degraded):
                    raise OSError(dest)
            else:
                link(p, dest)
    with (dst / "frames.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def loop_scores(session, estimate):
    ref = poses(session / "reference" / "trajectory.csv")
    loops = read_csv(estimate / "loops.csv")
    accepted = []
    for loop in loops:
        t, j = int(loop["capture_ns"]), int(loop["matched_ns"])
        delta = np.linalg.solve(ref[j], ref[t])
        d = np.linalg.norm(delta[:3, 3])
        theta = np.rad2deg(Rotation.from_matrix(delta[:3, :3]).magnitude())
        accepted.append(
            {
                "capture_ns": t,
                "matched_ns": j,
                "separation_m": float(d),
                "rotation_deg": float(theta),
                "inliers": int(loop["inliers"]),
            }
        )
    return accepted


def experiment(session, output, variants):
    require_finalized(session, session / "observations", session / "reference")
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "scenario_sha256": sha(session / "scenario.cfg"),
        "frames_sha256": sha(session / "observations" / "frames.csv"),
        "os": platform.platform(),
        "cpu": platform.processor(),
        "python": sys.version.split()[0],
        "cv2": cv2.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "repeats": 1,
        "opencv_threads": 1,
        "wall_clock": "decode through estimate, excludes diagnostic/file writes",
        "cache": "OS-managed, unflushed",
        "variants": {},
    }
    for name in variants:
        cfg = {}
        dest = output / name
        dest.mkdir()
        source = session / "observations"
        if name in ("lighting_and_blur", "focal_plus_10pct"):
            alternate_inputs(source, dest / "observations", name)
            source = dest / "observations"
        if name == "sparse_keyframes":
            cfg["keyframe_distance"] = 0.56
        if name == "no_ba":
            cfg["ba_window"] = 0
        if name == "no_loop":
            cfg["loop"] = False
        estimate = dest / "estimate"
        tracking = run(source, estimate, **cfg)
        metadata["variants"][name] = {
            "tracking": tracking,
            "options": cfg,
            "corrected": score(session, estimate / "trajectory.csv"),
            "online": score(session, estimate / "online.csv"),
            "accepted_loops": loop_scores(session, estimate),
        }
        (output / "ablations.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n"
        )
        print(name, tracking, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    args = parser.parse_args()
    experiment(args.session, args.output, args.variants)
