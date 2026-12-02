"""Recover known intrinsics from projected, antialiased checkerboard images."""

import argparse
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .calibrate import calibrate


def views(root):
    width, height = 640, 480
    cols, rows, square = 8, 6, 0.035
    camera = np.array([[570.0, 0, 315.0], [0, 585.0, 242.0], [0, 0, 1.0]])
    # World origin is at the board center. Synthesize individual quadrilaterals
    # in a supersampled camera; calibration only receives the saved images.
    orientations = [
        (-0.36, 0.26, 0.08),
        (0.2, -0.34, -0.04),
        (-0.1, -0.22, 0.17),
        (0.41, 0.12, -0.12),
        (0.12, 0.33, 0.19),
        (-0.28, -0.18, -0.16),
        (0.32, -0.28, 0.05),
        (-0.25, 0.34, -0.05),
    ]
    k = camera.copy()
    k[:2] *= 4
    files = []
    for index, rot in enumerate(orientations):
        hi = np.full((height * 4, width * 4), 160, dtype=np.uint8)
        t = np.array(
            [0.04 * np.cos(index), 0.035 * np.sin(index), 0.51 + 0.035 * (index % 3)]
        )
        for y in range(rows + 1):
            for x in range(cols + 1):
                quad = np.array(
                    [[x, y, 0], [x + 1, y, 0], [x + 1, y + 1, 0], [x, y + 1, 0]],
                    np.float64,
                )
                quad[:, :2] -= [(cols + 1) / 2, (rows + 1) / 2]
                pixels = cv2.projectPoints(quad * square, np.array(rot), t, k, None)[0]
                cv2.fillConvexPoly(
                    hi,
                    np.rint(pixels[:, 0]).astype(np.int32),
                    240 if (x + y) % 2 else 15,
                )
        path = root / f"board-{index}.png"
        image = cv2.resize(hi, (width, height), interpolation=cv2.INTER_AREA)
        if not cv2.imwrite(str(path), image):
            raise OSError(path)
        files.append(path)
    return files, camera, (cols, rows, square)


def check():
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory() as tmp:
        files, k, settings = views(Path(tmp))
        result = calibrate(files, *settings)
    expected = {
        name: k[i, j]
        for name, (i, j) in zip(
            ("fx", "fy", "cx", "cy"), ((0, 0), (1, 1), (0, 2), (1, 2))
        )
    }
    error = {name: float(result[name] - value) for name, value in expected.items()}
    if (
        len(result["views"]) != len(files)
        or max(abs(v) for v in error.values()) > 4
        or result["rms_px"] > 0.5
    ):
        raise AssertionError(
            f"known-intrinsic recovery failed: {error}, RMS {result['rms_px']}"
        )
    return {
        "input": "eight synthetic pinhole board views with zero lens distortion",
        "opencv": cv2.__version__,
        "expected_px": expected,
        "error_px": error,
        "fit": result,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    output = json.dumps(check(), indent=2) + "\n"
    if args.output:
        args.output.write_text(output)
    print(output, end="")
