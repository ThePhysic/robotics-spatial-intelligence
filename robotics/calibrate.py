"""Estimate camera intrinsics from multiple checkerboard observations."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def calibrate(images, columns, rows, square):
    if columns < 3 or rows < 3 or square <= 0 or not np.isfinite(square):
        raise ValueError("invalid checkerboard geometry")
    points = np.zeros((rows * columns, 3), np.float32)
    points[:, :2] = np.mgrid[:columns, :rows].T.reshape(-1, 2) * square
    corners, accepted = [], []
    hashes = set()
    size = None
    for path in images:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None or (size is not None and size != image.shape[::-1]):
            raise ValueError(f"unreadable image or inconsistent resolution at {path}")
        size = image.shape[::-1]
        found, xy = cv2.findChessboardCornersSB(image, (columns, rows))
        if found:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in hashes:
                raise ValueError("duplicate board exposure")
            hashes.add(digest)
            corners.append(xy.astype(np.float32))
            accepted.append({"name": path.name, "sha256": digest})
    if len(corners) < 5:
        raise ValueError("need at least five detected boards from varied viewpoints")
    rms, k, d, rot, trans = cv2.calibrateCamera(
        [points] * len(corners), corners, size, None, None
    )
    normals = np.stack([cv2.Rodrigues(r)[0][:, 2] for r in rot])
    if (
        not np.isfinite(rms)
        or not np.isfinite(k).all()
        or not np.isfinite(d).all()
        or np.linalg.matrix_rank(normals - normals.mean(axis=0), tol=0.05) < 2
    ):
        raise ValueError(
            "insufficient angular diversity; tilt the board about both image axes"
        )
    for record, obs, r, t in zip(accepted, corners, rot, trans):
        residual = cv2.projectPoints(points, r, t, k, d)[0] - obs
        record["rmse_px"] = float(np.sqrt(np.mean(np.sum(residual**2, axis=-1))))
    return {
        "schema_version": 1,
        "model": "opencv-pinhole",
        "width": size[0],
        "height": size[1],
        "fx": k[0, 0],
        "fy": k[1, 1],
        "cx": k[0, 2],
        "cy": k[1, 2],
        "distortion": d.ravel().tolist(),
        "rms_px": rms,
        "square_m": square,
        "board_inner_corners": [columns, rows],
        "views": accepted,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument("--columns", type=int, required=True)
    p.add_argument("--rows", type=int, required=True)
    p.add_argument("--square-m", type=float, required=True)
    a = p.parse_args()
    result = calibrate(a.images, a.columns, a.rows, a.square_m)
    with a.output.open("x") as f:
        json.dump(result, f, indent=2)
