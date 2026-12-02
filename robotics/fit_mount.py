"""Estimate body-from-camera from identified, surveyed body-frame landmarks."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .mount import Mount


def fit(intrinsics, observations):
    points = np.array(observations["body_points_m"], dtype=np.float64)
    pixels = np.array(observations["image_uv_px"], dtype=np.float64)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or len(points) < 6
        or pixels.shape != (len(points), 2)
        or not np.isfinite(points).all()
        or not np.isfinite(pixels).all()
        or np.linalg.matrix_rank(points - points.mean(axis=0)) < 3
    ):
        raise ValueError(
            "provide at least six finite noncoplanar, identified body points and matching pixels"
        )
    k = np.array(
        [
            [intrinsics["fx"], 0, intrinsics["cx"]],
            [0, intrinsics["fy"], intrinsics["cy"]],
            [0, 0, 1],
        ],
        float,
    )
    distortion = np.array(intrinsics.get("distortion", [0] * 5), float)
    success, r, t, indices = cv2.solvePnPRansac(
        points,
        pixels,
        k,
        distortion,
        reprojectionError=2.0,
        iterationsCount=300,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not success or indices is None or len(indices) < 6:
        raise ValueError("too few geometrically consistent survey points")
    ids = indices[:, 0]
    if np.linalg.matrix_rank(points[ids] - points[ids].mean(axis=0)) < 3:
        raise ValueError("inlier geometry is underconstrained")
    r, t = cv2.solvePnPRefineLM(points[ids], pixels[ids], k, distortion, r, t)
    camera_from_body = cv2.Rodrigues(r)[0]
    if np.any((points[ids] @ camera_from_body.T + t.ravel())[:, 2] <= 0):
        raise ValueError("inliers project behind camera")
    predicted = cv2.projectPoints(points[ids], r, t, k, distortion)[0][:, 0]
    result = {
        "parent_frame": observations["parent_frame"],
        "child_frame": observations["child_frame"],
        "translation_m": (-camera_from_body.T @ t.ravel()).tolist(),
        "quaternion_xyzw": Rotation.from_matrix(camera_from_body.T).as_quat().tolist(),
        "inlier_indices": ids.tolist(),
        "observations": len(points),
        "inlier_rmse_px": float(
            np.sqrt(np.mean(np.sum((predicted - pixels[ids]) ** 2, axis=1)))
        ),
    }
    Mount(result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("intrinsics", type=Path)
    p.add_argument("survey", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = fit(
        json.loads(args.intrinsics.read_text()), json.loads(args.survey.read_text())
    )
    result["intrinsics_sha256"] = hashlib.sha256(
        args.intrinsics.read_bytes()
    ).hexdigest()
    result["survey_sha256"] = hashlib.sha256(args.survey.read_bytes()).hexdigest()
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
