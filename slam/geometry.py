"""Calibrated pinhole geometry in right/down/forward optical coordinates."""

from dataclasses import dataclass
from numbers import Integral

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    depth_scale: float

    def __post_init__(self):
        if any(
            not isinstance(size, Integral) or isinstance(size, bool)
            for size in (self.width, self.height)
        ):
            raise ValueError("camera width and height must be integer pixel counts")
        if not np.isfinite(
            [self.fx, self.fy, self.cx, self.cy, self.depth_scale]
        ).all():
            raise ValueError("camera parameters must be finite")
        if (
            self.width <= 0
            or self.height <= 0
            or min(self.fx, self.fy, self.depth_scale) <= 0
        ):
            raise ValueError(
                "camera dimensions, focal lengths and depth scale must be positive"
            )

    @property
    def matrix(self):
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]]
        )

    def project(self, xyz):
        return xyz[..., :2] / xyz[..., 2:3] * [self.fx, self.fy] + [self.cx, self.cy]

    def unproject(self, uv, z):
        rays = np.column_stack(
            ((uv - [self.cx, self.cy]) / [self.fx, self.fy], np.ones(len(uv)))
        )
        return rays * np.asarray(z)[:, None]


def inverse(pose):
    result = np.eye(4)
    result[:3, :3] = pose[:3, :3].T
    result[:3, 3] = -result[:3, :3] @ pose[:3, 3]
    return result


def transform(pose, points):
    return points @ pose[:3, :3].T + pose[:3, 3]


def encode_pose(pose):
    return np.r_[Rotation.from_matrix(pose[:3, :3]).as_rotvec(), pose[:3, 3]]


def decode_pose(vector):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_rotvec(vector[:3]).as_matrix()
    pose[:3, 3] = vector[3:]
    return pose


def triangulate(camera, a_from_b, uv_a, uv_b):
    """Return points in camera A; mark invalid depth, parallax, or residual as NaN."""
    b_from_a = inverse(a_from_b)
    homogeneous = cv2.triangulatePoints(
        camera.matrix @ np.eye(4)[:3], camera.matrix @ b_from_a[:3], uv_a.T, uv_b.T
    ).T
    with np.errstate(invalid="ignore", divide="ignore"):
        a = homogeneous[:, :3] / homogeneous[:, 3:]
        b = transform(b_from_a, a)
        direction_b = a - a_from_b[:3, 3]
        cosine = (a * direction_b).sum(axis=1) / (
            np.linalg.norm(a, axis=1) * np.linalg.norm(direction_b, axis=1)
        )
        valid = (
            (a[:, 2] > 0.15)
            & (b[:, 2] > 0.15)
            & (a[:, 2] < 25.0)
            & (cosine < np.cos(np.deg2rad(1.5)))
            & (np.linalg.norm(camera.project(a) - uv_a, axis=1) < 2.5)
            & (np.linalg.norm(camera.project(b) - uv_b, axis=1) < 2.5)
        )
    a[~valid] = np.nan
    return a


@dataclass
class Match:
    ref: np.ndarray
    current: np.ndarray
    ref_from_current: np.ndarray
    reprojection: float
    candidates: int


def correspondence(desc_a, desc_b, ratio=0.79):
    if len(desc_a) < 2 or len(desc_b) < 2:
        return np.empty((0, 2), dtype=int)
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc_a, desc_b, k=2)
    candidates = sorted(
        (a.distance, a.queryIdx, a.trainIdx)
        for a, b in pairs
        if a.distance < ratio * b.distance and a.distance <= 72
    )
    unique = {}
    for _, ref, current in candidates:
        unique.setdefault(current, ref)
    return np.asarray([(ref, cur) for cur, ref in unique.items()], dtype=int).reshape(
        -1, 2
    )


def estimate(camera, ref, current, strict=False):
    pairs = correspondence(
        ref.descriptors, current.descriptors, 0.74 if strict else 0.80
    )
    usable = pairs[np.isfinite(ref.xyz[pairs[:, 0], 2])]
    minimum = 16 if strict else 8
    if len(usable) < minimum:
        return None
    xyz = np.ascontiguousarray(ref.xyz[usable[:, 0]], dtype=np.float64)
    uv = np.ascontiguousarray(current.uv[usable[:, 1]], dtype=np.float64)
    ok, rod, trans, indices = cv2.solvePnPRansac(
        xyz,
        uv,
        camera.matrix,
        None,
        iterationsCount=180,
        reprojectionError=3.0,
        confidence=0.995,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or indices is None or len(indices) < minimum:
        return None
    indices = indices.ravel()
    rod, trans = cv2.solvePnPRefineLM(
        xyz[indices], uv[indices], camera.matrix, None, rod, trans
    )
    cur_from_ref = decode_pose(np.r_[rod.ravel(), trans.ravel()])
    predicted = transform(cur_from_ref, xyz)
    with np.errstate(invalid="ignore", divide="ignore"):
        residual = np.linalg.norm(camera.project(predicted) - uv, axis=1)
    measured = current.xyz[usable[:, 1], 2]
    valid = (predicted[:, 2] > 0.1) & (residual < 3.0)
    valid &= ~np.isfinite(measured) | (
        np.abs(predicted[:, 2] - measured) < (0.08 + 0.04 * measured)
    )
    if valid.sum() < max(minimum, len(usable) * (0.4 if strict else 0.22)):
        return None
    spread = np.linalg.svd(
        (uv[valid] - uv[valid].mean(axis=0)) / [camera.width, camera.height],
        compute_uv=False,
    )
    if spread[-1] < np.sqrt(valid.sum()) * (0.035 if strict else 0.018):
        return None
    return Match(
        usable[valid, 0],
        usable[valid, 1],
        inverse(cur_from_ref),
        float(np.sqrt(np.mean(residual[valid] ** 2))),
        len(pairs),
    )
