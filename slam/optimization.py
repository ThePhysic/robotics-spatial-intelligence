"""Small-window metric bundle adjustment and robust pose-graph relaxation."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from .geometry import decode_pose, encode_pose, inverse, transform


def observation_residual(
    camera, camera_from_map, points, pose_index, point_index, uv, z
):
    """Batch (u,v,metric depth) errors. Invalid depth contributes zero depth error."""
    rotation = Rotation.from_rotvec(camera_from_map[:, :3]).as_matrix()
    observed = (
        np.einsum("nij,nj->ni", rotation[pose_index], points[point_index])
        + camera_from_map[pose_index, 3:]
    )
    depth = observed[:, 2]
    predicted_uv = observed[:, :2] / np.maximum(0.05, depth[:, None]) * [
        camera.fx,
        camera.fy,
    ] + [camera.cx, camera.cy]
    depth_error = np.where(np.isfinite(z), (depth - z) / (0.025 + 0.012 * z), 0.0)
    return np.column_stack((predicted_uv - uv, depth_error)).ravel()


def bundle_adjust(camera, keyframes, landmarks, cap=80):
    """Optimize a bounded covisible window. The oldest camera fixes the local gauge."""
    started = perf_counter()
    tracks = {}
    for k, frame in enumerate(keyframes):
        for feature in np.flatnonzero(frame.ids >= 0):
            tracks.setdefault(int(frame.ids[feature]), []).append((k, feature))
    supported = sorted(
        (i for i, rows in tracks.items() if len(rows) >= 2),
        key=lambda i: (-len(tracks[i]), i),
    )
    # Spread two-view tracks across the map when there are many similarly supported points.
    if len(supported) > cap:
        supported = [
            supported[i] for i in np.linspace(0, len(supported) - 1, cap, dtype=int)
        ]
    if len(supported) < 8:
        return None
    rows = [
        (k, p, feature) for p, i in enumerate(supported) for k, feature in tracks[i]
    ]
    pose_index, point_index, features = np.array(rows).T
    uv = np.array([keyframes[k].uv[f] for k, f in zip(pose_index, features)])
    z = np.array([keyframes[k].xyz[f, 2] for k, f in zip(pose_index, features)])
    # A disconnected camera group has its own gauge. A window without measured
    # depths also has free scale even after fixing the oldest pose.
    connected = {0}
    groups = [{k for k, _ in tracks[i]} for i in supported]
    for _ in range(len(keyframes) - 1):
        for group in groups:
            if connected & group:
                connected.update(group)
        if len(connected) == len(keyframes):
            break
    if len(connected) != len(keyframes) or not np.isfinite(z).any():
        return None
    poses = np.array([encode_pose(inverse(f.pose)) for f in keyframes])
    points = np.array([landmarks[i].position() for i in supported])
    pose_size = 6 * (len(poses) - 1)
    x = np.r_[poses[1:].ravel(), points.ravel()]

    def unpack(v):
        return np.vstack((poses[:1], v[:pose_size].reshape(-1, 6))), v[
            pose_size:
        ].reshape(-1, 3)

    def residual(v):
        return observation_residual(camera, *unpack(v), pose_index, point_index, uv, z)

    sparsity = lil_matrix((len(rows) * 3, len(x)), dtype=int)
    for j, (k, p, _) in enumerate(rows):
        if k:
            sparsity[3 * j : 3 * j + 3, 6 * (k - 1) : 6 * k] = 1
        sparsity[3 * j : 3 * j + 3, pose_size + 3 * p : pose_size + 3 * p + 3] = 1
    result = least_squares(
        residual,
        x,
        jac_sparsity=sparsity.tocsr(),
        loss="huber",
        f_scale=2.0,
        max_nfev=8,
        xtol=1e-5,
        ftol=1e-4,
    )
    cost_before = residual(x).reshape(-1, 3)
    cost_after = residual(result.x).reshape(-1, 3)

    def huber_cost(r):
        return np.where(np.abs(r) <= 2, r * r / 2, 2 * (np.abs(r) - 1)).sum()

    if not np.isfinite(cost_after).all() or huber_cost(cost_after) > huber_cost(
        cost_before
    ):
        return None
    new_poses, new_points = unpack(result.x)
    for frame, vector in zip(keyframes[1:], new_poses[1:]):
        frame.pose = inverse(decode_pose(vector))
    for i, point in zip(supported, new_points):
        landmark = landmarks[i]
        landmark.local = transform(inverse(landmark.anchor.pose), point)
    return (
        len(supported),
        len(rows),
        float(np.sqrt(np.mean(cost_before[:, :2] ** 2))),
        float(np.sqrt(np.mean(cost_after[:, :2] ** 2))),
        (perf_counter() - started) * 1000,
    )


@dataclass
class Edge:
    a: int
    b: int
    a_from_b: np.ndarray
    loop: bool = False


def relax_graph(keyframes, edges):
    """Anchor node zero and minimize rotation and translation errors on measured edges."""
    if len(keyframes) < 2:
        return
    poses = np.array([encode_pose(f.pose) for f in keyframes])
    a = np.array([edge.a for edge in edges])
    b = np.array([edge.b for edge in edges])
    measurements = np.array([edge.a_from_b for edge in edges])
    weights = np.array([2.0 if edge.loop else 1.0 for edge in edges])[:, None]

    def residual(variables):
        vectors = np.vstack((poses[:1], variables.reshape(-1, 6)))
        orientations = Rotation.from_rotvec(vectors[:, :3])
        rot_a_inv = orientations[a].inv()
        rel_rotation = rot_a_inv * orientations[b]
        delta_rotation = (
            Rotation.from_matrix(measurements[:, :3, :3]).inv() * rel_rotation
        ).as_rotvec()
        rel_translation = rot_a_inv.apply(vectors[b, 3:] - vectors[a, 3:])
        return (
            weights
            * np.column_stack(
                (
                    delta_rotation / 0.035,
                    (rel_translation - measurements[:, :3, 3]) / 0.06,
                )
            )
        ).ravel()

    sparsity = lil_matrix((len(edges) * 6, (len(poses) - 1) * 6), dtype=int)
    for j, edge in enumerate(edges):
        for k in (edge.a, edge.b):
            if k:
                sparsity[6 * j : 6 * j + 6, 6 * (k - 1) : 6 * k] = 1
    result = least_squares(
        residual,
        poses[1:].ravel(),
        jac_sparsity=sparsity.tocsr(),
        loss="soft_l1",
        max_nfev=20,
        ftol=1e-5,
    )
    for frame, vector in zip(keyframes[1:], result.x.reshape(-1, 6)):
        frame.pose = decode_pose(vector)
