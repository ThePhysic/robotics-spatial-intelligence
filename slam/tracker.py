"""Incremental metric RGB-D tracker. This module has no filesystem or reference-pose inputs."""

from dataclasses import dataclass, field
from numbers import Integral

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import correspondence, estimate, inverse, transform, triangulate
from .optimization import Edge, bundle_adjust, relax_graph


@dataclass(eq=False)
class Frame:
    timestamp: int
    uv: np.ndarray
    descriptors: np.ndarray
    xyz: np.ndarray
    ids: np.ndarray
    appearance: np.ndarray
    pose: np.ndarray = field(default_factory=lambda: np.eye(4))


@dataclass
class Landmark:
    anchor: Frame
    local: np.ndarray
    observations: int = 1

    def position(self):
        return transform(self.anchor.pose, self.local)


class Tracker:
    def __init__(
        self, camera, features=1200, ba_window=3, loop=True, keyframe_distance=0.28
    ):
        if (
            not isinstance(features, Integral)
            or features < 16
            or not isinstance(ba_window, Integral)
            or ba_window not in (0, 2, 3, 4, 5, 6)
            or not np.isfinite(keyframe_distance)
            or keyframe_distance <= 0
        ):
            raise ValueError(
                "use at least 16 features, finite positive keyframe distance, and BA window 0 or 2–6"
            )
        self.camera = camera
        self.extractor = cv2.ORB_create(
            nfeatures=features, fastThreshold=9, edgeThreshold=16
        )
        self.ba_window = ba_window
        self.enable_loop = loop
        self.keyframe_distance = keyframe_distance
        self.keyframes, self.landmarks, self.edges = [], [], []
        self.loops, self.adjustments, self.attempts = [], [], []
        self.last, self.lost = None, False
        self.last_loop = -10
        self.last_timestamp = None

    def extract(self, stamp, gray, depth):
        expected = (self.camera.height, self.camera.width)
        if gray.dtype != np.uint8 or gray.shape != expected:
            raise ValueError(
                "gray image must use calibrated dimensions and uint8 intensity"
            )
        if depth.dtype != np.uint16 or depth.shape != expected:
            raise ValueError(
                "depth must be registered uint16 axial depth at the calibrated resolution"
            )
        keypoints, descriptors = self.extractor.detectAndCompute(gray, None)
        uv = np.array([k.pt for k in keypoints], dtype=np.float64).reshape(-1, 2)
        if descriptors is None:
            descriptors = np.empty((0, 32), np.uint8)
        u, v = np.rint(uv).astype(int).T
        z = depth[v, u].astype(float) / self.camera.depth_scale
        z[(z < 0.15) | (z > 25.0)] = np.nan
        # A compact ORB-byte histogram for shortlisting; geometry verifies every candidate.
        histogram = np.concatenate(
            [np.bincount(descriptors[:, i], minlength=256) for i in (0, 7, 14, 21)]
        ).astype(float)
        appearance = np.sqrt(histogram / max(1.0, histogram.sum()))
        return Frame(
            stamp,
            uv,
            descriptors,
            self.camera.unproject(uv, z),
            np.full(len(uv), -1, dtype=int),
            appearance,
        )

    def shortlist(self, frame, indices, limit=8):
        return sorted(
            indices,
            key=lambda i: -float(self.keyframes[i].appearance @ frame.appearance),
        )[:limit]

    def search(self, frame, indices, purpose=None):
        best = None
        for i in self.shortlist(frame, indices):
            match = estimate(self.camera, self.keyframes[i], frame, strict=True)
            if match is not None and (
                best is None or len(match.ref) > len(best[1].ref)
            ):
                best = (i, match)
        if purpose is not None:
            self.attempts.append(
                (frame.timestamp, purpose, len(indices), best is not None)
            )
        return best

    def register(self, frame, last):
        if last is not None:
            # Build tracks across keyframes even when temporal tracking used an intermediate frame.
            association = estimate(self.camera, last, frame)
            if association is not None:
                measured = last.pose @ association.ref_from_current
                disagreement = inverse(measured) @ frame.pose
                if np.linalg.norm(disagreement[:3, 3]) < 0.18 and Rotation.from_matrix(
                    disagreement[:3, :3]
                ).magnitude() < np.deg2rad(10):
                    # Keep associations from the pose-establishing match, including recovery.
                    known = last.ids[association.ref]
                    fill = (known >= 0) & (frame.ids[association.current] < 0)
                    frame.ids[association.current[fill]] = known[fill]
            pairs = correspondence(last.descriptors, frame.descriptors)
            # Reconstruct landmarks that neither registered depth image measured.
            both_missing = ~np.isfinite(last.xyz[pairs[:, 0], 2]) & ~np.isfinite(
                frame.xyz[pairs[:, 1], 2]
            )
            a, b = pairs[both_missing].T
            if len(a):
                xyz = triangulate(
                    self.camera,
                    inverse(last.pose) @ frame.pose,
                    last.uv[a],
                    frame.uv[b],
                )
                for i, j, pt in zip(a, b, xyz):
                    if np.isfinite(pt).all() and last.ids[i] < 0 and frame.ids[j] < 0:
                        last.ids[i] = len(self.landmarks)
                        self.landmarks.append(Landmark(last, pt.copy()))
                        frame.ids[j] = last.ids[i]
        # Enforce one observation of a landmark per view, keeping the first unique feature.
        seen = set()
        for j in np.flatnonzero(frame.ids >= 0):
            i = int(frame.ids[j])
            if i in seen:
                frame.ids[j] = -1
            else:
                self.landmarks[i].observations += 1
                seen.add(i)
        eligible = np.flatnonzero((frame.ids < 0) & np.isfinite(frame.xyz[:, 2]))
        if len(eligible) > 500:
            eligible = eligible[np.linspace(0, len(eligible) - 1, 500, dtype=int)]
        for j in eligible:
            frame.ids[j] = len(self.landmarks)
            self.landmarks.append(Landmark(frame, frame.xyz[j].copy()))
        self.keyframes.append(frame)

    def keyframe(self, frame, relation=None):
        last = self.keyframes[-1] if self.keyframes else None
        i = len(self.keyframes)
        if last is not None and relation is None:
            self.edges.append(Edge(i - 1, i, inverse(last.pose) @ frame.pose))
        elif relation is not None:
            # During an outage we have no independent odometry connecting adjacent timestamps.
            self.edges.append(Edge(relation[0], i, relation[1].ref_from_current, True))
        self.register(frame, last)
        if self.ba_window >= 2 and i >= self.ba_window - 1 and i % 3 == 0:
            result = bundle_adjust(
                self.camera, self.keyframes[-self.ba_window :], self.landmarks
            )
            if result:
                self.adjustments.append((frame.timestamp, *result))
                # Transfer locally refined relative constraints to the odometry graph.
                for edge in reversed(self.edges):
                    if edge.b < i - self.ba_window + 2:
                        break
                    if not edge.loop:
                        edge.a_from_b = (
                            inverse(self.keyframes[edge.a].pose)
                            @ self.keyframes[edge.b].pose
                        )
        if not self.enable_loop or i < 6 or i - self.last_loop < 3:
            return
        # Exclude the recent temporal neighborhood. Recovery may already have supplied a
        # verified old-to-current constraint; otherwise perform appearance-based retrieval.
        candidates = []
        distance = angle = 0.0
        for j in range(i - 1, -1, -1):
            a = self.keyframes[j].pose
            segment = inverse(a) @ self.keyframes[j + 1].pose
            distance += np.linalg.norm(segment[:3, 3])
            angle += np.arccos(np.clip((np.trace(segment[:3, :3]) - 1) / 2, -1.0, 1.0))
            direct = inverse(a) @ frame.pose
            direct_angle = np.arccos(
                np.clip((np.trace(direct[:3, :3]) - 1) / 2, -1.0, 1.0)
            )
            revisited = (
                distance > 1.4 * np.linalg.norm(direct[:3, 3]) + 0.22
                or angle > direct_angle + 0.9
            )
            if (
                revisited
                and j <= i - 5
                and frame.timestamp - self.keyframes[j].timestamp >= 4_000_000_000
                and (relation is None or j != relation[0])
            ):
                candidates.append(j)
        best = self.search(frame, candidates, "loop")
        if best is not None:
            j, match = best
            self.edges.append(Edge(j, i, match.ref_from_current, True))
            before = frame.pose.copy()
            relax_graph(self.keyframes, self.edges)
            self.last_loop = i
            self.loops.append(
                (
                    frame.timestamp,
                    self.keyframes[j].timestamp,
                    len(match.ref),
                    match.reprojection,
                    float(np.linalg.norm(before[:3, 3] - frame.pose[:3, 3])),
                    *match.ref_from_current[:3, 3],
                    *Rotation.from_matrix(match.ref_from_current[:3, :3]).as_quat(),
                )
            )

    def update(self, stamp, gray=None, depth=None):
        """Process one acquisition; explicit empty images represent an outage."""
        if not isinstance(stamp, Integral) or isinstance(stamp, bool):
            raise TypeError("capture timestamp must be integer nanoseconds")
        stamp = int(stamp)
        if self.last_timestamp is not None and stamp <= self.last_timestamp:
            raise ValueError(
                "tracker requires unique, strictly increasing acquisition timestamps"
            )
        if gray is None or depth is None:
            self.last_timestamp = stamp
            self.last, self.lost = None, True
            return "lost", None, None
        frame = self.extract(stamp, gray, depth)
        self.last_timestamp = stamp
        if not self.keyframes:
            if np.isfinite(frame.xyz[:, 2]).sum() < 16:
                return "initializing", frame, None
            self.keyframe(frame)
            self.last, self.lost = frame, False
            return "tracking", frame, None
        reference = self.keyframes[-1]
        match = None if self.lost else estimate(self.camera, reference, frame)
        if match is None and self.last is not None and self.last is not reference:
            reference = self.last
            match = estimate(self.camera, reference, frame)
        recovery = None
        if match is None:
            recovery = self.search(
                frame, list(range(len(self.keyframes))), "relocalization"
            )
            if recovery is None:
                self.last, self.lost = None, True
                return "lost", frame, None
            k, match = recovery
            reference = self.keyframes[k]
        frame.pose = reference.pose @ match.ref_from_current
        frame.ids[match.current] = reference.ids[match.ref]
        predecessor = self.keyframes[-1]
        relative = inverse(predecessor.pose) @ frame.pose
        angle = np.arccos(np.clip((np.trace(relative[:3, :3]) - 1) / 2, -1, 1))
        if (
            recovery is not None
            or np.linalg.norm(relative[:3, 3]) >= self.keyframe_distance
            or angle >= np.deg2rad(13)
            or stamp - predecessor.timestamp > 1_700_000_000
        ):
            self.keyframe(frame, recovery)
        state = (
            "relocalized"
            if recovery is not None
            else ("degraded" if len(match.ref) < 16 else "tracking")
        )
        self.last, self.lost = frame, False
        return state, frame, match
