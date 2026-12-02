"""Load a persisted RGB-D keyframe map and relocalize images from a separate session."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .io import pose_row, read_camera
from .tracker import Frame, Tracker


class FrozenMap:
    def __init__(self, file, camera, features=1200):
        file = Path(file)
        if (file.parent / "INCOMPLETE").exists():
            raise ValueError(f"incomplete source estimate: {file.parent}")
        self.tracker = Tracker(camera, features=features)
        with np.load(file, allow_pickle=False) as archive:

            def integer(value):
                return value.shape == () and np.issubdtype(value.dtype, np.integer)

            if (
                not integer(archive["schema"])
                or int(archive["schema"]) != 1
                or archive["intrinsics"].shape != (3, 3)
                or not np.allclose(archive["intrinsics"], camera.matrix)
            ):
                raise ValueError("map schema or pinhole intrinsics disagree")
            if not integer(archive["keyframes"]) or int(archive["keyframes"]) < 0:
                raise ValueError("invalid map keyframe count")
            last_timestamp = None
            for i in range(int(archive["keyframes"])):

                def read(name, index=i):
                    return archive[f"{index}_{name}"]

                stamp = read("timestamp")
                if not integer(stamp) or (
                    last_timestamp is not None and int(stamp) <= last_timestamp
                ):
                    raise ValueError(f"invalid keyframe timestamp at {i}")
                last_timestamp = int(stamp)
                frame = Frame(
                    last_timestamp,
                    read("uv"),
                    read("descriptors"),
                    read("xyz"),
                    read("ids"),
                    read("appearance"),
                    read("pose"),
                )
                n = len(frame.uv)
                if (
                    frame.uv.shape != (n, 2)
                    or frame.descriptors.shape != (n, 32)
                    or frame.xyz.shape != (n, 3)
                    or frame.ids.shape != (n,)
                    or not np.issubdtype(frame.ids.dtype, np.integer)
                    or frame.appearance.shape != (1024,)
                    or not np.isfinite(frame.appearance).all()
                    or not np.isfinite(frame.uv).all()
                    or not (
                        np.isnan(frame.xyz).all(axis=1)
                        | (np.isfinite(frame.xyz).all(axis=1) & (frame.xyz[:, 2] > 0))
                    ).all()
                    or frame.pose.shape != (4, 4)
                    or not np.isfinite(frame.pose).all()
                    or not np.allclose(frame.pose[3], [0, 0, 0, 1], atol=1e-7)
                    or not np.allclose(
                        frame.pose[:3, :3].T @ frame.pose[:3, :3], np.eye(3), atol=1e-7
                    )
                    or not np.isclose(np.linalg.det(frame.pose[:3, :3]), 1.0, atol=1e-7)
                    or frame.descriptors.dtype != np.uint8
                ):
                    raise ValueError(f"invalid keyframe {i}")
                self.tracker.keyframes.append(frame)

    def locate(self, timestamp, gray, depth):
        frame = self.tracker.extract(timestamp, gray, depth)
        keys = self.tracker.keyframes
        result = self.tracker.search(frame, list(range(len(keys))))
        if result is None:
            return None
        index, match = result
        return (
            keys[index].pose @ match.ref_from_current,
            keys[index].timestamp,
            len(match.ref),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("rgb", type=Path)
    parser.add_argument("depth", type=Path)
    parser.add_argument("--capture-ns", type=int, default=0)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    model = FrozenMap(args.map, read_camera(args.calibration))
    rgb = cv2.imread(str(args.rgb), cv2.IMREAD_GRAYSCALE)
    depth = cv2.imread(str(args.depth), cv2.IMREAD_UNCHANGED)
    if rgb is None or depth is None:
        parser.error("could not read the registered image pair")
    result = model.locate(args.capture_ns, rgb, depth)
    if result is None:
        print(json.dumps({"state": "lost"}))
    else:
        pose, matched_ns, inliers = result
        print(
            json.dumps(
                {
                    "state": "relocalized",
                    "matched_ns": matched_ns,
                    "inliers": inliers,
                    "map_from_camera": list(pose_row(args.capture_ns, pose))[1:],
                }
            )
        )
