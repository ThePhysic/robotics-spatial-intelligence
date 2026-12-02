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
        self.tracker = Tracker(camera, features=features)
        with np.load(file, allow_pickle=False) as archive:
            if int(archive["schema"]) != 1 or not np.allclose(
                archive["intrinsics"], camera.matrix
            ):
                raise ValueError("map schema or pinhole intrinsics disagree")
            for i in range(int(archive["keyframes"])):

                def read(name, index=i):
                    return archive[f"{index}_{name}"]

                frame = Frame(
                    int(read("timestamp")),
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
                    or frame.pose.shape != (4, 4)
                    or not np.isfinite(frame.pose).all()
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
