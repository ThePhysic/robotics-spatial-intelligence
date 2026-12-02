"""Convert P4 telemetry to an independently readable Rerun RRD."""

import argparse
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import rerun as rr
from p4telemetry import Recording
from PIL import Image


def _log_recording(rec):
    for entity, kind, frame in rec.entities():
        root = (frame + "/" if frame else "") + entity
        previous_capture = None
        batch = 0
        for sample in rec.range(entity):
            rr.set_time("capture", duration=np.timedelta64(sample.capture_ns, "ns"))
            rr.set_time("delivery", duration=np.timedelta64(sample.delivery_ns, "ns"))
            data = sample.data
            if data is None:
                rr.log(
                    root,
                    rr.Clear(recursive=kind in {"points", "tracks", "state", "vector"}),
                )
            elif kind == "color":
                rr.log(
                    root,
                    rr.Image(np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))),
                )
            elif kind == "depth":
                cal = rec.latest("camera/calibration", sample.capture_ns)
                scale = cal.data.get("depth_scale", 1000) if cal and cal.data else 1000
                rr.log(
                    root,
                    rr.DepthImage(
                        np.asarray(Image.open(io.BytesIO(data)), dtype=np.uint16),
                        meter=scale,
                    ),
                )
            elif kind == "pose":
                rr.log(
                    root,
                    rr.Transform3D(
                        translation=data[:3], rotation=rr.Quaternion(xyzw=data[3:])
                    ),
                )
            elif kind in {"points", "tracks"}:
                if previous_capture != sample.capture_ns:
                    if previous_capture is not None:
                        rr.log(root, rr.Clear(recursive=True))
                    batch = 0
                geometry = (
                    rr.Points3D(data)
                    if kind == "points"
                    else rr.Points2D([row[:2] for row in data])
                )
                rr.log(f"{root}/batch_{batch}", geometry)
                batch += 1
            elif kind == "scalar":
                rr.log(root, rr.Scalars(data))
            elif kind == "vector":
                labels = (
                    ["ax", "ay", "az", "gx", "gy", "gz"]
                    if entity == "robot/imu"
                    else list(range(len(data)))
                )
                for label, value in zip(labels, data):
                    rr.log(f"{root}/{label}", rr.Scalars(value))
            elif kind == "calibration":
                rr.log(
                    root,
                    rr.Pinhole(
                        width=data["width"],
                        height=data["height"],
                        focal_length=[data["fx"], data["fy"]],
                        principal_point=[data["cx"], data["cy"]],
                    ),
                )
            elif kind == "state":
                rr.log(root, rr.TextLog(data["state"]))
                for key, value in data.items():
                    if isinstance(value, (int, float)):
                        rr.log(f"{root}/{key}", rr.Scalars(value))
            elif kind == "event":
                rr.log(root, rr.TextLog(f"{data['kind']} {data['detail']}"))
            else:
                rr.log(root, rr.AnyValues(payload=str(data)))
            previous_capture = sample.capture_ns


def export(src, out):
    destination = Path(out)
    with Recording(src) as rec:
        rec.db.execute("BEGIN")
        if not rec.complete:
            raise ValueError(f"incomplete P4 recording: {src}")
        if os.path.lexists(destination):
            raise FileExistsError(destination)
        with TemporaryDirectory(prefix=".p4-rerun-", dir=destination.parent) as tmp:
            staged = Path(tmp) / "recording.rrd"
            rr.init("p4_robotics_replay", recording_id=uuid4())
            try:
                rr.save(str(staged))
                _log_recording(rec)
            finally:
                rr.disconnect()
            # Atomic creation on the same filesystem also handles a racing writer.
            os.link(staged, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("recording")
    parser.add_argument("rrd")
    args = parser.parse_args()
    export(args.recording, args.rrd)
