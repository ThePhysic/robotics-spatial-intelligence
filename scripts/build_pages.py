"""Derive the static replay from the audited release recording."""

import argparse
import hashlib
import io
import json
import shutil
from pathlib import Path

from p4telemetry import Recording
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SHA256 = "9b4d7902c081192f842657a4b985fa4128eb943396bed737817f688fbd09ae9c"
EVENT_NAMES = {
    "camera_fault": "Camera outage",
    "relocalized": "Tracking recovered",
    "verified loop": "Verified loop",
}


def build(recording, destination):
    with recording.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("recording checksum differs from the audited release")
    frames, events = [], []
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "frames").mkdir()
    with Recording(recording) as rec:
        if not rec.complete:
            raise ValueError("the replay requires a complete recording")
        for sample in rec.range("camera/rgb"):
            t = sample.capture_ns
            state = rec.latest("slam/state", t)
            pose = rec.latest("slam/online", t)
            imu = rec.latest("robot/imu", t)
            if any(s is None or s.capture_ns != t for s in (state, pose, imu)):
                raise ValueError(f"expected exact alignment at {t}")
            path = None
            if not sample.missing:
                path = f"frames/{t}.webp"
                with Image.open(io.BytesIO(sample.data)) as image:
                    image.convert("RGB").save(
                        destination / path, lossless=True, method=4
                    )
            frames.append(
                {
                    "capture": str(t),
                    "delivery": str(sample.delivery_ns),
                    "image": path,
                    "state": state.data,
                    "position": [pose.data[0], pose.data[2]] if pose.data else None,
                    "accel_z": imu.data[2],
                }
            )
        for marker in rec.range("diagnostics/markers"):
            kind, detail = marker.data["kind"], marker.data["detail"]
            if kind == "tracking" and detail == "relocalized":
                kind = detail
            if kind not in EVENT_NAMES or (
                kind == "camera_fault" and detail != "begin"
            ):
                continue
            event = {"capture": str(marker.capture_ns), "label": EVENT_NAMES[kind]}
            if kind == "verified loop":
                match = rec.latest("slam/loops", marker.capture_ns)
                if match is None or match.capture_ns != marker.capture_ns:
                    raise ValueError("loop marker is missing its constraint")
                event["matched"] = str(match.data["matched_ns"])
            events.append(event)
    if (
        len(frames) != 236
        or sum(f["image"] is None for f in frames) != 6
        or len(events) != 6
    ):
        raise ValueError(
            "the exported event or exposure count differs from the audited run"
        )
    (destination / "recording.json").write_text(
        json.dumps(
            {"frames": frames, "events": events, "source_sha256": SHA256},
            separators=(",", ":"),
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    web = ROOT / "visualization/web"
    index = (web / "index.html").read_text(encoding="utf-8")
    (destination / "index.html").write_text(
        index.replace('data-source="local"', 'data-source="static"'), encoding="utf-8"
    )
    for asset in ("replay.css", "replay.js"):
        shutil.copyfile(web / asset, destination / asset)
    shutil.copyfile(
        ROOT / "docs/social-preview.jpg", destination / "social-preview.jpg"
    )
    (destination / ".nojekyll").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    build(args.recording, args.destination)
