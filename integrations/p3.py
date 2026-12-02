"""Build a relocatable input bundle for P3's p3.robot_replay.encode(root)."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from evaluation.data import image_path, paired_schedule, require_finalized


def export(observations, output):
    require_finalized(observations, observations.parent)
    output.mkdir(parents=True, exist_ok=False)
    (output / "INCOMPLETE").write_text("Sensor export in progress.\n")
    work = output / "work"
    images = work / "frames"
    images.mkdir(parents=True)
    rows, depth_times = paired_schedule(observations)
    times = list(sorted(depth_times))
    if not times:
        raise ValueError("no camera exposures")
    pts = [round((t - times[0]) / 1e9 * 1000) for t in times]
    if len(set(pts)) != len(pts):
        raise ValueError("P3 millisecond video timestamps would collide")
    session_path = observations / "session.json"
    session = json.loads(session_path.read_text()) if session_path.exists() else {}
    manifest_sha = hashlib.sha256(
        (observations / "frames.csv").read_bytes()
    ).hexdigest()
    with (work / "tum-sensors.jsonl").open("x") as f:
        for r in rows:
            if not r["rgb"] or not r["depth"]:
                continue
            t = int(r["capture_ns"])
            row = {
                "recording_id": output.name,
                "rgb_timestamp_ns": t,
                "depth_timestamp_ns": depth_times[t],
                "relative_s": (t - times[0]) / 1e9,
                "delivery_ns": int(r["delivery_ns"]),
                "frame_id": session.get("optical_frame", "camera_optical"),
                "source_manifest_sha256": manifest_sha,
            }
            for kind in ("rgb", "depth"):
                source = image_path(observations, r[kind])
                target = images / f"{t}-{kind}{source.suffix}"
                shutil.copyfile(source, target)
                row[kind + "_path"] = target.relative_to(output).as_posix()
            f.write(json.dumps(row) + "\n")
    shutil.copyfile(observations / "calibration.json", work / "calibration.json")
    shutil.copyfile(observations / "frames.csv", work / "source-frames.csv")
    for name in ("association.csv", "timing.csv", "session.json"):
        if (observations / name).exists():
            shutil.copyfile(observations / name, work / name)
    (output / "INCOMPLETE").unlink()
    return {
        "exposures": len(times),
        "scheduled": len(rows),
        "source_manifest_sha256": manifest_sha,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observations", type=Path)
    p.add_argument("bundle", type=Path)
    a = p.parse_args()
    print(json.dumps(export(a.observations, a.bundle), indent=2))
