"""Import the TUM and Bonn registered RGB-D datasets without exposing reference poses."""

import argparse
import bisect
import csv
import json
import os
import shutil
from decimal import Decimal
from pathlib import Path

POSE = ["capture_ns", "tx", "ty", "tz", "qx", "qy", "qz", "qw"]
FRAMES = ["capture_ns", "delivery_ns", "rgb", "depth"]


def require_finalized(*sources):
    for source in sources:
        if (source / "INCOMPLETE").exists():
            raise ValueError(f"incomplete source recording: {source}")


def table(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def read_frames(observations):
    rows = read_csv(observations / "frames.csv")
    previous = -1
    for row in rows:
        capture, delivery = int(row["capture_ns"]), int(row["delivery_ns"])
        if capture <= previous or delivery < capture:
            raise ValueError("captures must increase and delivery must follow capture")
        previous = capture
    if not rows:
        raise ValueError("empty acquisition schedule")
    return rows


def read_depth_times(observations):
    """Read independently stamped RGB-D associations, including live ROS captures."""
    sources = [
        ("association.csv", "capture_ns", "depth_ns", "offset_ns"),
        ("timing.csv", "rgb_capture_ns", "depth_capture_ns", "pair_offset_ns"),
    ]
    present = [s for s in sources if (observations / s[0]).is_file()]
    if len(present) > 1:
        raise ValueError("ambiguous depth timing sidecars")
    pairs = {}
    for filename, rgb_key, depth_key, offset_key in present:
        used = set()
        for row in read_csv(observations / filename):
            rgb, depth = int(row[rgb_key]), int(row[depth_key])
            if min(rgb, depth) < 0 or rgb in pairs or depth in used:
                raise ValueError("invalid or duplicate RGB-D acquisition timestamp")
            if depth - rgb != int(row[offset_key]):
                raise ValueError("depth offset disagrees with acquisition timestamps")
            pairs[rgb] = depth
            used.add(depth)
    return pairs


def paired_schedule(observations):
    """Return RGB slots and depth captures, upgrading legacy public delivery stamps."""
    rows = read_frames(observations)
    paired = {int(r["capture_ns"]) for r in rows if r["rgb"] and r["depth"]}
    depth_times = read_depth_times(observations)
    public = (observations / "association.csv").is_file()
    if public or (observations / "timing.csv").is_file():
        if set(depth_times) != paired:
            raise ValueError("depth sidecar must cover every usable RGB-D pair")
    else:
        depth_times = {t: t for t in paired}
    for row in rows:
        capture, delivery = int(row["capture_ns"]), int(row["delivery_ns"])
        if depth_times.get(capture, capture) > delivery:
            if not public:
                raise ValueError("pair delivered before depth capture")
            row["delivery_ns"] = str(depth_times[capture])
    return rows, depth_times


def image_path(root, name):
    path = (root / name).resolve()
    if not name or not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"invalid image path {name}")
    return path


def timed(path, *, keep_first=False):
    rows = {}
    for line in path.read_text().splitlines():
        parts = line.partition("#")[0].split()
        if parts:
            ns = int(Decimal(parts[0]) * 1_000_000_000)
            if ns in rows:
                if keep_first:
                    continue
                raise ValueError(f"duplicate timestamp in {path}")
            rows[ns] = parts[1:]
    return dict(sorted(rows.items()))


def associate(rgb, depth, tolerance):
    """One-to-one association, minimum time difference first, deterministic ties."""
    candidates = []
    stamps = sorted(depth)
    for t in rgb:
        begin = bisect.bisect_left(stamps, t - tolerance)
        end = bisect.bisect_right(stamps, t + tolerance)
        candidates.extend((abs(t - d), t, d) for d in stamps[begin:end])
    result, used = {}, set()
    for _, t, d in sorted(candidates):
        if t not in result and d not in used:
            result[t] = d
            used.add(d)
    return result


def prepare(source, output, family, stride=3):
    import cv2
    import numpy as np

    if family not in {"bonn", "tum"}:
        raise ValueError(f"unsupported dataset family {family}")
    if stride < 1 or output.exists():
        raise ValueError("choose a new output and a positive stride")
    rgb, depth = timed(source / "rgb.txt"), timed(source / "depth.txt")
    # TUM motion-capture timestamps are rounded and occasionally repeat.
    ground_truth = timed(source / "groundtruth.txt", keep_first=True)
    stamps = list(rgb)[::stride]
    pairs = associate(stamps, depth, 20_000_000)
    if family == "bonn":
        fx, fy, cx, cy = 542.822841, 542.576870, 315.593520, 237.756098
        distortion = np.array([0.039903, -0.099343, -0.000730, -0.000144, 0])
    else:
        # TUM recommends ROS default pinhole for registered RGB-D images.
        fx, fy, cx, cy = 525.0, 525.0, 319.5, 239.5
        distortion = None
    root = output / "observations"
    (root / "images").mkdir(parents=True)
    (output / "INCOMPLETE").write_text("Dataset import is still in progress.\n")
    (output / "reference").mkdir()
    calibration = {
        "width": 640,
        "height": 480,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "depth_scale": 5000,
    }
    (root / "calibration.json").write_text(json.dumps(calibration, indent=2))
    if distortion is not None:
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        maps = cv2.initUndistortRectifyMap(
            k, distortion, None, k, (640, 480), cv2.CV_32FC1
        )
    frames, offsets = [], []
    for t in stamps:
        if t not in pairs:
            frames.append([t, t, "", ""])
            continue
        d = pairs[t]
        paths = []
        for kind, filename in [("rgb", rgb[t][0]), ("depth", depth[d][0])]:
            src = image_path(source, filename)
            target = root / "images" / f"{t}-{kind}.png"
            if distortion is None:
                try:
                    os.link(src, target)
                except OSError:
                    shutil.copyfile(src, target)
            else:
                im = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
                if im is None or im.shape[:2] != (480, 640):
                    raise ValueError(f"invalid RGB-D image {src}")
                interpolation = (
                    cv2.INTER_NEAREST if kind == "depth" else cv2.INTER_LINEAR
                )
                if not cv2.imwrite(str(target), cv2.remap(im, *maps, interpolation)):
                    raise OSError(target)
            paths.append(target.relative_to(root).as_posix())
        frames.append([t, max(t, d), *paths])
        offsets.append([t, d, d - t])
    table(root / "frames.csv", FRAMES, frames)
    table(root / "association.csv", ["capture_ns", "depth_ns", "offset_ns"], offsets)
    table(
        output / "reference/trajectory.csv",
        POSE,
        ([t, *v] for t, v in ground_truth.items()),
    )
    metadata = {
        "family": family,
        "sequence": source.name,
        "rgb_frames": len(rgb),
        "depth_frames": len(depth),
        "stride": stride,
        "selected": len(stamps),
        "paired": len(pairs),
        "tolerance_ns": 20_000_000,
        "delivery_clock": "Earliest logical pair availability at the later exposure. Transport time is unknown.",
        "rectified": distortion is not None,
    }
    (output / "dataset.json").write_text(json.dumps(metadata, indent=2))
    (output / "INCOMPLETE").unlink()
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--family", required=True, choices=["tum", "bonn"])
    parser.add_argument("--stride", type=int, default=3)
    a = parser.parse_args()
    print(json.dumps(prepare(a.source, a.output, a.family, a.stride), indent=2))
