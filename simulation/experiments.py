"""Repeat complete workloads with cold output directories and compare every byte."""

import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
import subprocess
import tempfile
import time
from pathlib import Path


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def digest(root):
    h = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        h.update(path.relative_to(root).as_posix().encode() + b"\0")
        with path.open("rb") as stream:
            h.update(hashlib.file_digest(stream, "sha256").digest())
    return h.hexdigest()


def summarize(root, vehicle):
    frames = rows(root / "observations/frames.csv")
    valid = [f for f in frames if f["rgb"]]
    lags = [(int(f["delivery_ns"]) - int(f["capture_ns"])) / 1e6 for f in valid]
    imu = rows(root / "observations/imu.csv")
    trajectory = rows(root / "reference/trajectory.csv")
    positions = [[float(row[k]) for k in ("tx", "ty", "tz")] for row in trajectory]
    facts = {
        "duration_s": int(trajectory[-1]["capture_ns"]) / 1e9,
        "scheduled_frames": len(frames),
        "images": len(valid),
        "imu_samples": len(imu),
        "camera_delay_ms_min_mean_max": [min(lags), statistics.mean(lags), max(lags)],
        "path_length_m": sum(math.dist(a, b) for a, b in zip(positions, positions[1:])),
        "file_bytes": sum(p.stat().st_size for p in root.rglob("*") if p.is_file()),
    }
    stationary = [float(r["az"]) - 9.80665 for r in imu if int(r["capture_ns"]) < 1e9]
    facts["stationary_accel_z_mean_error_mps2"] = statistics.mean(stationary)
    facts["stationary_accel_z_std_mps2"] = statistics.pstdev(stationary)
    if vehicle == "ground":
        circle = [abs(math.hypot(x, y) - 1.45) for x, y, _ in positions]
        facts["circular_path_radial_rmse_m"] = math.sqrt(
            statistics.mean(x * x for x in circle)
        )
        target = 2.6 + 0.08 + 2 * math.pi * 1.45 / 0.55
        i = min(
            range(len(frames)),
            key=lambda n: abs(int(frames[n]["capture_ns"]) * 1e-9 - target),
        )
        facts["lap_return_capture_s"] = int(frames[i]["capture_ns"]) * 1e-9
        facts["lap_return_distance_m"] = math.dist(positions[0], positions[i])
    else:
        hover = [p for p, f in zip(positions, frames) if int(f["capture_ns"]) <= 2e9]
        facts["initial_hover_max_displacement_m"] = max(
            math.dist(p, hover[0]) for p in hover
        )
        facts["camera_altitude_range_m"] = [
            min(p[2] for p in positions),
            max(p[2] for p in positions),
        ]
    return facts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sim", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("request at least two repetitions")
    binary = args.sim.resolve()
    report = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "scenarios": {},
    }
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        report["cpu"] = next(
            line.partition(":")[2].strip()
            for line in cpuinfo.read_text().splitlines()
            if line.startswith("model name")
        )
    for vehicle, name in (("ground", "indoor"), ("aerial", "aerial")):
        scenario = Path(__file__).parent / "scenarios" / f"{name}.cfg"
        elapsed, hashes = [], []
        for rep in range(args.repeats):
            with tempfile.TemporaryDirectory(prefix="p4-sim-experiment-") as tmp:
                root = Path(tmp) / "run"
                start = time.perf_counter()
                subprocess.run([binary, "run", scenario, root], check=True)
                elapsed.append(time.perf_counter() - start)
                hashes.append(digest(root))
                facts = summarize(root, vehicle)
        if len(set(hashes)) != 1:
            raise RuntimeError("same-build recording mismatch: " + str(hashes))
        facts.update(
            {
                "run_tree_sha256": hashes[0],
                "wall_s": elapsed,
                "real_time_factor_median": facts["duration_s"]
                / statistics.median(elapsed),
            }
        )
        report["scenarios"][name] = facts
    text = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
