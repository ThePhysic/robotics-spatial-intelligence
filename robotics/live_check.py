"""Run the real replay and tracking CLI processes on one recorded route in Jazzy."""

import argparse
import collections
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node

from evaluation.data import read_csv

from .ros import ns


def measure(observations, speed):
    source = read_csv(observations / "frames.csv")
    captures = {int(row["capture_ns"]): bool(row["rgb"]) for row in source}
    duration = (max(captures) - min(captures)) / 1e9
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("speed must be finite and positive")
    os.environ.setdefault("ROS_DOMAIN_ID", "103")
    rclpy.init()
    probe = Node("p4_live_benchmark")
    poses, diagnostics, timings = [], [], []
    probe.create_subscription(
        PoseStamped, "slam/pose", lambda m: poses.append(ns(m.header.stamp)), 100
    )

    def read_health(msg):
        state = msg.status[0]
        diagnostics.append((ns(msg.header.stamp), state.message))
        if state.message in ("tracking", "relocalized", "degraded"):
            timings.append({field.key: int(field.value) for field in state.values})

    probe.create_subscription(DiagnosticArray, "diagnostics", read_health, 200)

    def pump(done, timeout):
        end = time.monotonic() + timeout
        while not done():
            if time.monotonic() > end:
                raise TimeoutError("ROS live check deadline")
            rclpy.spin_once(probe, timeout_sec=0.05)

    base = [sys.executable, "-m", "robotics.ros"]
    with tempfile.TemporaryDirectory() as temp:
        recorded = Path(temp) / "observations"
        track = subprocess.Popen(
            [
                *base,
                "track",
                "--record",
                str(recorded),
                "--ros-args",
                "-p",
                "use_sim_time:=true",
            ]
        )
        replay = None
        try:
            pump(
                lambda: (
                    probe.count_publishers("slam/pose") > 0
                    and probe.count_subscribers("camera/image_rect_color") > 0
                ),
                20,
            )
            start = time.monotonic()
            replay = subprocess.Popen(
                [*base, "replay", str(observations), "--speed", str(speed)]
            )
            pump(
                lambda: replay.poll() is not None or track.poll() is not None,
                max(180, 6 * duration / speed),
            )
            if track.poll() is not None or replay.wait() != 0:
                raise RuntimeError("track or replay exited unexpectedly")
            finish = time.monotonic()
            # Drain the finite DDS history after the replay node exits.
            pump(lambda: time.monotonic() - finish > 2, 5)
        finally:
            if replay is not None and replay.poll() is None:
                replay.terminate()
                replay.wait(timeout=10)
            if track.poll() is None:
                track.send_signal(signal.SIGINT)
                track.wait(timeout=15)
            probe.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        if track.returncode or (recorded / "INCOMPLETE").exists():
            raise RuntimeError(
                f"live recorder did not close cleanly ({track.returncode})"
            )
        frames = read_csv(recorded / "frames.csv")
        received = {int(row["capture_ns"]): bool(row["rgb"]) for row in frames}
        if (
            not poses
            or len(received) != len(frames)
            or any(t not in captures or not captures[t] for t in poses)
        ):
            raise AssertionError("invalid live recording or unsupported pose")
        if any(captures[t] != has_image for t, has_image in received.items()):
            raise AssertionError("unexpected recorded RGB-D availability")
        if not all(b > a for a, b in pairwise(poses)):
            raise AssertionError("nonmonotonic output poses")
        return {
            "ros_domain": os.environ["ROS_DOMAIN_ID"],
            "input_duration_s": duration,
            "replay_speed": speed,
            "wall_s_including_process_start_and_discovery": finish - start,
            "scheduled_captures": len(source),
            "source_images": sum(captures.values()),
            "recorded_images": sum(received.values()),
            "recorded_missing_deadlines": len(received) - sum(received.values()),
            "source_deadlines_without_record": len(set(captures) - set(received)),
            "poses": len(poses),
            "scheduled_pose_coverage": len(poses) / len(source),
            "imu_samples_recorded": len(read_csv(recorded / "imu.csv")),
            "diagnostic_counts": dict(collections.Counter(s for _, s in diagnostics)),
            "pose_timing_p50_p95_ms": {
                key: (np.percentile([r[key] for r in timings], [50, 95]) / 1e6).tolist()
                for key in (
                    "capture_to_pair_ros_ns",
                    "tracking_wall_ns",
                    "pair_callback_to_pose_wall_ns",
                )
            },
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observations", type=Path)
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--update-report", type=Path)
    a = p.parse_args()
    result = measure(a.observations, a.speed)
    print(json.dumps(result, indent=2))
    if a.update_report:
        report = json.loads(a.update_report.read_text())
        report["continuous_cli_replay"] = result
        a.update_report.write_text(json.dumps(report, indent=2) + "\n")
