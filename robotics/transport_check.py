"""Exercise actual DDS serialization, topic discovery, synchronization, pose and TF."""

import argparse
import json
import platform
import tempfile
import time
from pathlib import Path

import cv2
import rclpy
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import PoseStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu
from std_msgs.msg import Header
from tf2_msgs.msg import TFMessage

from evaluation.data import read_csv

from .mount import Mount
from .ros import LATCH, SENSOR, Live, Replay, ns, stamp


def check(observations):
    rclpy.init()
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory() as tmp:
        store = Path(tmp) / "observations"
        mount = Mount.read(Path(__file__).with_name("indoor-mount.json"))
        replay = Replay(observations)
        live = Live(
            store,
            mount,
            broadcast_mount=True,
            parameter_overrides=[Parameter("use_sim_time", value=True)],
        )
        probe = Node("p4_transport_probe")
        executor = SingleThreadedExecutor()
        for node in (replay, live, probe):
            executor.add_node(node)
        diagnostics, poses, clocks, imus, tf, static_tf = [], [], [], [], [], []
        metrics, pose_receipts = {}, {}

        def observe_diagnostic(msg):
            t, status = ns(msg.header.stamp), msg.status[0]
            diagnostics.append((t, status.message))
            if status.message in ("tracking", "relocalized", "degraded"):
                metrics[t] = {p.key: int(p.value) for p in status.values}

        def observe_pose(msg):
            t = ns(msg.header.stamp)
            pose_receipts[t] = time.monotonic_ns()
            poses.append(t)

        probe.create_subscription(
            DiagnosticArray, "diagnostics", observe_diagnostic, 10
        )
        probe.create_subscription(PoseStamped, "slam/pose", observe_pose, 10)
        probe.create_subscription(
            Clock, "/clock", lambda m: clocks.append(ns(m.clock)), 10
        )
        probe.create_subscription(
            Imu, "imu/data_raw", lambda m: imus.append(ns(m.header.stamp)), SENSOR
        )
        probe.create_subscription(
            TFMessage, "/tf", lambda m: tf.extend(m.transforms), 10
        )
        probe.create_subscription(
            TFMessage, "/tf_static", lambda m: static_tf.extend(m.transforms), LATCH
        )

        def wait_for(condition, timeout=10.0):
            stop = time.monotonic() + timeout
            while not condition():
                if time.monotonic() > stop:
                    raise TimeoutError(
                        f"DDS test deadline; diagnostics={diagnostics[-3:]}"
                    )
                executor.spin_once(timeout_sec=0.02)

        try:
            wait_for(
                lambda: all(
                    p.get_subscription_count()
                    for p in (
                        replay.rgb,
                        replay.depth,
                        replay.imu,
                        replay.gap,
                        replay.info_pub,
                        replay.clock_pub,
                        live.poses,
                        live.health,
                    )
                )
            )
            wait_for(lambda: bool(static_tf))
            events = replay.schedule()
            camera_events = [e for e in events if e[1] == 1]
            first = next(e for e in camera_events if e[3]["rgb"])
            missing = next(
                e for e in camera_events if e[0] > first[0] and not e[3]["rgb"]
            )
            recovered = next(
                e for e in camera_events if e[0] > missing[0] and e[3]["rgb"]
            )
            imu = next(e for e in events if e[1] == 0)
            replay.publish_calibration(replay_header(first))
            wait_for(lambda: live.tracker is not None)
            capture_start, dispatch_start = {}, {}
            for e in sorted([imu, first, missing, recovered]):
                t = int(e[3]["capture_ns"])
                if e == missing:
                    # DDS topics may arrive out of order even at the same logical time.
                    replay.gap.publish(replay_header(e))
                    wait_for(
                        lambda t=t: (t, "deadline awaiting ROS clock") in diagnostics
                    )
                if e[1] == 1 and e[3]["rgb"]:
                    capture_start[t] = time.monotonic_ns()
                    time.sleep((e[0] - t) / 1e9)
                    dispatch_start[t] = time.monotonic_ns()
                replay.deliver(e)
                wait_for(
                    lambda e=e, t=t: (
                        e[0] in clocks
                        and (
                            t in imus
                            if e[1] == 0
                            else any(
                                s == t and state != "deadline awaiting ROS clock"
                                for s, state in diagnostics
                            )
                        )
                    )
                )
            captures = [int(e[3]["capture_ns"]) for e in [first, missing, recovered]]
            wait_for(
                lambda: all(
                    t in poses and any(ns(m.header.stamp) == t for m in tf)
                    for t in (captures[0], captures[2])
                )
            )
            assert captures[1] not in poses
            assert (captures[1], "lost") in diagnostics
            assert (captures[2], "relocalized") in diagnostics
            frames = read_csv(store / "frames.csv")
            assert len(frames) == 3 and frames[1]["rgb"] == ""
            assert [int(r["capture_ns"]) for r in frames] == captures
            assert [int(r["delivery_ns"]) for r in frames] == [
                e[0] for e in (first, missing, recovered)
            ]
            assert len(read_csv(store / "imu.csv")) == 1
            assert all(
                m.child_frame_id == mount.body and m.header.frame_id == "map"
                for m in tf
            )
            tran = tf[0].transform.translation
            assert (
                max(
                    abs(v - e)
                    for v, e in zip(
                        (tran.x, tran.y, tran.z), mount.optical_from_body[:3, 3]
                    )
                )
                < 1e-6
            )
            mount_tf = next(m for m in static_tf if m.child_frame_id == mount.optical)
            assert (
                mount_tf.header.frame_id == mount.body
                and abs(mount_tf.transform.translation.z - 0.51) < 1e-6
            )
            late = recovered[0] + live.gap_ns + 300_000_000
            replay.clock_pub.publish(Clock(clock=stamp(late)))
            wait_for(
                lambda: any(
                    t == late and state == "delivery timeout"
                    for t, state in diagnostics
                )
            )
            assert len(read_csv(store / "frames.csv")) == 3 and late not in poses
            for t in poses:
                metrics[t]["replay_acquisition_to_pose_observer_wall_ns"] = (
                    pose_receipts[t] - capture_start[t]
                )
                metrics[t]["replay_dispatch_to_pose_observer_wall_ns"] = (
                    pose_receipts[t] - dispatch_start[t]
                )
            # Hold the consumer executor while an 8-sample burst enters two DDS histories.
            qos_seen = {1: [], 8: []}
            burst = replay.create_publisher(Header, "p4_qos_probe", 10)
            for depth, received in qos_seen.items():
                qos = QoSProfile(depth=depth, reliability=ReliabilityPolicy.RELIABLE)
                probe.create_subscription(
                    Header,
                    "p4_qos_probe",
                    lambda m, r=received: r.append(ns(m.stamp)),
                    qos,
                )
            wait_for(lambda: burst.get_subscription_count() == 2)
            for i in range(8):
                burst.publish(Header(stamp=stamp(i), frame_id="probe"))
            time.sleep(0.1)
            wait_for(lambda: len(qos_seen[8]) == 8 and 7 in qos_seen[1])
            assert qos_seen[1] == [7] and qos_seen[8] == list(range(8))
            return {
                "environment": {
                    "os": platform.freedesktop_os_release()["PRETTY_NAME"],
                    "python": platform.python_version(),
                    "opencv": cv2.__version__,
                    "rmw": rclpy.utilities.get_rmw_implementation_identifier(),
                    "cpu": next(
                        (
                            line.partition(":")[2].strip()
                            for line in Path("/proc/cpuinfo").read_text().splitlines()
                            if line.startswith("model name")
                        ),
                        platform.machine(),
                    ),
                    "image_pixels": [replay.config["width"], replay.config["height"]],
                },
                "transport": "ROS 2 Jazzy DDS, SingleThreadedExecutor",
                "poses_ns": poses,
                "diagnostics": diagnostics,
                "clock_delivery_ns": clocks,
                "imu_capture_ns": imus,
                "transform_ns": [ns(m.header.stamp) for m in tf],
                "static_mount": [mount.body, mount.optical],
                "recorded_delivery_ns": [int(r["delivery_ns"]) for r in frames],
                "recorded_frames": len(frames),
                "latency_by_capture_ns": metrics,
                "reliable_history_burst": qos_seen,
            }
        finally:
            executor.shutdown()
            for node in (probe, live, replay):
                node.destroy_node()
            rclpy.shutdown()


def replay_header(event):
    from std_msgs.msg import Header

    from .ros import OPTICAL, stamp

    return Header(frame_id=OPTICAL, stamp=stamp(event[3]["capture_ns"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("observations", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    result = json.dumps(check(a.observations), indent=2)
    print(result)
    if a.output:
        a.output.write_text(result + "\n")
