"""ROS 2 Jazzy replay and live tracking over registered, rectified RGB-D topics."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from rosgraph_msgs.msg import Clock
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image, Imu
from std_msgs.msg import Header
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from evaluation.data import FRAMES, image_path, read_csv
from slam.geometry import Camera
from slam.tracker import Tracker

from .mount import Mount
from .sync import PairBuffer

SENSOR = qos_profile_sensor_data
LATCH = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
OPTICAL = "camera_optical"


def stamp(ns):
    sec, nanosec = divmod(int(ns), 10**9)
    return Time(sec=sec, nanosec=nanosec)


def ns(stamped):
    return stamped.sec * 10**9 + stamped.nanosec


def array(msg):
    layouts = {
        "bgr8": (np.uint8, 3),
        "rgb8": (np.uint8, 3),
        "mono8": (np.uint8, 1),
        "16UC1": (np.uint16, 1),
        "mono16": (np.uint16, 1),
        "32FC1": (np.float32, 1),
    }
    dtype, ch = layouts[msg.encoding]
    dtype = np.dtype(dtype).newbyteorder(">" if msg.is_bigendian else "<")
    if (
        not msg.width
        or not msg.height
        or msg.step < msg.width * ch * dtype.itemsize
        or len(msg.data) != msg.height * msg.step
    ):
        raise ValueError("invalid image strides")
    result = np.ndarray(
        (msg.height, msg.width, ch),
        dtype=dtype,
        buffer=msg.data,
        strides=(msg.step, ch * dtype.itemsize, dtype.itemsize),
    )
    return result.squeeze(axis=2) if ch == 1 else result


def depth_mm(msg):
    src = array(msg)
    if msg.encoding == "32FC1":
        valid = np.isfinite(src) & (src > 0) & (src <= 65.535)
        result = np.zeros(src.shape, np.uint16)
        result[valid] = np.rint(src[valid] * 1000).astype(np.uint16)
        return result
    if msg.encoding not in ("16UC1", "mono16"):
        raise ValueError("depth must be uint16 millimetres or float32 metres")
    return src.astype(np.uint16, copy=False)


def image_msg(image, encoding, header):
    im = np.ascontiguousarray(image)
    return Image(
        header=header,
        height=im.shape[0],
        width=im.shape[1],
        encoding=encoding,
        is_bigendian=int(sys.byteorder == "big"),
        step=im.strides[0],
        data=im.tobytes(),
    )


class Replay(Node):
    def __init__(self, observations):
        super().__init__("p4_replay")
        self.root = observations
        if (observations / "INCOMPLETE").exists() or (
            observations.parent / "INCOMPLETE"
        ).exists():
            raise ValueError("incomplete recording")
        self.config = json.loads((observations / "calibration.json").read_text())
        Camera(
            **{
                k: self.config[k]
                for k in ("width", "height", "fx", "fy", "cx", "cy", "depth_scale")
            }
        )
        self.clock_pub = self.create_publisher(Clock, "/clock", 10)
        self.info_pub = self.create_publisher(CameraInfo, "camera/camera_info", LATCH)
        self.rgb = self.create_publisher(Image, "camera/image_rect_color", SENSOR)
        self.depth = self.create_publisher(Image, "camera/depth_registered", SENSOR)
        self.imu = self.create_publisher(Imu, "imu/data_raw", SENSOR)
        self.gap = self.create_publisher(Header, "camera/missing", 10)

    def publish_calibration(self, h):
        k = self.config
        fx, fy, cx, cy = [float(k[key]) for key in ("fx", "fy", "cx", "cy")]
        info = CameraInfo(
            header=h, width=k["width"], height=k["height"], distortion_model="plumb_bob"
        )
        info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        info.r = np.eye(3).ravel().tolist()
        info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        self.info_pub.publish(info)

    def schedule(self):
        # Delivery order drives the replay clock. Header stamps retain acquisition time.
        rows = [
            (int(r["delivery_ns"]), 1, i, r)
            for i, r in enumerate(read_csv(self.root / "frames.csv"))
        ]
        if (self.root / "imu.csv").exists():
            rows.extend(
                (int(r["delivery_ns"]), 0, i, r)
                for i, r in enumerate(read_csv(self.root / "imu.csv"))
            )
        for delivered, kind, _, row in rows:
            capture = int(row["capture_ns"])
            if capture < 0 or delivered < capture:
                raise ValueError(
                    "recording has inconsistent capture and delivery times"
                )
            if kind == 1 and bool(row["rgb"]) != bool(row["depth"]):
                raise ValueError("incomplete RGB-D payload references")
        return sorted(rows)

    def deliver(self, event):
        delivered, kind, _, row = event
        self.clock_pub.publish(Clock(clock=stamp(delivered)))
        h = Header(
            stamp=stamp(row["capture_ns"]), frame_id="imu" if kind == 0 else OPTICAL
        )
        if kind == 0:
            msg = Imu(header=h)
            msg.orientation_covariance[0] = -1.0
            for axis in "xyz":
                setattr(msg.linear_acceleration, axis, float(row["a" + axis]))
                setattr(msg.angular_velocity, axis, float(row["g" + axis]))
            self.imu.publish(msg)
        elif not row["rgb"] or not row["depth"]:
            self.gap.publish(h)
        else:
            self.publish_calibration(h)
            bgr = cv2.imread(str(image_path(self.root, row["rgb"])))
            raw = cv2.imread(
                str(image_path(self.root, row["depth"])), cv2.IMREAD_UNCHANGED
            )
            shape = (self.config["height"], self.config["width"])
            if (
                bgr is None
                or raw is None
                or raw.dtype != np.uint16
                or raw.shape != shape
                or bgr.shape[:2] != shape
            ):
                raise ValueError("invalid registered RGB-D capture")
            converted = np.rint(raw.astype(float) * (1000 / self.config["depth_scale"]))
            converted[(converted > 65535) | (converted < 0)] = 0
            self.rgb.publish(image_msg(bgr, "bgr8", h))
            self.depth.publish(image_msg(converted.astype(np.uint16), "16UC1", h))


class Live(Node):
    def __init__(self, record=None, mount=None, broadcast_mount=False, **node_options):
        super().__init__("p4_visual_tracking", **node_options)
        tolerance = self.declare_parameter("sync_tolerance_ns", 0).value
        capacity = self.declare_parameter("sync_capacity", 8).value
        self.gap_ns = self.declare_parameter("gap_timeout_ns", 500_000_000).value
        if self.gap_ns <= 0:
            raise ValueError("gap_timeout_ns must be positive")
        self.sync = PairBuffer(tolerance, capacity)
        self.tracker = None
        self.calibration_valid = False
        self.frame = ""
        self.record = record
        self.manifest = None
        self.imu_manifest = None
        self.timing_file = None
        self.health_file = None
        self.record_failed = False
        self.last_pair_received = None
        self.silent = False
        self.pending_gaps = {}
        self.mount = mount
        self.health_lock = Lock()
        self.visual_group = MutuallyExclusiveCallbackGroup()
        self.poses = self.create_publisher(PoseStamped, "slam/pose", 10)
        self.health = self.create_publisher(DiagnosticArray, "diagnostics", 10)
        self.tf = TransformBroadcaster(self)
        if broadcast_mount:
            if mount is None:
                raise ValueError("--broadcast-mount requires --mount")
            self.static_tf = StaticTransformBroadcaster(self)
            self.static_tf.sendTransform(
                rigid_message(
                    Header(frame_id=mount.body), mount.optical, mount.body_from_optical
                )
            )
        # Volatile subscription also matches live drivers with volatile CameraInfo.
        self.create_subscription(
            CameraInfo,
            "camera/camera_info",
            self.info,
            SENSOR,
            callback_group=self.visual_group,
        )
        for key, topic in [
            ("rgb", "camera/image_rect_color"),
            ("depth", "camera/depth_registered"),
        ]:
            self.create_subscription(
                Image,
                topic,
                lambda m, k=key: self.receive(k, m),
                SENSOR,
                callback_group=self.visual_group,
            )
        self.create_subscription(
            Header, "camera/missing", self.missing, 10, callback_group=self.visual_group
        )
        if record:
            self.record.mkdir(parents=True, exist_ok=False)
            (self.record / "INCOMPLETE").write_text("live recording open\n")
            self.imu_manifest = (self.record / "imu.csv").open("x", newline="")
            self.imu_rows = csv.writer(self.imu_manifest)
            self.imu_rows.writerow(
                ["capture_ns", "delivery_ns", "ax", "ay", "az", "gx", "gy", "gz"]
            )
            self.health_file = (self.record / "health.csv").open("x", newline="")
            self.health_rows = csv.writer(self.health_file)
            self.health_rows.writerow(
                ["stamp_ns", "state", "sync_dropped", "pair_offset_ns", "metrics_json"]
            )
            depth = self.declare_parameter("imu_queue_depth", 64).value
            if not 1 <= depth <= 4096:
                raise ValueError("imu_queue_depth must be 1 through 4096")
            imu_qos = QoSProfile(depth=depth, reliability=ReliabilityPolicy.BEST_EFFORT)
            self.create_subscription(Imu, "imu/data_raw", self.record_imu, imu_qos)
        self.create_timer(
            min(0.1, self.gap_ns / 2e9),
            self.check_silence,
            callback_group=self.visual_group,
        )

    def info(self, msg):
        if not msg.header.frame_id or (
            self.mount and msg.header.frame_id != self.mount.optical
        ):
            self.diagnostic(msg.header, "calibration frame mismatch")
            return
        if (
            msg.binning_x > 1
            or msg.binning_y > 1
            or msg.roi.x_offset
            or msg.roi.y_offset
            or (
                msg.roi.width not in (0, msg.width)
                or msg.roi.height not in (0, msg.height)
            )
        ):
            self.calibration_valid = False
            self.diagnostic(msg.header, "publish full-frame rectified calibration")
            return
        try:
            camera = Camera(
                msg.width, msg.height, msg.p[0], msg.p[5], msg.p[2], msg.p[6], 1000
            )
        except ValueError as error:
            self.calibration_valid = False
            self.diagnostic(msg.header, str(error))
            return
        if self.tracker:
            if camera != self.tracker.camera or msg.header.frame_id != self.frame:
                self.calibration_valid = False
                self.tracker.lost = True
                self.tracker.last = None
                self.diagnostic(msg.header, "camera changed; start a new session")
            else:
                self.calibration_valid = True
            return
        self.frame = msg.header.frame_id
        self.tracker = Tracker(camera)
        self.calibration_valid = True
        if self.record:
            (self.record / "images").mkdir()
            (self.record / "calibration.json").write_text(
                json.dumps(vars(camera), indent=2)
            )
            metadata = {
                "schema_version": 1,
                "optical_frame": self.frame,
                "use_sim_time": self.get_parameter("use_sim_time").value,
                "receipt_clock": "node ROS clock at completed pair or IMU callback",
                "camera_info": {
                    "k": list(msg.k),
                    "d": list(msg.d),
                    "r": list(msg.r),
                    "p": list(msg.p),
                    "distortion_model": msg.distortion_model,
                },
            }
            if self.mount:
                metadata["body_frame"] = self.mount.body
                metadata["body_from_optical"] = self.mount.body_from_optical.tolist()
            (self.record / "session.json").write_text(json.dumps(metadata, indent=2))
            self.manifest = (self.record / "frames.csv").open("x", newline="")
            self.rows = csv.writer(self.manifest)
            self.rows.writerow(FRAMES)
            self.manifest.flush()
            self.timing_file = (self.record / "timing.csv").open("x", newline="")
            self.timings = csv.writer(self.timing_file)
            self.timings.writerow(
                [
                    "rgb_capture_ns",
                    "depth_capture_ns",
                    "pair_receipt_ns",
                    "pair_offset_ns",
                ]
            )

    def record_imu(self, msg):
        if self.imu_manifest is None:
            return
        capture = ns(msg.header.stamp)
        receipt = self.get_clock().now().nanoseconds
        values = [
            getattr(v, k)
            for v in (msg.linear_acceleration, msg.angular_velocity)
            for k in "xyz"
        ]
        if receipt < capture or not np.isfinite(values).all():
            self.diagnostic(msg.header, "invalid IMU value or clock")
            return
        self.imu_rows.writerow([capture, receipt, *values])
        self.imu_manifest.flush()

    def check_silence(self):
        now = self.get_clock().now().nanoseconds
        self.flush_gaps(now)
        if (
            self.last_pair_received is not None
            and not self.silent
            and now - self.last_pair_received > self.gap_ns
        ):
            self.note_silence(stamp(now))

    def note_silence(self, when):
        self.silent = True
        # A delivery outage has no known acquisition timestamp.
        self.tracker.lost = True
        self.tracker.last = None
        self.diagnostic(Header(stamp=when, frame_id=self.frame), "delivery timeout")

    def diagnostic(self, h, state, offset=0, **metrics):
        valid = state in ("tracking", "relocalized")
        status = DiagnosticStatus(
            name="p4/visual_tracking",
            hardware_id=self.frame,
            message=state,
            level=DiagnosticStatus.OK if valid else DiagnosticStatus.WARN,
        )
        status.values = [
            KeyValue(key="pair_offset_ns", value=str(offset)),
            KeyValue(key="sync_dropped", value=str(self.sync.dropped)),
        ]
        status.values.extend(
            KeyValue(key=key, value=str(value)) for key, value in metrics.items()
        )
        self.health.publish(DiagnosticArray(header=h, status=[status]))
        if self.health_file:
            with self.health_lock:
                self.health_rows.writerow(
                    [ns(h.stamp), state, self.sync.dropped, offset, json.dumps(metrics)]
                )
                self.health_file.flush()

    def missing(self, h):
        t = ns(h.stamp)
        if h.frame_id != self.frame:
            return
        received = self.get_clock().now().nanoseconds
        if received < t:
            if self.get_parameter("use_sim_time").value:
                if (
                    t not in self.pending_gaps
                    and len(self.pending_gaps) >= self.sync.capacity
                ):
                    old = self.pending_gaps.pop(min(self.pending_gaps))
                    self.diagnostic(old, "pending deadline queue overflow")
                self.pending_gaps[t] = h
                self.diagnostic(
                    h, "deadline awaiting ROS clock", original_receipt_ros_ns=received
                )
                return
            self.diagnostic(h, "capture ahead of ROS clock")
            return
        self.pending_gaps.pop(t, None)
        if self.tracker and (
            self.tracker.last_timestamp is None or t > self.tracker.last_timestamp
        ):
            self.tracker.update(t)
            self.sync.advance(t)
            self.silent = True
            self.diagnostic(h, "lost")
            if self.manifest:
                self.rows.writerow([t, received, "", ""])
                self.manifest.flush()

    def flush_gaps(self, now):
        for t in sorted(t for t in self.pending_gaps if t <= now):
            self.missing(self.pending_gaps.pop(t))

    def receive(self, kind, msg):
        entered = time.monotonic_ns()
        self.flush_gaps(self.get_clock().now().nanoseconds)
        if not self.calibration_valid or msg.header.frame_id != self.frame:
            self.diagnostic(msg.header, "awaiting compatible calibration")
            return
        pair = self.sync.push(kind, ns(msg.header.stamp), msg)
        if pair is None:
            return
        t, offset, rgb, depth = pair
        received = self.get_clock().now().nanoseconds
        if received < max(t, t + offset):
            self.diagnostic(rgb.header, "capture ahead of ROS clock")
            return
        if (
            self.tracker.last_timestamp is not None
            and not self.tracker.lost
            and t - self.tracker.last_timestamp > self.gap_ns
        ):
            self.note_silence(rgb.header.stamp)
        self.last_pair_received = received
        self.silent = False
        try:
            im = array(rgb)
            if rgb.encoding == "rgb8":
                im = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
            if rgb.encoding not in ("rgb8", "bgr8", "mono8"):
                raise ValueError("unsupported color encoding")
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im
            raw = depth_mm(depth)
            if gray.shape != raw.shape or gray.shape != (
                self.tracker.camera.height,
                self.tracker.camera.width,
            ):
                raise ValueError("images do not match calibration")
        except (ValueError, KeyError, cv2.error) as error:
            self.get_logger().warning(str(error))
            self.missing(rgb.header)
            return
        if self.manifest:
            names = [f"images/{t}-{k}.png" for k in ("rgb", "depth")]
            if not all(
                cv2.imwrite(str(self.record / n), v) for n, v in zip(names, [im, raw])
            ):
                raise OSError("recording image write failed")
            self.rows.writerow([t, received, *names])
            self.timings.writerow([t, t + offset, received, offset])
            self.timing_file.flush()
            self.manifest.flush()
        began_tracking = time.monotonic_ns()
        state, frame, _ = self.tracker.update(t, gray, raw)
        tracking_ns = time.monotonic_ns() - began_tracking
        metrics = {
            "capture_to_pair_ros_ns": received - t,
            "tracking_wall_ns": tracking_ns,
        }
        if state not in ("tracking", "degraded", "relocalized"):
            self.diagnostic(rgb.header, state, offset, **metrics)
            return
        pose = PoseStamped(header=Header(stamp=rgb.header.stamp, frame_id="map"))
        xyz = frame.pose[:3, 3]
        quat = Rotation.from_matrix(frame.pose[:3, :3]).as_quat()
        for axis, value in zip("xyz", xyz):
            setattr(pose.pose.position, axis, float(value))
        for axis, value in zip("xyzw", quat):
            setattr(pose.pose.orientation, axis, float(value))
        self.poses.publish(pose)
        metrics["pair_callback_to_pose_wall_ns"] = time.monotonic_ns() - entered
        self.diagnostic(rgb.header, state, offset, **metrics)
        if self.mount:
            tf = rigid_message(
                pose.header, self.mount.body, frame.pose @ self.mount.optical_from_body
            )
        else:
            tf = rigid_message(pose.header, "tracked_camera_optical", frame.pose)
        self.tf.sendTransform(tf)

    def destroy_node(self):
        for stream in (
            self.manifest,
            self.imu_manifest,
            self.timing_file,
            self.health_file,
        ):
            if stream:
                stream.close()
        if self.manifest and not self.record_failed:
            (self.record / "INCOMPLETE").unlink(missing_ok=True)
        return super().destroy_node()


def rigid_message(header, child, matrix):
    msg = TransformStamped(header=header, child_frame_id=child)
    for k, v in zip("xyz", matrix[:3, 3]):
        setattr(msg.transform.translation, k, float(v))
    for k, v in zip("xyzw", Rotation.from_matrix(matrix[:3, :3]).as_quat()):
        setattr(msg.transform.rotation, k, float(v))
    return msg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    tracking = sub.add_parser("track")
    tracking.add_argument("--record", type=Path)
    tracking.add_argument("--mount", type=Path)
    tracking.add_argument("--broadcast-mount", action="store_true")
    replay = sub.add_parser("replay")
    replay.add_argument("observations", type=Path)
    replay.add_argument("--speed", type=float, default=1.0)
    replay.add_argument("--discovery-seconds", type=float, default=1.0)
    argv = rclpy.utilities.remove_ros_args(args=sys.argv)
    a = parser.parse_args(argv[1:])
    rclpy.init()
    cv2.setNumThreads(1)
    node = None
    executor = None
    try:
        if a.cmd == "track":
            node = Live(
                a.record, Mount.read(a.mount) if a.mount else None, a.broadcast_mount
            )
            executor = MultiThreadedExecutor(num_threads=2)
            executor.add_node(node)
            executor.spin()
        else:
            if not np.isfinite(a.speed) or a.speed <= 0:
                raise ValueError("speed must be finite and positive")
            node = Replay(a.observations)
            events = node.schedule()
            time.sleep(a.discovery_seconds)
            start = time.monotonic()
            for event in events:
                target = start + (event[0] - events[0][0]) / 1e9 / a.speed
                time.sleep(max(0, target - time.monotonic()))
                node.deliver(event)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except BaseException:
        if isinstance(node, Live):
            node.record_failed = True
        raise
    finally:
        if executor:
            executor.shutdown()
        if node:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
