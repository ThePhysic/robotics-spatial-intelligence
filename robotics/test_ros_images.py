"""Run inside the Jazzy image to exercise ROS message layouts."""

from types import SimpleNamespace

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
from rclpy.parameter import Parameter
from sensor_msgs.msg import CameraInfo, Image, Imu
from std_msgs.msg import Header

from evaluation.data import read_csv

from .ros import Live, Replay, array, depth_mm, image_msg, ns, stamp


def test_padded_big_endian_depth():
    msg = Image(
        height=2,
        width=2,
        encoding="16UC1",
        is_bigendian=1,
        step=6,
        data=bytes.fromhex("000103e8ffff 01001000ffff"),
    )
    np.testing.assert_array_equal(depth_mm(msg), [[1, 1000], [256, 4096]])


def test_metric_depth_invalid_values():
    src = np.array([[np.nan, -1.0, 0.0, 1.25, 100.0]], dtype="<f4")
    msg = Image(height=1, width=5, encoding="32FC1", step=20, data=src.tobytes())
    np.testing.assert_array_equal(depth_mm(msg), [[0, 0, 0, 1250, 0]])


def test_rejects_invalid_stride_and_non_depth_encoding():
    with pytest.raises(ValueError):
        array(Image(height=1, width=3, encoding="rgb8", step=3, data=bytes(3)))
    with pytest.raises(ValueError):
        depth_mm(Image(height=1, width=1, encoding="bgr8", step=3, data=bytes(3)))


def test_recording_can_begin_with_a_missing_camera(tmp_path):
    store = tmp_path / "observations"
    rclpy.init()
    try:
        node = Live(store)
        header = Header(stamp=stamp(90), frame_id="camera_optical")
        try:
            node.missing(header)
            info = CameraInfo(header=header, height=64, width=96)
            info.p = [100.0, 0.0, 48.0, 0.0, 0.0, 100.0, 32.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            node.info(info)
            node.check_silence()
            assert read_csv(store / "frames.csv")[0]["rgb"] == ""
        finally:
            node.destroy_node()
        replay = Replay(store)
        try:
            messages = []
            replay.gap = replay.info_pub = SimpleNamespace(publish=messages.append)
            (event,) = replay.schedule()
            replay.deliver(event)
            assert isinstance(messages[0], CameraInfo) and messages[1] == header
        finally:
            replay.destroy_node()
    finally:
        rclpy.shutdown()


def test_delayed_clock_and_asynchronous_rgbd_round_trip(tmp_path, monkeypatch):
    store = tmp_path / "observations"
    rclpy.init()
    try:
        live = Live(
            store,
            parameter_overrides=[
                Parameter("use_sim_time", value=True),
                Parameter("sync_tolerance_ns", value=10),
            ],
        )
        clock = SimpleNamespace(nanoseconds=100)
        monkeypatch.setattr(
            live, "get_clock", lambda: SimpleNamespace(now=lambda: clock)
        )

        def header(t, frame):
            return Header(stamp=stamp(t), frame_id=frame)

        frame = "front_optical"
        try:
            info = CameraInfo(header=header(100, frame), height=64, width=96)
            info.p = [100.0, 0.0, 48.0, 0.0, 0.0, 100.0, 32.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            live.info(info)
            gray = np.zeros((64, 96), np.uint8)
            depth = np.full((64, 96), 1000, np.uint16)
            live.receive("rgb", image_msg(gray, "mono8", header(200, frame)))
            live.receive("depth", image_msg(depth, "16UC1", header(204, frame)))
            live.record_imu(Imu(header=header(202, "chassis_imu")))
            assert read_csv(store / "frames.csv") == []
            clock.nanoseconds = 202
            live.check_silence()
            live.flush_imus()
            assert read_csv(store / "frames.csv") == []
            clock.nanoseconds = 205
            live.check_silence()
            assert read_csv(store / "timing.csv")[0]["pair_offset_ns"] == "4"
            # Calibration transitions must retire images already buffered.
            clock.nanoseconds = 210
            live.receive("rgb", image_msg(gray, "mono8", header(210, frame)))
            info.binning_x = 2
            live.info(info)
            info.binning_x = 0
            live.info(info)
            live.receive("depth", image_msg(depth, "16UC1", header(210, frame)))
            assert len(read_csv(store / "frames.csv")) == 1
        finally:
            live.destroy_node()

        replay = Replay(store)
        try:
            events = replay.schedule()
            assert [v[0] for v in events] == [202, 205]
            headers = []
            sink = SimpleNamespace(publish=lambda msg: headers.append(msg.header))
            replay.rgb = replay.depth = replay.imu = sink
            for event in events:
                replay.deliver(event)
            assert [(ns(h.stamp), h.frame_id) for h in headers] == [
                (202, "chassis_imu"),
                (200, frame),
                (204, frame),
            ]

            # Earlier dataset imports approximated the delivery time with RGB capture.
            rows = read_csv(store / "frames.csv")
            assert rows[0]["delivery_ns"] == "205"
            (store / "frames.csv").write_text(
                "capture_ns,delivery_ns,rgb,depth\n200,200,images/200-rgb.png,images/200-depth.png\n"
            )
            (store / "timing.csv").unlink()
            (store / "association.csv").write_text(
                "capture_ns,depth_ns,offset_ns\n200,204,4\n"
            )
            assert replay.schedule()[1][0] == 204
            (store / "association.csv").write_text("capture_ns,depth_ns,offset_ns\n")
            with pytest.raises(ValueError, match="missing RGB-D timing"):
                replay.schedule()
        finally:
            replay.destroy_node()
    finally:
        rclpy.shutdown()
