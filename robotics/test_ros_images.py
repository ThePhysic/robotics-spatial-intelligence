"""Run inside the Jazzy image to exercise ROS message layouts."""

import numpy as np
import pytest

pytest.importorskip("rclpy")
from sensor_msgs.msg import Image

from .ros import array, depth_mm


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
