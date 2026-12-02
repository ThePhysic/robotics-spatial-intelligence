import pytest

from .sensor_comparison import cadence, timing


def frame(t, paired=True, delivery=None):
    return {
        "capture_ns": t,
        "delivery_ns": t if delivery is None else delivery,
        "rgb": "rgb.png" if paired else "",
        "depth": "depth.png" if paired else "",
    }


def test_public_capture_rate_signed_skew_and_unknown_delivery():
    times = [1_000_000_000, 1_100_000_000, 1_200_000_000]
    frames = [frame(times[0]), frame(times[1], False), frame(times[2])]
    association = [
        {
            "capture_ns": times[0],
            "depth_ns": times[0] - 3_000_000,
            "offset_ns": -3_000_000,
        },
        {
            "capture_ns": times[2],
            "depth_ns": times[2] + 5_000_000,
            "offset_ns": 5_000_000,
        },
    ]
    meta = {"selected": 3, "paired": 2, "rgb_frames": 7, "stride": 3}
    values = timing(frames, meta, association)
    assert values["source_rgb_hz"] == pytest.approx(30.0)
    assert values["selected_acquisitions"]["hz"] == pytest.approx(10.0)
    assert values["usable_pairs"]["hz"] == pytest.approx(5.0)
    assert values["signed_depth_minus_rgb_ms"]["median"] == 1.0
    assert values["absolute_rgb_depth_skew_ms"]["median"] == 4.0
    assert values["capture_to_delivery_ms"] is None
    assert (
        timing(frames, {**meta, "rgb_frames": 8}, association)["source_rgb_hz"] is None
    )
    with pytest.raises(ValueError, match="match usable"):
        timing(frames, meta, association[:-1])


def test_simulator_uses_delivered_samples_and_common_capture():
    result = timing(
        [
            frame(0, delivery=21_000_000),
            frame(100_000_000, False),
            frame(200_000_000, delivery=224_000_000),
        ],
        None,
        [],
    )
    assert result["capture_to_delivery_ms"]["count"] == 2
    assert result["capture_to_delivery_ms"]["median"] == 22.5
    assert result["absolute_rgb_depth_skew_ms"]["max"] == 0.0
    assert result["unpaired_acquisitions"] == 1
    with pytest.raises(ValueError, match="unique and increasing"):
        cadence([1, 1])
