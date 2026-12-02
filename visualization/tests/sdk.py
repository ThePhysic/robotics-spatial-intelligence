"""Cross-language and live WAL conformance. Run with Python >=3.10 and the built p4 binary."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from p4telemetry import Recording, Writer


def run(binary):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "python.p4db"
        with Writer(path) as writer:
            for kind, timestamp, data, delivery in [
                ("scalar", 2.5, 2, None),
                ("scalar", True, 1, None),
                ("scalar", 2, 1, "3"),
                ("scalar", 2**63, 1, None),
                ("vector", 2, {"x": 1}, None),
                ("scalar", 2, False, None),
                ("pose", 2, [False, 0, 0, 0, 0, 0, 1], None),
            ]:
                try:
                    writer.log("invalid", kind, timestamp, data, delivery_ns=delivery)
                except (TypeError, ValueError):
                    pass
                else:
                    raise AssertionError((kind, timestamp, data, delivery))
            writer.log("accel/x", "scalar", 11, 5.5, delivery_ns=13)
            writer.log("accel/x", "scalar", 4, 1.5)
            writer.flush()
            live = json.loads(subprocess.check_output([binary, "inspect", path]))
            assert not live["complete"]
            value = json.loads(
                subprocess.check_output([binary, "seek", path, "accel/x", "11"])
            )
            assert value["data"] == 5.5 and value["header"]["delivery_ns"] == 13
            writer.log("accel/x", "scalar", 11, None)
            try:
                writer.log("accel/x", "vector", 12, [5])
            except ValueError:
                pass
            else:
                raise AssertionError("kind conflict accepted")
        with Recording(path) as reader:
            assert reader.complete and reader.latest("accel/x", 11).missing
            assert [s.capture_ns for s in reader.range("accel/x")] == [4, 11, 11]
        rust = Path(tmp) / "rust.p4db"
        log = {
            "entity": {"path": "world/cloud", "frame": "world", "kind": "points"},
            "capture_ns": -17,
            "delivery_ns": 3,
            "data": [[3.0, 2.0, -1.0]],
        }
        subprocess.run(
            [binary, "live", rust], input=json.dumps(log) + "\n", text=True, check=True
        )
        with Recording(rust) as reader:
            sample = reader.latest("world/cloud", 0)
            assert (
                reader.complete
                and sample.capture_ns == -17
                and sample.data == log["data"]
            )
        for kind, data in [
            ("pose", [0] * 7),
            ("scalar", False),
            ("vector", {"x": 3}),
            ("points", [[1, 2]]),
        ]:
            log["entity"]["kind"] = kind
            log["data"] = data
            invalid = Path(tmp) / f"invalid-{kind}.p4db"
            result = subprocess.run(
                [binary, "live", invalid],
                check=False,
                input=json.dumps(log),
                text=True,
                capture_output=True,
            )
            assert result.returncode != 0
            with Recording(invalid) as rec:
                assert not rec.complete and list(rec.range("world/cloud")) == []
    print(
        "Python → Rust, live visibility, duplicate timestamps and Rust → Python passed"
    )


if __name__ == "__main__":
    run(sys.argv[1])
