"""Optional Rerun SDK regression checks. Run with PYTHONPATH=python."""

import tempfile
import unittest
from pathlib import Path

from export_rerun import export
from p4telemetry import Writer


class ExportTests(unittest.TestCase):
    def test_incomplete_snapshot_and_existing_destination(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "input.p4db"
            destination = root / "result.rrd"
            with Writer(source) as writer:
                writer.log("temperature", "scalar", 12, 32.5)
                writer.flush()
                with self.assertRaisesRegex(ValueError, "incomplete P4"):
                    export(source, destination)
                self.assertFalse(destination.exists())
                existing = root / "existing.rrd"
                existing.write_bytes(b"retained")
                with self.assertRaisesRegex(ValueError, "incomplete P4"):
                    export(source, existing)
                self.assertEqual(existing.read_bytes(), b"retained")
            with self.assertRaises(FileExistsError):
                export(source, existing)
            self.assertEqual(existing.read_bytes(), b"retained")
            export(source, destination)
            self.assertGreater(destination.stat().st_size, 0)

    def test_decode_failure_leaves_no_partial_rrd(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "invalid-camera.p4db"
            destination = root / "result.rrd"
            with Writer(source) as writer:
                writer.log("camera/rgb", "color", 4, b"invalid image", frame="camera")
            with self.assertRaises(OSError):
                export(source, destination)
            self.assertFalse(destination.exists())
            self.assertEqual(list(root.glob(".p4-rerun-*")), [])


if __name__ == "__main__":
    unittest.main()
