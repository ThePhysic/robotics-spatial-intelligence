"""Black-box lifecycle, sensor ordering, timing and same-build replay checks."""

import csv
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

exe, original = sys.argv[1:]


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def hashes(directory):
    return {
        p.relative_to(directory): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in directory.rglob("*")
        if p.is_file()
    }


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    cfg = root / "test.cfg"
    text = Path(original).read_text().replace("duration_ms=23500", "duration_ms=300")
    text = text.replace("fault_start_ms=1800", "fault_start_ms=100").replace(
        "fault_duration_ms=600", "fault_duration_ms=100"
    )
    cfg.write_text(text)
    a, b, rt, step = [root / name for name in ["a", "b", "rt", "step"]]
    subprocess.run([exe, "run", cfg, a], check=True)
    subprocess.run([exe, "replay", a, b], check=True)
    subprocess.run([exe, "run", cfg, rt, "--mode", "realtime"], check=True)
    subprocess.run(
        [exe, "run", cfg, step, "--mode", "step"],
        input="step\nrun\n",
        text=True,
        check=True,
    )
    assert hashes(a) == hashes(b) == hashes(rt) == hashes(step)
    frames = read(a / "observations/frames.csv")
    assert len(frames) == 4 and not frames[1]["rgb"] and frames[2]["rgb"]
    assert all(
        20_000_000 <= int(f["delivery_ns"]) - int(f["capture_ns"]) <= 28_000_000
        for f in frames
        if f["rgb"]
    )
    events = read(a / "events.csv")
    times = [int(e["capture_ns"]) for e in events]
    assert times == sorted(times)
    assert [e["kind"] for e in events if int(e["capture_ns"]) == 100_000_000][:2] == [
        "camera_fault",
        "camera_missing",
    ]
    assert len(read(a / "observations/imu.csv")) == 31
    assert len(read(a / "reference/trajectory.csv")) == 4
    commands = root / "commands.csv"
    commands.write_text(
        "capture_ns,linear_mps,angular_rps\n"
        + "".join(f"{t},0.4,0.2\n" for t in range(0, 300_000_000, 10_000_000))
    )
    driven, driven_copy = root / "driven", root / "driven-copy"
    subprocess.run([exe, "run", cfg, driven, "--drive", commands], check=True)
    assert float(read(driven / "reference/trajectory.csv")[-1]["tx"]) > 0.07
    subprocess.run([exe, "replay", driven, driven_copy], check=True)
    assert hashes(driven) == hashes(driven_copy)
    commands.write_text("capture_ns,linear_mps,angular_rps\n10,nan,0\n")
    assert subprocess.run(
        [exe, "run", cfg, root / "bad-drive", "--drive", commands]
    ).returncode
    assert subprocess.run([exe, "run", cfg, a]).returncode
    stopped = root / "stopped"
    subprocess.run(
        [exe, "run", cfg, stopped, "--mode", "step"],
        input="quit\n",
        text=True,
        check=True,
    )
    assert (stopped / "INCOMPLETE").exists()
    assert subprocess.run([exe, "replay", stopped, root / "unused"]).returncode
    cfg.write_text(text + "\nwidth=20\n")
    assert subprocess.run([exe, "run", cfg, root / "invalid"]).returncode
