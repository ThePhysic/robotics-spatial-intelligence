"""Bounded simulation observation and motion requests for an optional P8 client."""

import argparse
import bisect
import csv
import json
import subprocess
import tempfile
from pathlib import Path

from evaluation.data import read_csv

ROOT = Path(__file__).resolve().parents[1]
MOTIONS = {"stop": (0.0, 0.0), "advance": (0.16, 0.0), "turn": (0.0, 0.35)}


def observe(run, stamp):
    result = {"query_ns": stamp}
    for name, filename in [
        ("tracking", "estimate/states.csv"),
        ("pose", "estimate/online.csv"),
        ("camera", "observations/frames.csv"),
        ("keyframe", "estimate/keyframes.csv"),
    ]:
        rows = read_csv(run / filename)
        times = [int(row["capture_ns"]) for row in rows]
        index = bisect.bisect_right(times, stamp) - 1
        result[name] = rows[index] if index >= 0 else None
    if not result["tracking"] or result["tracking"]["state"] not in {
        "tracking",
        "relocalized",
        "degraded",
    }:
        result["pose"] = None
    return result


def execute(binary, output, motion, duration_s):
    if motion not in MOTIONS or not 1 <= duration_s <= 5:
        raise ValueError("choose a supported movement lasting one to five seconds")
    # Exactly one command each fixed step, followed by one second at zero command.
    # This interface only launches p4-sim with its indoor scenario and a local drive log.
    linear, angular = MOTIONS[motion]
    with tempfile.TemporaryDirectory() as tmp:
        cfg = Path(tmp) / "motion.cfg"
        base = (ROOT / "simulation/scenarios/indoor.cfg").read_text().splitlines()
        overrides = {
            "duration_ms": str((duration_s + 1) * 1000),
            "step_ms": "10",
            "fault_duration_ms": "0",
            "fault_start_ms": "0",
        }
        cfg.write_text(
            "\n".join(
                k + "=" + overrides[k]
                if (k := line.split("=", 1)[0]) in overrides
                else line
                for line in base
            )
            + "\n"
        )
        path = Path(tmp) / "commands.csv"
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["capture_ns", "linear_mps", "angular_rps"])
            for ms in range(0, (duration_s + 1) * 1000, 10):
                w.writerow(
                    [
                        ms * 10**6,
                        linear if ms < duration_s * 1000 else 0.0,
                        angular if ms < duration_s * 1000 else 0.0,
                    ]
                )
        subprocess.run(
            [str(binary.resolve()), "run", str(cfg), str(output), "--drive", str(path)],
            check=True,
            timeout=120,
        )
    return {
        "motion": motion,
        "command_s": duration_s,
        "stop_s": 1,
        "complete": (output / "events.csv").is_file()
        and not (output / "INCOMPLETE").exists(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="op", required=True)
    q = sub.add_parser("observe")
    q.add_argument("run", type=Path)
    q.add_argument("stamp", type=int)
    m = sub.add_parser("execute")
    m.add_argument("binary", type=Path)
    m.add_argument("output", type=Path)
    m.add_argument("motion", choices=MOTIONS)
    m.add_argument("seconds", type=int)
    a = p.parse_args()
    result = (
        observe(a.run, a.stamp)
        if a.op == "observe"
        else execute(a.binary, a.output, a.motion, a.seconds)
    )
    print(json.dumps(result, indent=2))
