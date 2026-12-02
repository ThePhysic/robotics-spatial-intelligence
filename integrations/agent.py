"""Bounded simulation observation and motion requests for an optional P8 client."""

import argparse
import csv
import json
import subprocess
import tempfile
from pathlib import Path

from evaluation.data import paired_schedule, read_csv, require_finalized
from evaluation.trajectory import validate_states

ROOT = Path(__file__).resolve().parents[1]
MOTIONS = {"stop": (0.0, 0.0), "advance": (0.16, 0.0), "turn": (0.0, 0.35)}


def observe(run, stamp):
    observations, estimates = run / "observations", run / "estimate"
    require_finalized(run, observations, estimates)
    frames, _ = paired_schedule(observations)
    states = read_csv(estimates / "states.csv")
    online = {int(r["capture_ns"]): r for r in read_csv(estimates / "online.csv")}
    validate_states(states, [int(r["capture_ns"]) for r in frames], online)
    keyframes = {int(r["capture_ns"]) for r in read_csv(estimates / "keyframes.csv")}
    if not keyframes <= online.keys():
        raise ValueError("keyframe has no online pose")
    camera = next((r for r in reversed(frames) if int(r["delivery_ns"]) <= stamp), None)
    result = {
        "query_ns": stamp,
        "tracking": None,
        "pose": None,
        "camera": camera,
        "keyframe": None,
    }
    for frame, state in zip(frames, states):
        # Offline tracking processes captures in order and may be waiting for an older pair.
        if int(frame["delivery_ns"]) > stamp:
            break
        t = int(frame["capture_ns"])
        result.update(tracking=state, pose=online.get(t))
        if t in keyframes:
            result["keyframe"] = online[t]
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
