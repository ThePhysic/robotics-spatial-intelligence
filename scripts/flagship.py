"""Run the seeded loop, estimate poses, evaluate, and optionally pack a viewer recording."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.data import read_csv, read_frames
from evaluation.trajectory import poses, score, validate_states
from slam.loop_validation import evaluate


def evidence(run):
    estimate = run / "estimate"
    frames = read_frames(run / "observations")
    states = read_csv(estimate / "states.csv")
    schedule = [int(r["capture_ns"]) for r in frames]
    for name in ("online.csv", "trajectory.csv"):
        validate_states(states, schedule, poses(estimate / name))
    missing = {r["capture_ns"] for r in frames if not (r["rgb"] and r["depth"])}
    lost = {r["capture_ns"] for r in states if r["state"] == "lost"}
    recovered = [int(r["capture_ns"]) for r in states if r["state"] == "relocalized"]
    loops = read_csv(estimate / "loops.csv")
    if not missing or not missing <= lost:
        raise ValueError("injected dropout must be reported without a pose")
    if not any(t > max(map(int, missing)) for t in recovered) or not loops:
        raise ValueError("flagship did not demonstrate a recovery and a verified loop")
    validation = evaluate(run, estimate)
    if not validation["covered_revisit_keyframes"]:
        raise ValueError("no verified constraint matched a reference-defined revisit")
    return {
        "scenario": "indoor",
        "missing_capture_ns": sorted(map(int, missing)),
        "relocalized_ns": recovered,
        "verified_loops": loops,
        "final": score(run, estimate / "trajectory.csv"),
        "online": score(run, estimate / "online.csv"),
        "tracking": json.loads((estimate / "summary.json").read_text()),
        "loop_validation": validation,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sim", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--p4", type=Path, help="built Rust packer")
    a = p.parse_args()
    run = a.run.resolve()
    subprocess.run(
        [
            str(a.sim.resolve()),
            "run",
            str(ROOT / "simulation/scenarios/indoor.cfg"),
            str(run),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "slam",
            "track",
            "--observations",
            str(run / "observations"),
            "--output",
            str(run / "estimate"),
        ],
        check=True,
        cwd=ROOT,
    )
    result = evidence(run)
    (run / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")
    if a.p4:
        subprocess.run(
            [str(a.p4.resolve()), "pack", str(run), str(run / "session.p4db")],
            check=True,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
