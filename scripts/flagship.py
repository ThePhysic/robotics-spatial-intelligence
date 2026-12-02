"""Run the seeded loop, estimate poses, evaluate, and optionally pack a viewer recording."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.data import read_csv
from evaluation.trajectory import score


def evidence(run):
    estimate = run / "estimate"
    frames = read_csv(run / "observations/frames.csv")
    states = read_csv(estimate / "states.csv")
    if [r["capture_ns"] for r in states] != [r["capture_ns"] for r in frames]:
        raise ValueError("state coverage differs from input schedule")
    missing = {r["capture_ns"] for r in frames if not r["rgb"]}
    lost = {r["capture_ns"] for r in states if r["state"] == "lost"}
    recovered = [int(r["capture_ns"]) for r in states if r["state"] == "relocalized"]
    loops = read_csv(estimate / "loops.csv")
    captures = {r["capture_ns"] for r in read_csv(estimate / "trajectory.csv")}
    if not missing or missing & captures or not missing <= lost:
        raise ValueError("injected dropout must be reported without a pose")
    if not any(t > max(map(int, missing)) for t in recovered) or not loops:
        raise ValueError("flagship did not demonstrate a recovery and a verified loop")
    return {
        "scenario": "indoor",
        "missing_capture_ns": sorted(map(int, missing)),
        "relocalized_ns": recovered,
        "verified_loops": loops,
        "final": score(run, estimate / "trajectory.csv"),
        "online": score(run, estimate / "online.csv"),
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
