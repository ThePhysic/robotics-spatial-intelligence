"""Score full selected RGB-D workloads and regenerate the trajectory comparison figure."""

import argparse
import json
import platform
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy

from .data import read_csv, read_frames
from .trajectory import interpolate, poses, rigid_alignment, score, validate_states


def report(runs, output):
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "architecture": platform.machine(),
        },
        "protocol": "Complete selected sequences with one-to-one RGB-D matching. Each dataset entry records the stride and tolerance. Processing times include decode and estimation.",
        "sequences": {},
    }
    fig, axes = plt.subplots(
        1, len(runs), figsize=(5 * len(runs), 4.3), squeeze=False, layout="constrained"
    )
    for ax, run in zip(axes[0], runs):
        dataset = json.loads((run / "dataset.json").read_text())
        if dataset["sequence"] in report["sequences"]:
            raise ValueError(f"duplicate sequence {dataset['sequence']}")
        data = {"dataset": dataset}
        report["sequences"][dataset["sequence"]] = data
        truth = poses(run / "reference/trajectory.csv")
        stamps = sorted(truth)
        expected = [int(r["capture_ns"]) for r in read_frames(run / "observations")]
        line = np.array(
            [truth[t][:2, 3] for t in stamps if expected[0] <= t <= expected[-1]]
        )
        if len(line):
            ax.plot(*line.T, c="#646a73", lw=1.5, label="Motion capture")
        for method, color, label in [
            ("baseline", "#bf671c", "OpenCV RGB-D ICP"),
            ("estimate", "#13688a", "P4"),
        ]:
            filename = run / method / "trajectory.csv"
            result = score(run, filename)
            states = read_csv(run / method / "states.csv")
            trajectory = poses(filename)
            validate_states(states, expected, trajectory)
            elapsed = np.array([float(r["processing_ms"]) for r in states])
            if not np.isfinite(elapsed).all() or np.any(elapsed < 0):
                raise ValueError("invalid processing time")
            result["processing_ms"] = {
                "median": float(np.median(elapsed)),
                "p95": float(np.percentile(elapsed, 95)),
            }
            data[method] = result
            ref = {
                t: p
                for t in trajectory
                if (p := interpolate(truth, stamps, t)) is not None
            }
            if result["ate_se3_rmse_m"] is not None:
                x = np.array([trajectory[t][:3, 3] for t in ref])
                y = np.array([ref[t][:3, 3] for t in ref])
                rot, tr = rigid_alignment(x, y)
                # Points avoid visually bridging lost intervals.
                aligned = x @ rot.T + tr
                ax.scatter(
                    aligned[:, 0],
                    aligned[:, 1],
                    s=6,
                    alpha=0.75,
                    c=color,
                    label=f"{label} ({result['coverage']:.0%} coverage)",
                )
        ax.set(
            aspect="equal",
            xlabel="reference x (m)",
            ylabel="reference y (m)",
            title=dataset["sequence"].replace("rgbd_dataset_", "").replace("rgbd_", ""),
        )
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.savefig(output / "public-trajectories.png", dpi=145)
    plt.close(fig)
    (output / "public-evaluation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    report(a.runs, a.output)
