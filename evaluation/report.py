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

from .data import read_csv
from .trajectory import interpolate, poses, rigid_alignment, score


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
        "protocol": "Every third RGB exposure, <=20 ms one-to-one depth match, complete selected sequences, one run per method; timings include decode and estimation, shared host.",
        "sequences": {},
    }
    fig, axes = plt.subplots(
        1, len(runs), figsize=(5 * len(runs), 4.3), squeeze=False, layout="constrained"
    )
    for ax, run in zip(axes[0], runs):
        dataset = json.loads((run / "dataset.json").read_text())
        data = {"dataset": dataset}
        report["sequences"][dataset["sequence"]] = data
        truth = poses(run / "reference/trajectory.csv")
        stamps = sorted(truth)
        expected = [
            int(r["capture_ns"]) for r in read_csv(run / "observations/frames.csv")
        ]
        line = np.array(
            [truth[t][:2, 3] for t in stamps if expected[0] <= t <= expected[-1]]
        )
        ax.plot(*line.T, c="#646a73", lw=1.5, label="Motion capture")
        for method, color, label in [
            ("baseline", "#bf671c", "OpenCV RGB-D ICP"),
            ("estimate", "#13688a", "P4"),
        ]:
            filename = run / method / "trajectory.csv"
            result = score(run, filename)
            states = read_csv(run / method / "states.csv")
            elapsed = [float(r["processing_ms"]) for r in states]
            result["processing_ms"] = {
                "median": float(np.median(elapsed)),
                "p95": float(np.percentile(elapsed, 95)),
            }
            if dataset["family"] == "bonn":
                # The published physical marker-to-optical transform mixes scaling and rotation.
                # Its marker origins support aligned positional ATE. Avoid an unvalidated optical RPE.
                for field in [
                    "ate_first_pose_rmse_m",
                    "rpe_1s_translation_rmse_m",
                    "rpe_1s_rotation_rmse_deg",
                    "rpe_pairs",
                ]:
                    result.pop(field, None)
                result["orientation_reference"] = (
                    "Marker-to-optical extrinsics unverified; position alignment only."
                )
            data[method] = result
            trajectory = poses(filename)
            ref = {
                t: p
                for t in trajectory
                if (p := interpolate(truth, stamps, t)) is not None
            }
            if len(ref) >= 3:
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
