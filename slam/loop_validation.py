"""Evaluate measured loop relative poses and a reference-defined revisit opportunity count."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from evaluation.data import read_csv, require_finalized
from evaluation.trajectory import poses


def evaluate(session, estimate):
    require_finalized(session, session / "reference", estimate)
    ref = poses(session / "reference" / "trajectory.csv")
    kfs = sorted(poses(estimate / "keyframes.csv"))
    loops = read_csv(estimate / "loops.csv")
    # For this controlled indoor route, define close revisits independently from retrieval.
    # Distinct eligibility depends on returning after an excursion, not simple covisibility.
    opportunities = {}
    for i, t in enumerate(kfs):
        for j, prev in enumerate(kfs[: max(0, i - 4)]):
            if t - prev < 4_000_000_000:
                continue
            delta = np.linalg.solve(ref[prev], ref[t])
            if (
                np.linalg.norm(delta[:3, 3]) <= 0.5
                and Rotation.from_matrix(delta[:3, :3]).magnitude() < np.deg2rad(22.5)
                and any(
                    np.linalg.norm(ref[prev][:3, 3] - ref[s][:3, 3]) > 1.0
                    for s in kfs[j + 1 : i]
                )
            ):
                opportunities.setdefault(t, set()).add(prev)
    accurate, covered = 0, set()
    errors = []
    for row in loops:
        t, prev = int(row["capture_ns"]), int(row["matched_ns"])
        actual = np.linalg.solve(ref[prev], ref[t])
        measured = np.eye(4)
        measured[:3, 3] = [float(row["matched_" + axis]) for axis in ("tx", "ty", "tz")]
        measured[:3, :3] = Rotation.from_quat(
            [float(row["matched_q" + axis]) for axis in "xyzw"]
        ).as_matrix()
        err = np.linalg.solve(actual, measured)
        translation = np.linalg.norm(err[:3, 3])
        angle = np.rad2deg(Rotation.from_matrix(err[:3, :3]).magnitude())
        if translation < 0.2 and angle < 5:
            accurate += 1
            if prev in opportunities.get(t, ()):
                covered.add(t)
        errors.append(
            {
                "capture_ns": t,
                "matched_ns": prev,
                "translation_error_m": float(translation),
                "rotation_error_deg": float(angle),
            }
        )
    return {
        "emitted": len(loops),
        "accurate": accurate,
        "precision": accurate / len(loops) if loops else None,
        "revisit_keyframes": len(opportunities),
        "covered_revisit_keyframes": len(covered),
        "revisit_keyframe_recall": len(covered) / len(opportunities)
        if opportunities
        else None,
        "errors": errors,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("estimate", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.session, args.estimate), indent=2))
