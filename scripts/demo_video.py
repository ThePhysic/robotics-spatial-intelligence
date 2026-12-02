"""Render an annotated, timestamped engineering film from an actual flagship recording."""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import av
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.data import read_csv
from evaluation.trajectory import poses


def film(run, output):
    frames = read_csv(run / "observations/frames.csv")
    states = {r["capture_ns"]: r for r in read_csv(run / "estimate/states.csv")}
    reference = poses(run / "reference/trajectory.csv")
    estimated = poses(run / "estimate/online.csv")
    first = min(reference.keys() & estimated.keys())
    alignment = reference[first] @ np.linalg.inv(estimated[first])
    points = np.array([r[:2, 3] for r in reference.values()])
    center = (points.max(axis=0) + points.min(axis=0)) / 2
    scale = 265 / max(float(np.ptp(points, axis=0).max()), 0.1)

    def pixel(vec):
        return tuple(
            np.rint(
                [595 + (vec[0] - center[0]) * scale, 208 - (vec[1] - center[1]) * scale]
            ).astype(int)
        )

    tracks = defaultdict(list)
    for row in read_csv(run / "estimate/tracks.csv"):
        tracks[row["capture_ns"]].append((int(float(row["u"])), int(float(row["v"]))))
    width, height = 800, 440
    ref_path, est_path = [], []
    loops = {r["capture_ns"] for r in read_csv(run / "estimate/loops.csv")}
    badges = []
    with av.open(str(output), "w") as movie:
        rate = 10**9 / (int(frames[1]["capture_ns"]) - int(frames[0]["capture_ns"]))
        stream = movie.add_stream("libx264", rate=round(rate))
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        for row in frames:
            stamp = row["capture_ns"]
            t = int(stamp)
            state = states[stamp]
            canvas = np.full((height, width, 3), (35, 29, 26), np.uint8)

            def label(s, xy, color=(235, 234, 225), size=0.55, canvas=canvas):
                cv2.putText(
                    canvas, s, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA
                )

            label("P4   /   Indoor RGB-D loop", (20, 30), size=0.78)
            label(f"{t / 1e9:05.1f} s", (693, 30))
            label("Camera and matched landmarks", (20, 65))
            label("Online pose and reference", (413, 65))
            if row["rgb"]:
                image = cv2.imread(str(run / "observations" / row["rgb"]))
                for uv in tracks[stamp]:
                    cv2.circle(image, uv, 1, (66, 241, 118), -1)
                canvas[90:360, 20:380] = cv2.resize(image, (360, 270))
            else:
                label("Camera interrupted", (62, 224), (110, 160, 255), 0.7)
            ref_path.append(pixel(reference[t][:2, 3]))
            if t in estimated:
                est_path.append(pixel((alignment @ estimated[t])[:2, 3]))
            if stamp in loops:
                badges.append(est_path[-1])
            if len(ref_path) > 1:
                cv2.polylines(
                    canvas, [np.array(ref_path)], False, (155, 161, 166), 3, cv2.LINE_AA
                )
            if est_path:
                for pt in est_path:
                    cv2.circle(canvas, pt, 1, (218, 187, 70), -1)
                if t in estimated:
                    cv2.circle(canvas, est_path[-1], 5, (218, 187, 70), -1)
            for pt in badges:
                cv2.circle(canvas, pt, 7, (85, 169, 244), 1, cv2.LINE_AA)
            label("Reference", (415, 373), (170, 175, 180))
            label("Estimate", (535, 373), (218, 187, 70))
            label("Loop", (650, 373), (85, 169, 244))
            label(
                f"{state['state'].upper()}    {state['inliers']} geometric inliers    {state['keyframes']} keyframes",
                (20, 416),
                size=0.64,
            )
            for packet in stream.encode(
                av.VideoFrame.from_ndarray(canvas, format="bgr24")
            ):
                movie.mux(packet)
        for packet in stream.encode():
            movie.mux(packet)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    film(a.run, a.output)
