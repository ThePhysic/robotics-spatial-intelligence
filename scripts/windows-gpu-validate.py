"""Run the built native viewer and spatial benchmark on a Windows hardware adapter."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path

from PIL import Image


def sha256(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def command(args, timeout=120):
    result = subprocess.run(
        args, capture_output=True, text=True, timeout=timeout, check=False
    )
    if result.returncode:
        raise RuntimeError(
            f"{Path(args[0]).name} exited {result.returncode}\n{result.stderr}\n{result.stdout}"
        )
    return result.stdout.strip()


def verify_hardware(label):
    if (
        "device_type: DiscreteGpu" not in label
        and "device_type: IntegratedGpu" not in label
    ):
        raise RuntimeError(f"wgpu did not report a discrete or integrated GPU: {label}")


def validate(binary_dir, recording, destination, timestamp):
    if os.name != "nt":
        raise RuntimeError("this check measures native Windows graphics")
    binary_dir, recording = binary_dir.resolve(), recording.resolve()
    destination.mkdir(exist_ok=True, parents=True)
    png = destination / "windows-gpu-replay.png"
    report = destination / "windows-gpu.json"
    if png.exists() or report.exists():
        raise FileExistsError(
            "choose an output directory without previous windows-gpu artifacts"
        )
    viewer = binary_dir / "p4-view.exe"
    measure = binary_dir / "examples" / "measure.exe"
    bench = json.loads(command([measure, "gpu"]))
    verify_hardware(bench["adapter"])
    if not bench["identical_pixels"]:
        raise ValueError("renderer benchmark pixel comparison failed")
    with tempfile.TemporaryDirectory(dir=destination) as temp:
        capture = Path(temp) / "window.png"
        smoke_line = command([viewer, recording, "--time", str(timestamp), "--smoke"])
        if f"desktop frame rendered at {timestamp} ns" not in smoke_line:
            raise ValueError(
                f"viewer did not resolve requested timeline frame: {smoke_line}"
            )
        verify_hardware(smoke_line)
        capture_line = command(
            [viewer, recording, "--time", str(timestamp), "--capture", capture]
        )
        verify_hardware(capture_line)
        with Image.open(capture) as im:
            im.load()
            width, height = im.size
            sampled = im.convert("RGB").resize((160, 85))
            colors = len(sampled.getcolors(maxcolors=160 * 85))
            if width < 640 or height < 400 or colors < 100:
                raise ValueError("desktop image is too small or lacks rendered content")
        result = {
            "os": platform.platform(),
            "target": "x86_64-pc-windows-msvc",
            "profile": "release",
            "recording": recording.name,
            "recording_bytes": recording.stat().st_size,
            "recording_sha256": sha256(recording),
            "capture_ns": timestamp,
            "viewer_sha256": sha256(viewer),
            "benchmark_binary_sha256": sha256(measure),
            "cargo_lock_sha256": sha256(
                Path(__file__).resolve().parents[1] / "visualization" / "Cargo.lock"
            ),
            "smoke": smoke_line,
            "capture": capture_line,
            "screenshot": {
                "width": width,
                "height": height,
                "sampled_colors": colors,
                "sha256": sha256(capture),
            },
            "spatial_microbenchmark": bench,
        }
        capture.replace(png)
        report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "binary_dir",
        type=Path,
        help="Cargo target release directory containing p4-view.exe",
    )
    p.add_argument("recording", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--time", type=int, default=17_400_000_000)
    args = p.parse_args()
    validate(args.binary_dir, args.recording, args.output, args.time)
