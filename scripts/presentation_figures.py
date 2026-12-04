"""Render presentation images from recorded measurements and a native capture."""

import csv
import json
from pathlib import Path
from statistics import median

import matplotlib
from PIL import Image, ImageDraw, ImageFont, ImageOps

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def benchmarks():
    with (ROOT / "simulation/reports/render.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    scalar, tiled = (
        median(float(r["elapsed_ms"]) for r in rows if r["tiled"] == group)
        for group in ("0", "1")
    )
    solve = load("slam/results/window-profile.json")["median_by_method"]
    gpu = load("reports/windows-gpu.json")["spatial_microbenchmark"]
    figure, panels = plt.subplots(1, 3, figsize=(10.5, 2.65), layout="constrained")
    for ax, name, unit, labels, values in [
        (
            panels[0],
            "RGB-D rendering",
            "ms / 8 views",
            ["Full scan", "Tile culling"],
            [scalar, tiled],
        ),
        (
            panels[1],
            "Local bundle adjustment",
            "ms / solve",
            ["Scalar", "Batched"],
            [solve["scalar"]["solve_ms"], solve["batch"]["solve_ms"]],
        ),
        (
            panels[2],
            "D3D12 spatial pass",
            "ms / UI update",
            ["Every update", "Cached"],
            [
                gpu["redraw_every_update_ms"]["median"],
                gpu["retain_static_viewport_ms"]["median"],
            ],
        ),
    ]:
        ax.barh(labels, values, color=["#9caab7", "#077962"], height=0.48)
        ax.invert_yaxis()
        ax.set_title(name, loc="left", weight="bold", fontsize=11)
        ax.set_xlabel(unit)
        ax.set_xlim(0, max(values) * 1.29)
        ax.tick_params(left=False, labelsize=9)
        ax.spines[["top", "right", "left"]].set_visible(False)
        for y, value in enumerate(values):
            digits = 3 if max(values) < 1 else 1
            ax.annotate(
                f"{value:.{digits}f}",
                (value, y),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
            )
    figure.savefig(ROOT / "docs/benchmarks.png", dpi=142, facecolor="#f7f9fa")
    plt.close(figure)


def social():
    cover = Image.new("RGB", (1280, 640), "#10171e")
    with Image.open(ROOT / "reports/windows-gpu-replay.png") as screenshot:
        # Retain the native camera and spatial views, with their overlay and map.
        view = screenshot.crop((0, 156, 1784, 865))
        view = ImageOps.contain(view, (1152, 378), Image.Resampling.LANCZOS)
        cover.paste(view, (64, 225))
    draw = ImageDraw.Draw(cover)
    fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"

    def label(xy, value, size, color, bold=False):
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        draw.text(
            xy, value, fill=color, font=ImageFont.truetype(str(fonts / name), size)
        )

    label((64, 46), "ROBOTICS RESEARCH PLATFORM", 23, "#75e2c1", True)
    label((61, 86), "Robotics Spatial Intelligence", 57, "#edf3f6", True)
    label(
        (65, 168),
        "Deterministic simulation · RGB-D SLAM · Rust visualization",
        27,
        "#b3c8d5",
    )
    cover.save(ROOT / "docs/social-preview.jpg", quality=90, optimize=True)


if __name__ == "__main__":
    benchmarks()
    social()
