# Robotics Spatial Intelligence

[![Robotics platform CI](https://github.com/ThePhysic/robotics-spatial-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/ThePhysic/robotics-spatial-intelligence/actions/workflows/ci.yml)
![C++20](https://img.shields.io/badge/simulation-C%2B%2B20-245a81)
![ROS 2 Jazzy](https://img.shields.io/badge/middleware-ROS%202%20Jazzy-245a81)
![Rust / wgpu](https://img.shields.io/badge/viewer-Rust%20%2F%20wgpu-077962)

A camera-equipped robot drives a loop through a simulated indoor environment. At **1.8 s** its camera stops delivering images. Six scheduled exposures are missing, and the visual estimator marks tracking lost. It recovers on the image captured at **2.4 s**. At **17.4 s**, the estimator verifies its first loop against an earlier keyframe.

**[Open the interactive replay](https://thephysic.github.io/robotics-spatial-intelligence/)** · [Download the native recording or Rerun export](https://github.com/ThePhysic/robotics-spatial-intelligence/releases/tag/flagship-v2) · [Watch the annotated run](reports/indoor-loop.mp4) · [Reproduce locally](docs/quickstart.md)

![Native Rust desktop viewer on an RTX 4060, showing RGB feature tracks, a spatial map, trajectories, and telemetry at the first verified loop](reports/windows-gpu-replay.png)

[Windows GPU capture and setup](reports/windows-gpu.md) · [Linux/WSLg viewer capture](visualization/benchmarks/flagship-desktop.png)

## Measured results

| System | Result | Measurement boundary |
| --- | --- | --- |
| Deterministic simulation | **8.16× real time** median; three runs per vehicle produced identical output hashes | Seeded indoor run on the tested Bullet build with memory-backed output. [Dynamics and repeatability](simulation/reports/dynamics.json) |
| Indoor RGB-D SLAM | **2.37 cm** rigid-aligned position RMSE after correction; **3.62 cm** online | 230 of 236 scheduled poses. All four emitted loop constraints passed the independent pose check and covered three of nine reference-defined revisit keyframes. [Run and failure intervals](reports/flagship.json) |
| Temporal indexing | **5.00 µs** indexed vs **477.80 µs** forced scan | Median for 200 paired latest-at-time IMU header queries on the original ~95 MB recording with a warm filesystem cache. [Viewer benchmarks](visualization/benchmarks/README.md) |
| Desktop memory | **145 MiB peak RSS** for an **808.7 MB** recording | WSL desktop process opened 1,024 uncompressed frames, sought to 30 s, rendered one frame and exited. [Memory workload](visualization/benchmarks/README.md) |
| Native GPU rendering | **0.452 → 0.082 ms** per UI update | Median spatial pass on RTX 4060 / D3D12, 40,000 points at 640 × 480. Four orbits per 20 updates; identical final pixels. [Hardware results](reports/windows-gpu.md) |

![Three measured before-and-after comparisons for the simulated camera renderer, local bundle adjustment, and native GPU viewport](docs/benchmarks.png)

The simulator chart shows median total wall time for eight 320 × 240 views with matching pixels. The optimizer chart shows seven paired solves of a three-keyframe window with 181 observations. The GPU result times the spatial pass through GPU completion. Full-window and display latency have separate measurement boundaries. [Camera renderer samples](simulation/reports/render.csv) · [Bundle adjustment profile](slam/results/window-profile.json) · [GPU methodology](reports/windows-gpu.md)

## Architecture

```mermaid
flowchart LR
  cfg[Seeded scenario and control log] --> sim[C++ clock, Bullet and RGB-D renderer]
  sim --> obs[Registered RGB-D observations]
  ros[ROS 2 replay or sensor adapter] --> obs
  public[Public dataset adapter] --> obs
  obs --> track[Visual feature tracking]
  track --> map[Keyframes, bundle adjustment and verified loops]
  sim --> ref[Isolated reference trajectory]
  map --> ev[Independent evaluation]
  ref --> ev
  obs --> pack[Rust recording and temporal index]
  map --> pack
  ref --> pack
  pack --> view[GPU desktop viewer]
  pack --> sdk[SDK and browser replay]
```

| Component | Where to start |
| --- | --- |
| C++20 simulator | [Time and event ordering, ground and aerial dynamics, sensor models](simulation/README.md) |
| Visual SLAM | [Geometric tracking, sparse mapping, nonlinear optimization and ablations](slam/README.md) |
| Rust telemetry | [Recording, desktop viewer, SDKs and Rerun interoperability](visualization/README.md) |
| ROS 2 | [Calibration, frame conventions, transport and recording](robotics/README.md) |
| System interfaces | [Data flow, ground-truth isolation and cross-project integrations](docs/architecture.md) |

## Public dataset evaluation

| Sequence | Estimated / scheduled exposures | Paired RGB-D inputs | Rigid-aligned position RMSE |
| --- | ---: | ---: | ---: |
| TUM Freiburg 2 Pioneer 360 | 97 / 409 (23.7%) | 279 | 14.18 cm |
| Bonn Balloon | 146 / 147 (99.3%) | 146 | 6.88 cm |

TUM includes 130 selected exposures without a matching depth frame and 182 matched pairs without an estimate. Bonn compares aligned camera and motion-capture marker positions because the marker-to-camera extrinsic is unverified. Each method is scored on its own supported samples. The comparison includes the OpenCV RGB-D ICP baseline and all untracked intervals. [Alignment and reproduction](docs/evaluation.md) · [Trajectory plots](reports/public-trajectories.png) · [Sequence-level data](reports/public-evaluation.json)

The estimator uses registered RGB and depth. The IMU is simulated, recorded and displayed as separate telemetry. Public datasets provide independent physical observations. Deployment on a project-operated mobile robot and sustained onboard performance remain unvalidated. ROS 2 replay coverage depends on load. [Sensor comparison](reports/sensor-comparison.md) · [ROS transport measurements](robotics/README.md)

## Run and inspect

The Docker quickstart builds the C++20 simulator, runs its tests, and writes a complete indoor run with camera and IMU data, estimates, isolated reference poses and an evaluation report. From a POSIX shell at the repository root:

```sh
mkdir -p work
docker build -t rsi-platform .
docker run --rm -v "$PWD/work:/out" rsi-platform
```

The output is `work/indoor/evaluation.json`. Use the quickstart guide for native builds, viewer installation, estimated disk use and troubleshooting. The hosted replay runs in a browser without a local installation. [Quickstart](docs/quickstart.md) · [Replay and release provenance](docs/replay.md) · [Engineering evidence](docs/portfolio.md) · [Rights and third-party attribution](docs/attribution.md)
