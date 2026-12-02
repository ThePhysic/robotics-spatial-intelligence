# Robotics Spatial Intelligence

A camera-equipped robot drives a loop through a simulated indoor environment. At 1.8 s its camera stops delivering images. Six scheduled exposures are missing, the visual estimator marks tracking lost, and it recovers on the image captured at 2.4 s. Open the Rust viewer at either timestamp to inspect what the camera saw, which features supported a pose, and how the reference and estimate subsequently diverged. [Annotated 23.5-second recording](reports/indoor-loop.mp4) · [Flagship measurements](reports/flagship.json)

![Native desktop viewer displaying a recorded camera image, spatial map, and diagnostics](visualization/benchmarks/flagship-desktop.png)

To inspect the saved run, download the native viewer recording or its Rerun export. The native recording opens directly in `p4-view`. [Flagship recording release](https://github.com/ThePhysic/robotics-spatial-intelligence/releases/tag/flagship-v2) · [Technical ownership and role-specific evidence](docs/portfolio.md)

| Component | Original engineering | Evidence |
|---|---|---|
| C++20 simulator | Integer-time scheduling and control replay, Bullet ground and aerial dynamics, geometric RGB-D rendering, specific-force IMU, seeded faults | [Vehicle models, clocks and experiments](simulation/README.md) |
| Visual SLAM | Metric feature tracking, robust geometric verification, sparse keyframe map, local bundle adjustment, loop constraints and relocalization | [Spatial mathematics and ablations](slam/README.md) |
| Rust telemetry and viewer | Typed recording, indexed seeks, bounded payload loading, synchronized inspection and a custom wgpu spatial renderer | [Viewer, SDKs and benchmarks](visualization/README.md) |
| ROS 2 integration | Registered RGB-D and IMU replay, capture and delivery timestamps, live tracking, map transforms and failure diagnostics | [Deployment and calibration](robotics/README.md) · [DDS transport measurements](reports/ros-transport.json) |

## Run the indoor demonstration

With Docker, run these commands from the checkout. The container builds the C++ simulator against Bullet, executes its native tests, generates the recording and runs the visual estimator. Choose a fresh run directory on each invocation. The following examples use a POSIX shell.

```sh
mkdir -p work
docker build -t p4-platform .
docker run --rm -v "$PWD/work:/out" p4-platform
```

To inspect the result on a Linux desktop with Rust and a Vulkan-capable graphics driver, build the viewer, pack the session and open it. The viewer can also run on a Mesa software adapter. Build dependencies and the tested graphics configuration are in the viewer guide.

```sh
cargo build --release --locked --manifest-path visualization/Cargo.toml --bins
visualization/target/release/p4 pack work/indoor work/indoor.p4db
visualization/target/release/p4-view work/indoor.p4db
```

Scrub to **1.8 s** to inspect the outage and **2.4 s** to inspect recovery. Use the loop markers to jump to a verified constraint. The first marker in the recorded workstation run is at **17.4 s**. In the clean Linux container it appeared at **16.9 s**. The capture manifest lists each expected exposure and the estimator emits a pose only for a supported frame.

For native development on Linux, install CMake, a C++20 compiler, Bullet development headers and Python 3.12. The native and container paths use the same scenario and estimator entry points.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
cmake -S simulation -B build/sim -DCMAKE_BUILD_TYPE=Release
cmake --build build/sim --parallel
ctest --test-dir build/sim --output-on-failure
python -m pytest -q
python scripts/flagship.py build/sim/p4-sim work/indoor-native
build/sim/p4-sim run simulation/scenarios/aerial.cfg work/aerial
```

## What the runs showed

On the seeded 23.5 s indoor route, the estimator returned 230 of 236 poses. Four geometrically verified loop constraints passed the independent relative-pose check. The corrected trajectory had **2.37 cm** rigid-aligned position RMSE, compared with **3.62 cm** for the poses as published online. Across nine keyframes meeting the reference-defined revisit criterion, three were covered by a verified closure. [Flagship results](reports/flagship.json) · [Loop audit](slam/results/loop-validation.json)

Three independent runs per vehicle produced identical output file hashes on the tested Bullet build. The indoor simulation advanced at a median 8.16 simulated seconds per wall second with temporary memory-backed storage. Image tile culling reduced the eight-view median rendering time from 87.65 to 69.12 ms with matching pixels. In a separate three-keyframe optimization test, batched reprojection residuals reduced median solve time from 301 to 103 ms. [Simulation evidence](simulation/reports/dynamics.json) · [Renderer timings](simulation/reports/render.csv) · [Bundle-adjustment profile](slam/results/window-profile.json)

The desktop viewer opened an 808,734,720-byte recording at 148,332 KiB peak resident memory. On the 95 MB flagship recording, warm random IMU lookups took 5.00 µs median using the temporal index and 477.80 µs using a forced table scan. A synchronized image, spatial and time-series snapshot took 11.58 ms median. These measurements used a local Linux filesystem under WSL 2. [Viewer measurements and workloads](visualization/benchmarks/README.md)

The native Windows viewer also rendered the flagship on an NVIDIA RTX 4060 Laptop GPU using Direct3D 12. For a 40,000-point scene at 640×480, reusing the static viewport reduced median spatial rendering cost per update from 0.462 to 0.062 ms. The two paths produced identical final pixels. [Hardware test and screenshot](reports/windows-gpu.md)

The two public sequences exposed different failure patterns. P4 produced estimates for 146 of 147 selected exposures in the Bonn balloon scene and 97 of 409 on the TUM Pioneer robot. The latter includes 130 exposures without a depth match inside 20 ms. The figure plots only supported positions and shows coverage for both P4 and the OpenCV RGB-D ICP baseline. [Reproduction and alignment method](docs/evaluation.md) · [Sequence-level results and lost intervals](reports/public-evaluation.json)

![Projected motion-capture, P4 and baseline positions on the TUM and Bonn recordings](reports/public-trajectories.png)

## Deployment status

The simulator, public recorded robot input, and ROS 2 live-message interface have been exercised. Controlled experiments used a stationary hover and bounded reference motion for the simulated aerial vehicle. Physical mobile-robot deployment, onboard sustained latency, power and thermal performance remain unvalidated. The attached machine supplied laptop webcams and workstation compute. The TUM data supplies independent physical observations for evaluating the estimator. [System boundaries and P3/P8 interfaces](docs/architecture.md) · [Simulation and recorded-sensor comparison](reports/sensor-comparison.md)
