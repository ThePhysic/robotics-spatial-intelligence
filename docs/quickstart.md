# Reproduce and inspect the indoor run

The [hosted replay](https://thephysic.github.io/robotics-spatial-intelligence/) needs a modern browser with JavaScript and WebP support. It opens the recorded RGB feed, online trajectory and diagnostics without a local toolchain. Full RGB-D, the map, and the reference comparison are in the downloadable native recording.

## Container quickstart

Use Docker with Linux containers on Linux or Docker Desktop. Allow several GiB for the image and build cache, plus about 100 MB for each unpacked simulation run. The first build downloads Python, Bullet, compiler tools and runtime dependencies. Run these commands in a POSIX shell at the repository root.

```sh
mkdir -p work
docker build -t rsi-platform .
docker run --rm -v "$PWD/work:/out" rsi-platform
```

The build runs the C++ tests. The command generates `work/indoor/observations`, `reference`, `estimate`, and `evaluation.json`. Expect 236 scheduled camera exposures, six gaps beginning at 1.8 s, and relocalization on the 2.4 s exposure. The first verified loop appeared at 16.9 s in the clean Linux container and 17.4 s in the published workstation recording. Seeded file-level repeatability applies under the tested simulator configuration and build.

For subsequent runs use a new output directory. To override the default path, pass `python scripts/flagship.py /usr/local/bin/p4-sim /out/another-run` after the image name.

## Native simulator and estimator

On Ubuntu, install a C++20 compiler, CMake 3.20 or later, Bullet development headers, and Python 3.12 with venv support. The project uses Python 3.12 in CI. The Python dataset and evaluation commands were also exercised on Windows.

```sh
sudo apt-get install build-essential cmake libbullet-dev python3.12-venv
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

## Native viewer and SDK

Install Rust with rustup. The repository root pins Rust 1.100.1 and `visualization/Cargo.lock` pins the viewer dependencies. Linux needs X11/XWayland plus working graphics drivers and the `libxkbcommon-dev` and `libvulkan-dev` development packages. Mesa software rendering has been exercised on WSLg. On Windows use the MSVC target, Visual Studio Build Tools with the C++ workload, and a D3D12-capable driver. The native viewer is verified on Linux/WSLg and Windows.

```sh
cd visualization
cargo build --release --locked --bins
target/release/p4 pack ../work/indoor ../work/indoor.p4db
target/release/p4-view ../work/indoor.p4db
```

To open the published run directly, substitute the downloaded `flagship-v3.p4db` file for the path in the last command. The file takes about 95 MB of disk space. The viewer reads chunks on demand. The 145 MiB desktop RSS measurement applies to the specific recorded seek workload described in the benchmark, and memory usage depends on renderer, recording and workload. [Viewer guide](../visualization/README.md) · [Memory and timing workloads](../visualization/benchmarks/README.md)

## Troubleshooting

- Use a fresh destination if the simulator, estimator or packer reports an existing or incomplete recording. An `INCOMPLETE` marker identifies an interrupted run.
- If CMake cannot find Bullet, install the development package and reconfigure. For missing graphics adapters on Linux, verify that Vulkan can enumerate a hardware or Mesa software device before launching the viewer.
- For slow seeks on WSL, copy the recording to the Linux filesystem before opening it. The benchmark used native filesystem storage.
- ROS tests require ROS 2 Jazzy and run separately in the CI container. Check the offered QoS, optical frame and shared time domain before replaying sensor drivers. [ROS 2 guide](../robotics/README.md)
- For a clean public dataset evaluation, follow the dataset guide. Keep the source archives and imported images outside Git. [Public dataset guide](evaluation.md)
