# Native Windows GPU rendering

The release viewer opened the 95,424,512-byte flagship recording on an NVIDIA GeForce RTX 4060 Laptop GPU using Direct3D 12. At 17.4 s the desktop showed the tracked RGB frame, feature overlay, map landmarks, trajectories, time series, and a verified loop matched to 2.4 s. The window capture contains 2,240×1,190 pixels at the host display scaling. [Desktop capture](windows-gpu-replay.png) · [Adapter, artifact hashes and measured results](windows-gpu.json)

| Spatial rendering experiment | Median ms/update | p95 ms/update |
| --- | ---: | ---: |
| Redraw after every UI update | 0.462 | 0.719 |
| Reuse unchanged spatial viewport | 0.062 | 0.125 |

The benchmark uploaded 40,000 points once to a 640×480 offscreen color target. Each sample contained 20 UI updates and four camera orbits. It used one warm-up and five measured samples per implementation. Each update waited for submitted GPU work. After each sample the benchmark copied the texture to a CPU-visible buffer, checked that it contained geometry, and compared the complete image byte-for-byte across implementations. The table measures spatial pass work in this workload. Full-window frame time, input latency and sustained playback throughput require separate measurements.

The host ran Windows 11 build 26200 with NVIDIA driver 621.14, Rust 1.100.1 for x86_64-pc-windows-msvc, MSVC 19.51, and the checked-in Cargo lockfile. During initial testing, unconstrained backend enumeration faulted inside the installed AMD OpenGL driver, `atio6axx.dll` version 32.0.32029.2010. The viewer and benchmark now select D3D12 by default on Windows. `WGPU_BACKEND` remains available for testing a specific installed backend. The reported runs used the default with no override.

With a native MSVC Rust toolchain and the repository Python requirements installed, run these commands from the repository root using an existing recording. The validation command opens and closes the desktop twice, once for a timestamped smoke test and once for the capture.

```powershell
$env:CARGO_TARGET_DIR = Join-Path (Get-Location) 'work/windows-gpu/target'
cargo build --release --locked --manifest-path visualization/Cargo.toml --bin p4-view --example measure
python scripts/windows-gpu-validate.py work/windows-gpu/target/release build/flagship-v2.p4db work/windows-gpu/repeat --time 17400000000
```
