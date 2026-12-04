# Viewer measurements

The tests used Ubuntu 26.04.1 x86-64 on WSL 2, an AMD Ryzen 9 7940HS, Rust 1.100.1, a release build with the committed dependency lock, and a locally stored `flagship-v2.p4db` recording from the historical `flagship-v1` release. The 95,424,512-byte recording contains 9,219 samples, including 236 expected RGB-D frames, 2,351 IMU samples and 18,500 final landmarks. Measurements used one Rust snapshot worker, a 4 MiB SQLite read cache and a warm filesystem cache. The desktop screenshot used X11/WSLg and the Mesa 26.0.8 llvmpipe Vulkan software adapter.

| Workload | Baseline | Implemented path | Measurement |
|---|---:|---:|---|
| Latest IMU header at a random timestamp | Table scan 477.80 µs | B-tree 5.00 µs | Median, 200 paired lookups. P95 931.52 and 15.23 µs. |
| Full synchronized snapshot | Autocommit 14.27 ms | One read transaction 11.58 ms | Median, 20 random timestamp pairs. P95 19.53 and 16.66 ms. Includes image decode, geometry and plot preparation. |
| Spatial render work per UI update | Render every update 34.38 ms | Reuse static viewport 5.98 ms | Median of five 20-update batches. P95 of batch means 74.59 and 14.52 ms. Includes submission and GPU completion. |
| Select/decode one frame from 808,734,720 bytes | — | Median 1.76 ms, P95 3.71 ms | 80 random 512×512 RGB frames. Peak standalone Rust process RSS 9,400 KiB. |
| Full desktop opening the same 808,734,720-byte recording | — | Peak RSS 148,332 KiB | Actual desktop process, single seek to 30 s, first rendered frame and shutdown. |

The temporal benchmark forces index and scan plans on the same data, checks row identity and alternates ordering after 20 warmups. Matched snapshot tests compare returned image bytes, selected capture, state, geometry count and track count at each timestamp. The read transaction also provides a coherent live WAL view across modalities. Copy recordings to the filesystem native to the viewer when comparing results. WSL-mounted NTFS introduced substantial random-I/O overhead during development.

The spatial workload draws 40,000 points at 640×480 with depth testing and original WGSL billboard/line pipelines. Four camera changes occur across twenty UI updates in each batch. The renderer retains the previous viewport for the remaining sixteen. A warmup precedes the five measured repetitions and each repetition alternates baseline/optimized order. GPU readback checks a populated image and byte-for-byte agreement at the final camera. These numbers describe spatial pass cost for this particular interaction mix. Continuous orbit invalidates the viewport on every update. The timing excludes desktop window composition and display scanout.

The large-file run writes 1,024 uncompressed frames with independent timestamps. The same synthetic pixel content isolates loading cost and avoids image compression changing the workload size. The generated file exceeded the measured resident memory of both the reader and full desktop. No discrete-GPU memory or display scanout latency was measured in these WSL tests.

## Reproduce

Run from the visualization directory with the complete recording stored on a local filesystem. Each generator expects a new path.

```sh
cargo build --release --locked --bins --examples
python benchmarks/temporal.py /tmp/indoor.p4db
target/release/examples/measure seeks /tmp/indoor.p4db 20
target/release/examples/measure gpu
target/release/examples/measure large /tmp/large.p4db
target/release/examples/measure large-seeks /tmp/large.p4db
/usr/bin/time -v target/release/p4-view /tmp/large.p4db --time 30000000000 --smoke
target/release/p4-view /tmp/indoor.p4db --time 17400000000 --capture /tmp/desktop.png
```

[Flagship desktop capture](flagship-desktop.png) shows a verified loop at 17.4 seconds, its matched 2.4-second keyframe, the current image and features, camera timestamps, trajectory comparison, landmarks and signal histories. Chrome 158.0.8127.37 also passed the browser RGB playback, blackout and relocalization interaction test. Rerun 0.24.1 verified the 13,853,977-byte historical RRD export. The audited assets and updated native GPU benchmark have separate provenance. [Release records](../../docs/replay.md) · [Native Windows measurement](../../reports/windows-gpu.md)
