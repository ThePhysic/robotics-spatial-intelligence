# Recording and multimodal replay

The Rust recorder accepts C++ simulation output, visual SLAM estimates and SDK observations. The desktop application uses an original wgpu point/line renderer, a bounded asynchronous snapshot loader and an on-disk temporal index. The same recording can be inspected through the Python SDK, a loopback browser viewer or a Rerun export. The hosted demo uses the same browser interface and a static derivative of the audited indoor recording. [Hosted replay](https://thephysic.github.io/robotics-spatial-intelligence/) · [Provenance and local preview](../docs/replay.md)

![Desktop replay at the verified revisit, showing camera correspondences, the aligned trajectories, landmark map and diagnostics](benchmarks/flagship-desktop.png)

## Run

Use a current stable Rust toolchain and the committed Cargo.lock. The tested desktop configuration used Ubuntu, X11, libxkbcommon-x11 and a Vulkan-capable Mesa implementation. A C compiler builds the bundled SQLite library. From this directory:

```sh
cargo build --release --locked
target/release/p4 pack ../build/indoor-sim-v2 /tmp/indoor.p4db
target/release/p4 inspect /tmp/indoor.p4db
target/release/p4-view /tmp/indoor.p4db
target/release/p4 serve /tmp/indoor.p4db 8754
```

Open the loopback URL printed by the last command. Choose a new output path for each pack. For WSL, storing the replay file on the Linux filesystem substantially reduces random I/O latency. Input CSV and images may reside on a Windows drive. The simulator's standardized CSV plus PNG/PNM observations are the native C++ integration boundary. Packing copies the image bytes into the database so the recording can travel independently.

Packing requires finalized inputs. An `INCOMPLETE` marker on the session, observation directory or estimate directory stops packing before output creation. The packer rechecks those locations before marking its SQLite output complete.

The desktop timeline uses signed nanosecond capture time. Play, pause, choose 0.25–4× speed, scrub, set a time range or jump between fault, tracking and verified-loop markers. The camera and spatial view share one loaded timestamp. During a slow seek, the requested and displayed timestamps identify which sample is on screen. The camera inspector shows capture and delivery separately.

In the flagship, seek to **2.0 s** for camera loss, **2.4 s** for relocalization and **17.4 s** for the first geometrically verified loop. Turn off **Online estimates** to inspect the optimized trajectory. **Final map** shows postprocessed landmarks even when looking at earlier footage. Keyframes and loop links use their final corrected poses. Tracks are exact capture-time inliers. An explicit missing camera sample clears the image and its overlay. Estimated trajectory samples are displayed individually so a line cannot bridge a lost interval.

The map uses the first camera's optical convention, with +X right, +Y down and +Z forward. For display, the viewer transforms the reference world by `map_from_camera(t0) × inverse(world_from_camera(t0))` at the first estimated exposure that has a reference pose. An asynchronous reference can supply that pose through linear translation interpolation and quaternion SLERP between valid measurements at most 50 ms apart. Until an anchor exists the viewer hides the reference overlay. A reported gap breaks the reference line even when the display downsamples it. Bonn supplies marker poses with unverified optical extrinsics. The packer preserves these in `reference/marker_pose` for inspection and the independent positional evaluation.

Packed public and ROS RGB-D sessions retain separate color and depth acquisition timestamps. For each associated depth image, `camera/pair` records both exposure timestamps at the RGB capture time. ROS delivery uses the logged pair receipt, and public datasets use the earliest time both exposures are available unless the source specifies a later delivery. A session without a timing sidecar uses the manifest timestamp for both sensors. The viewer places feature tracks only on their source color exposure. The packer preserves the optical frame from `session.json` and the IMU frame from `imu.csv` when supplied.

The desktop spatial view supports orbit, zoom, point picking and recentering. Reference, keyframe and cloud layers have distinct colors. Current processing latency and IMU x-acceleration traces cover the preceding five seconds. Store-level range queries retrieve all events in a window regardless of display sampling. The browser subset provides RGB playback, tracking state, markers and a sampled X/Z trajectory through the Rust server. It uses browser canvas and has no WASM requirement.

## Recording model and recovery

The shared SQL schema is in [schema.sql](python/p4telemetry/schema.sql). Each stable entity has a logical path, a kind and a coordinate-frame identifier. The schema version and application ID are checked on open. An observation carries a capture timestamp, delivery timestamp, monotonically assigned insertion sequence, missing flag and byte count. A composite B-tree indexes entity, capture time and sequence. Latest-at selects the most recently inserted sample at duplicate capture times. Range and paginated queries retain every duplicate and sort by capture time then sequence. A late insertion becomes visible on the next committed snapshot. Time matching uses latest-at with displayed acquisition time; it performs no interpolation.

Payloads use encoded RGB/depth image bytes or UTF-8 JSON. Pose arrays use translation in metres and quaternion xyzw. Point arrays use xyz in metres. RGB-D calibration uses pixels for intrinsics and integer units per metre for depth. Static calibration is logged once per change. Append transactions write at most 128 samples or roughly 4 MiB between automatic commits, with one large sample allowed to cross that threshold. Explicit flush exposes a partial batch to readers immediately. Each payload is split into 128 KiB chunks and capped at 32 MiB. Each event and its chunks are atomic. SQLite WAL recovery retains committed batches after a writer exits; `inspect` reports `complete: false` until explicit finalization. To move a live recording, use a SQLite backup snapshot. A completed, checkpointed file can be copied directly once clients close.

The desktop opens separate read-only UI and loader connections and uses 4 MiB SQLite page-cache targets per connection. One read transaction pins every stream for a seek. A one-slot worker channel and newest requested time coalesce obsolete display requests while preserving raw recorder samples. GPU buffers grow geometrically and retain geometry across camera movement. The spatial texture is reused on UI-only redraws. Visible histories cap pose samples at 192 per stream, telemetry plots at 72 per stream, and final-map display at 32 batches of 4,096 points. The full recording preserves all points. Images above 4,194,304 pixels are rejected by the display decoder; supported images are reduced to at most 960×720. Bounds apply to the implemented workload, with measured process memory in [the benchmark results](benchmarks/README.md).

## SDKs and interoperability

```python
from p4telemetry import Writer, Recording

with Writer("experiment.p4db") as log:
    log.log("slam/pose", "pose", 0, [0, 0, 0, 0, 0, 0, 1], frame="map")
    log.log("robot/temperature", "scalar", 500, 37.6, delivery_ns=508)
    log.flush()  # A concurrent desktop reader can follow this committed batch.

with Recording("experiment.p4db") as rec:
    print(rec.latest("robot/temperature", 505))
```

Install with `python -m pip install .`, or set `PYTHONPATH=python` for in-tree use. Rust applications depend on this package by path and use `store::Writer::create`, `Writer::log` and the typed `sdk::Observation` variants. `store::Reader` offers latest-at, range, duplicate-safe keyset pagination and chunk integrity checks. The lower-level `register` and `append` methods handle diagnostic JSON and native image payloads. External SDK users can choose entity paths freely. The desktop entity inspector displays headers and small JSON values; the synchronized robotics views use the entity paths registered by [the session packer](src/pack.rs).

A producer can also stream NDJSON to `p4 live NEW.p4db` over a pipe. Each line contains `entity` with path/kind/frame, integer `capture_ns` and `delivery_ns`, and a JSON `data` value. Null marks a missing sample. The pipe supplies backpressure and each line is flushed for concurrent live viewing. The binary SDK accepts encoded image payloads. Recording and visualization can run as separate processes; the viewer has no callbacks into the simulator or estimator.

```sh
python -m pip install '.[rerun]'
python python/export_rerun.py /tmp/indoor.p4db /tmp/indoor.rrd
rerun rrd verify /tmp/indoor.rrd
rerun /tmp/indoor.rrd
```

The exporter pins a finalized SQLite snapshot, writes a temporary RRD, then atomically links the finished file at a new destination. The output filesystem must support hard links. The exporter preserves capture/delivery timelines, source frame namespaces, RGB/depth images, pinhole calibration, poses, point batches, visual tracks, IMU components, scalar diagnostics and events. Rerun 0.24.1's independent verifier loaded the flagship export. Upstream Rerun contribution status is separate from this interoperability result.

## Verification

```sh
cargo test --release --locked
cargo build --release --locked
PYTHONPATH=python python tests/sdk.py target/release/p4
target/release/p4-view /tmp/indoor.p4db --time 17400000000 --capture /tmp/desktop.png
```

Recording tests cover out-of-order and duplicate timestamps, interrupted writes, incomplete chunks, late commits, exact overlays, missing-data recovery, reference alignment and stream-kind conflicts. The Python/Rust fixture writes in each direction and queries a still-open writer. The browser test uses Playwright against the flagship local server; pass a Chromium executable with `python tests/browser.py http://127.0.0.1:8754 --chromium PATH`. The Vulkan example validates readback of rendered pixels. Commands and measurement boundaries are in [benchmarks](benchmarks/README.md).
