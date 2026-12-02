# ROS 2 RGB-D deployment and calibration

The Jazzy adapter feeds rectified, registered RGB-D observations to the same `slam.tracker.Tracker` used for dataset and simulator recordings. It publishes a map-frame camera pose, TF transforms and tracking diagnostics. The optional live recorder preserves the images, IMU readings, camera calibration, measured mount, pairing offsets and tracking events for offline processing.

## Exercise DDS locally

Run the simulator's default indoor scenario into `build/ground-run` first. These commands use a Linux shell in the project root.

```sh
docker build -f robotics/Dockerfile -t p4-ros:jazzy robotics
docker run --rm -v "$PWD:/p4" p4-ros:jazzy python3 -m pytest -q robotics
docker run --rm -v "$PWD:/p4" p4-ros:jazzy python3 -m robotics.transport_check build/ground-run/observations
docker run --rm -v "$PWD:/p4" p4-ros:jazzy python3 -m robotics.live_check build/ground-run/observations --speed 1
```

The transport check creates three ROS nodes that communicate through DDS. It verifies that two observed camera poses reach a subscriber, a timed interruption produces a lost diagnostic, a later image recovers localization, and ongoing silence produces a timeout. It checks the dynamic map-to-body transform, the static body-to-optical transform and clock values recorded on receipt. The two camera samples are presented after their configured latency using a monotonic wall clock. The report gives wall time from replay acquisition to the observing pose subscriber, dispatch to subscriber, callback entry to pose publication, and the estimator update. The ROS clock interval from capture to receipt is a separate measurement. These two diagnostic samples exercise the transport path; sustained SLAM workloads have their own benchmark. A second experiment compares DDS queue depths 1 and 8 while the executor is busy during an eight-message burst. [Measured DDS results](../reports/ros-transport.json)

The full-route live check launches the regular replay and track commands in separate processes and records every received pair to a fresh directory. It reports accepted images and missing deadlines, unrecorded source deadlines, pose coverage, observed diagnostics, and median and tail timings. ROS receipt times reflect the tracking node's view of the simulation clock, including middleware scheduling. That clock can lag the replay publisher under load. The benchmark includes image decoding and recording.

For continuous playback, run these commands in two shells using the same sourced Jazzy environment, ROS domain and repository working directory. Start the tracker first. The replay node advances `/clock` in recorded delivery order. Image, IMU, pose and transform headers retain acquisition time.

```sh
python3 -m robotics.ros track --record build/replayed/observations --mount robotics/indoor-mount.json --broadcast-mount --ros-args -p use_sim_time:=true
python3 -m robotics.ros replay build/ground-run/observations --speed 1
```

## Physical ground robot

Mount a registered RGB-D camera on the supervised ground robot, record its intrinsics and survey its mounting transform. Use a controlled indoor route with conservative speed and a working physical stop. On the onboard or robot-connected Linux computer, start the sensor driver. Obtain the actual topic names, offered QoS and optical frame with `ros2 topic list -t` and `ros2 topic info -v <topic>`. Match the image resolution to `CameraInfo`, and make sure depth is registered into the color image. Camera header stamps, local receipt timestamps and IMU stamps must share one ROS time domain. Verify the driver translates a device clock to that domain before recording.

In this example the driver publishes under `/robot`. Use a new destination for each session.

```sh
python3 -m robotics.ros track --record work/hallway/observations --mount work/mount.json --ros-args \
  -r camera/image_rect_color:=/robot/color/rectified \
  -r camera/depth_registered:=/robot/depth/aligned \
  -r camera/camera_info:=/robot/color/camera_info \
  -r imu/data_raw:=/robot/imu \
  -p sync_tolerance_ns:=2000000 -p sync_capacity:=8 -p gap_timeout_ns:=500000000
```

Use exact timestamp matching when the driver hardware-synchronizes its image pair. A positive tolerance permits the nearest *available* depth sample in an online association. Ties prefer the earlier capture. Each stream advances monotonically after a committed pair. Old, duplicate and capacity-evicted observations contribute to the drop count. Record the offset tolerance and inspect `timing.csv` before interpreting motion during fast turns. Image subscriptions use best-effort, keep-last sensor QoS. CameraInfo is published on every simulated capture and uses transient local durability. Live drivers can publish periodic volatile camera info. The tracker uses the rectified projection matrix P, accepts RGB/BGR/mono 8-bit images, and converts 16-bit millimetre or float-metre depth into axial millimetres. [ROS QoS guide](https://github.com/ros2/ros2_documentation/blob/jazzy/source/Concepts/Intermediate/About-Quality-of-Service-Settings.rst) · [CameraInfo specification](https://github.com/ros2/common_interfaces/blob/jazzy/sensor_msgs/msg/CameraInfo.msg)

The recorder starts its IMU stream immediately and opens the image manifest on the first compatible calibration. Each pair records the color header's acquisition time and the node's ROS clock when it accepts the completed pair. `timing.csv` also records the depth acquisition. Known missing deadlines can arrive as `std_msgs/Header` on `camera/missing`. A timeout without a sensor message records a health event and marks the tracker lost. Only a known deadline creates an empty image row. File writes precede manifest entries. Orderly shutdown closes all streams and clears the `INCOMPLETE` marker on sessions with calibration. Interrupted recordings retain their marker for inspection. End a session before changing intrinsic calibration or clock origin.

The tracking CLI runs a two-thread executor. A mutually exclusive group serializes calibration changes, image pairing, gap detection and map updates. A second group services the node clock and high-rate IMU independently of image optimization. `imu_queue_depth` bounds the best-effort IMU subscription history (default 64). In simulated time, image pairs, IMUs and missing deadlines can reach the node before the corresponding `/clock` update. Bounded queues retain them until the ROS clock reaches the latest acquisition timestamp. Their diagnostics preserve the ROS clock at initial receipt. The manifest delivery time is the ROS clock at acceptance. Queue overflow and unresolved clock waits at shutdown produce diagnostics. Live wall-clock tracking rejects future-dated observations.

Replay preserves the optical frame from `session.json` and the IMU frame carried by each live sample. Older recordings use `camera_optical` and `imu` as defaults. The RGB and depth headers keep their independent acquisition times from `timing.csv` or a dataset's `association.csv`. Set `sync_tolerance_ns` to cover the measured offsets when replaying approximately paired images. For legacy public dataset manifests that used the RGB timestamp as pair availability, replay uses the later of the two acquisitions as the earliest possible delivery.

On the full 23.5 s route, the initial single-executor implementation retained 790 of 2,351 IMU samples. Separating the callbacks and increasing the bounded IMU history retained 2,348. Both runs recorded all 230 images and six scheduled outages and produced 230 supported poses. The final run measured a median 39.49 ms and 95th percentile 238.14 ms per tracker update, up from 30.55 ms and 207.19 ms in the baseline. These are single runs on a shared workstation with a Docker Desktop bind mount. Startup, discovery and full replay took 35.51 s at a requested 1× pace. The elapsed wall time and three missing IMUs limit claims about sustained real-time behavior.

After the clock and replay corrections, three audit runs used the same 23.5 s input, Jazzy image and two-process live check on the shared Ryzen 9 7940HS workstation. All three recorded the six explicit outages. Image and IMU coverage varied at the same requested pace. Concurrent host load was uncontrolled. Wall time includes process startup and discovery. [Full-route measurement command](live_check.py)

| Requested pace | RGB-D pairs / 230 | IMUs / 2,351 | Poses | Wall time | Tracking p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1×, first run | 113 | 2,351 | 108 | 29.14 s | 66.05 / 682.11 ms |
| 0.5× | 230 | 2,351 | 230 | 50.33 s | 49.61 / 320.16 ms |
| 1×, second run | 230 | 2,347 | 230 | 48.92 s | 43.23 / 329.70 ms |

Run the offline estimator on the resulting observations using the repository SLAM entry point. For a deployment report, identify the actual processing host, camera mode, motion limits and reference measurement uncertainty. Record observation rate, capture-to-pose latency, memory and sustained thermal/power data available on that host. Use independent reference markers or a measured return point for evaluation. The repository results cover simulated ROS transport and synthetic calibration. A physical robot run and onboard resource and thermal measurements remain unvalidated.

## Calibration and frame transforms

Capture a checkerboard at multiple positions, distances and tilts about both image axes, using the same resolution and focus as the deployment. Supply the number of **inner corners** and the measured square edge in metres. The output records focal lengths, principal point, distortion, per-image SHA-256, per-view residuals and aggregate RMS. Apply the fitted intrinsics in the driver or rectification stage and publish the projection for the resulting images. Keep the raw fit with the session.

```sh
python3 -m robotics.calibrate work/intrinsics.json work/boards/*.png --columns 8 --rows 6 --square-m 0.035
python3 -m robotics.calibration_check
```

Eight synthetic views of known projective geometry recovered focal lengths within 0.29 pixels and principal point coordinates within 1.4 pixels in OpenCV 4.12. These measurements test geometry, detection, and fitting against known inputs. Physical optics, readout timing and rolling shutter require hardware measurements. [Calibration evidence](calibration-evidence.json)

A mount file represents `T_body_optical` with parent and child frame IDs, translation in body-frame metres and a unit quaternion in xyzw order. With a measured mount the tracker publishes `T_map_body = T_map_optical × inverse(T_body_optical)`. The optical pose remains available on `slam/pose`. Use `--broadcast-mount` when the tracking node owns the static transform. When a robot description already owns that edge, omit the flag. The default indoor fixture places the optical center 0.51 m above the simulated chassis center and maps optical right/down/forward into body right/down/forward.

To fit the mount, survey six or more **identified, noncoplanar** targets in body coordinates and record their corresponding image pixels. The survey JSON supplies `parent_frame`, `child_frame`, `body_points_m` (N×3) and `image_uv_px` (N×2). For raw pixels supply raw intrinsics and distortion. For rectified pixels supply their effective intrinsics and zero distortion. The solver estimates camera-from-body with PnP RANSAC, refines on inliers and inverts the result for TF. It records calibration and survey hashes, inlier indices and residuals. Examine independently measured points and the frame axes before applying the transform on hardware.

```sh
python3 -m robotics.fit_mount work/intrinsics.json work/survey.json work/mount.json
```
