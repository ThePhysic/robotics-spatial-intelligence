# Deterministic robotics simulator

The indoor scenario drives a differential-drive robot around a circular route through two doorways in a partitioned room. A colored, moving box shares its collision geometry with the rendered scene. The camera is unavailable from 1.8 through 2.4 seconds (half-open interval). Motion begins at 2.6 seconds. The vehicle completes a full lap and continues into familiar views. The aerial scenario holds a rigid body in hover for two seconds, then changes position, altitude, and heading under bounded thrust and torque.

## Run

Build from the repository root with a C++20 compiler, CMake, Python 3 and Bullet Dynamics development headers and libraries. On Debian or Ubuntu the physics package is `libbullet-dev`. Each run takes a new output directory.

```sh
cmake -S simulation -B build/sim -DCMAKE_BUILD_TYPE=Release
cmake --build build/sim --parallel
ctest --test-dir build/sim --output-on-failure
build/sim/p4-sim run simulation/scenarios/indoor.cfg build/ground-run
build/sim/p4-sim replay build/ground-run build/ground-repeat
build/sim/p4-sim run simulation/scenarios/aerial.cfg build/aerial-run
build/sim/p4-sim benchmark simulation/scenarios/indoor.cfg 5
python3 simulation/experiments.py build/sim/p4-sim
```

`--mode offline` advances the logical clock as quickly as rendering and writes permit. `--mode realtime` paces logical events using monotonic wall-clock deadlines. `--mode step` pauses initially and accepts `step` or Return for a physics interval, `run` to resume and `quit` to stop. A stopped or interrupted recording retains its `INCOMPLETE` marker. A fresh run initializes the Bullet world, random sample keys, clocks, fault states, and drivers. Simulation replay regenerates the world and sensors using the saved scenario and drive log. Raw observation playback reads the stored sensor samples.

## Coordinates and dynamics

Scenario times use whole milliseconds from zero through one day in both the native API and serialized configuration. Sensor periods and run duration must align with the physics step. The scheduler records individual events in nanoseconds.

World axes are right-handed with z up. Body axes are x forward, y left, z up. The camera uses x right, y down, z forward. A default ground camera sits 0.65 metres above the floor over the body center. Each reference record gives the translation in metres and the unit quaternion (x,y,z,w) of the transform from the camera optical frame into world coordinates. Fixed extrinsics have optical basis columns `(-body_y, -body_z, body_x)`. IMU observations use body axes at the center of mass. Time zero is the scenario start.

The ground model constrains the chassis to planar motion. Motor commands map to wheel speeds using a 0.32 m track and 0.065 m wheel radius. Each wheel's target speed is clamped to 25 rad/s. The first-order actuator update uses the exact exponential response at the selected fixed step. Wheel speeds yield chassis speed and yaw rate, both scaled by the retained traction fraction. Bullet resolves chassis collisions against static geometry and the moving obstacle. This reduced model assumes a flat floor and a prescribed traction loss. Individual tire contact patches, drivetrain compliance, and wheel suspension are outside its fidelity envelope.

The aerial model has a 1.4 kg rigid body with box inertia. Bullet integrates its translational and angular velocity under gravity, body-up thrust, and body torque. Total thrust has a 35 ms response time and saturates at twice the hover force. Body-axis torques saturate at 0.35 N m. A damped position controller requests thrust and body attitude from the simulated vehicle state for this reference experiment. Vision-only SLAM receives calibrated camera observations. The model supports simulation experiments in hover and small reference motions.

## Sensor generation and timing

The RGB-D renderer raycasts the same axis-aligned surfaces used to construct the physical world. Seeded, three-scale patterns live on metric surface coordinates and move consistently with the moving box. A pixel samples the ray `[(u-cx)/fx, (v-cy)/fy, 1]`. The first positive intersection gives axial depth in metres. Depth PGM files store big-endian uint16 millimetres, with zero indicating missing depth. RGB PPM files store 8-bit RGB. Intrinsics, zero pinhole distortion and the units-per-metre scale accompany the stream. The images model geometric appearance, global brightness and configurable additive noise. The renderer does not simulate optical exposure integration.

An accelerometer measures body-frame specific force `R_world_body^T (a_world - g_world)`. A stationary level IMU reads approximately +9.80665 m/s² on z. Angular velocity is in rad/s. Independent sample channels add bounded uniform noise, a constant seeded bias, and a seeded random-walk bias. `imu_noise=0` requests ideal observations. Camera delivery delay uses the configured offset and seeded jitter with a zero lower bound. IMU delivery follows capture by 1 ms. Sensor periods must be positive multiples of the physics step. Fault boundaries and delivery timestamps may occur between ticks.

The event heap orders integer nanosecond timestamps first, then physics, fault start/end, camera capture, IMU capture, camera delivery, IMU delivery, and command sampling. Source capture time breaks delivery ties within a stream. A sampled command affects the following physics interval. Sensor delivery events beyond the last capture are drained. At missing-camera deadlines the frame manifest has empty image paths and the deadline in both timestamp columns. Such rows produce a missing event and zero delivery callbacks. The clock values in the CSV files are entirely logical. Monotonic wall time measures runtime and paces synchronous mode.

## Device interfaces and records

External software links `p4_physics`, implements `p4::DevicePort`, and passes it to `p4::run`. The port receives delivered camera payload paths, measured IMU samples, camera availability changes and the logical command timestamp. Callbacks are serialized. An expensive callback slows wall-clock execution while preserving logical deadlines. A stateful controller can use the latest delivered observation to produce its next bounded differential-drive command. Ground truth travels on a separate recording path. The command log records requested inputs before the simulator enforces wheel and motor dynamics. Use `--drive FILE` to supply a previous command log for a new scenario with matching command timestamps.

| Artifact | Meaning |
|---|---|
| `scenario.cfg`, `drive.csv` | Resolved scenario with version and seed, and the ground command at every physics boundary |
| `observations/calibration.json` | Pinhole intrinsics, image dimensions, distortion and depth scale |
| `observations/frames.csv`, `images/` | Camera deadlines, actual sample delivery times and relative payload paths |
| `observations/imu.csv` | Capture time, delivery time, specific force and angular velocity |
| `reference/trajectory.csv` | Evaluation-only world-from-camera pose at every scheduled camera deadline |
| `events.csv` | Lifecycle, fault, capture, delivery and missing-sample events in logical order |

The versioned key-value scenario format rejects unknown keys, duplicates and invalid time grids. Copy a scenario and vary its seed, frame period, noise, jitter, fault interval, brightness, traction loss, room scale, camera height, speed or route radius. Scenario changes can place obstacles in the commanded path and degrade feature tracking. The camera and physics components intentionally operate on the resulting state.

## Verification and measured performance

The physics tests check displacement against the continuous actuator response, angular motion, wheel slip, collision constraints, gravity, hover and controlled aerial motion. They test axial depth against a plane at known range and compare all RGB and depth pixels produced by exhaustive and tile-culled raycasting across eight camera orientations. Recorder tests compare all files across reset, replay, paused stepping and real-time pacing, then exercise an external drive log, camera loss and incomplete runs. Each seed and build has an explicit event order. The same-build experiments hash every file of three complete repetitions per vehicle. Floating-point Bullet, libm and compiler changes require comparing trajectories and sensor values at declared tolerances on each new build.

The renderer optimization projects each obstacle's bounds into image tiles before testing pixel rays against candidate surfaces. Obstacles crossing the near plane conservatively cover every tile. The measured workload renders and checksums eight 320×240 views per repetition, alternating tiled and exhaustive order over five repetitions. Their median times were 69.12 ms and 87.65 ms respectively, a 21.1% decrease. All ten checksums matched. This CPU-only measurement includes tile construction, intersection, shading, buffer allocation and verification reads. It excludes disk writes, Bullet stepping and display. Tests used Bullet 3.24 single precision, GCC 15.2 Release, Ubuntu 26.04 under WSL2, one render thread, default process scheduling and warm repeated scene data. The machine was shared with other project workloads. [Raw timing observations](reports/render.csv)

At 0.5 m/s for one second from rest, the analytical displacement is 0.4600 m. The discrete simulation yielded 0.464792 m at 20 ms steps and 0.461237 m at 5 ms steps. The continuous reference integrates the first-order motor response. Smaller steps reduce the error from applying an interval's final wheel velocity over the entire step. Full recording experiments report sensor timing, path error, file hashes, wall time and real-time factor on the measured hardware. [Repeated scenario results](reports/dynamics.json)
