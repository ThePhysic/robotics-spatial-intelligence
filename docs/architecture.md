# Architecture and ownership

```mermaid
flowchart LR
  cfg[Seeded scenario and control log] --> sim[C++ clock, Bullet and RGB-D renderer]
  sim --> obs[Registered RGB-D observations]
  ros[ROS 2 replay or physical camera] --> obs
  public[Public sequence adapter] --> obs
  obs --> track[ORB matches, robust 3D-to-2D tracking]
  track --> map[Keyframes, bundle adjustment and verified loops]
  sim --> ref[Isolated reference trajectory]
  map --> ev[Independent evaluation]
  ref --> ev
  obs --> pack[Rust typed recording and time index]
  map --> pack
  ref --> pack
  pack --> view[GPU desktop viewer]
  pack --> sdk[SDK and browser queries]
```

The C++ simulator owns world mutation on a single execution thread. The camera exposes rectified images and axial metric depth. The IMU measures body-frame specific force and angular rate. The primary estimator takes only camera calibration, grayscale pixels, registered depth and capture time. Its map origin is the first initialized camera, and all published estimates use map-from-camera. Physical units are metres, radians, seconds, and integer nanosecond timestamps. An optical camera points along +z with +x right and +y down. The simulator world uses +z up. Columns `qx,qy,qz,qw` represent a unit quaternion. The transform name identifies destination then source. A map point can be compared to a simulator point only after explicit frame alignment.

The observation folder and estimate folder are independently replayable. Reference poses have their own sibling directory. The tracking entry point has no reference input. Reference data is joined downstream when computing accuracy or displaying overlays. Sensor delivery can be late even while the acquisition sequence is regular. ROS replay advances its clock on delivery. Offline estimation processes acquisition order. A viewer seek reads only indexed payloads relevant to its selected capture time.

## Portfolio boundaries

Inspection of the trading simulator informed the single-writer state machine and canonical replay tests. The Linux reliability platform and programmable network project informed timed fault, recovery and control-log experiments. The Rust knowledge graph provided precedent for typed storage and bounded work. P4 implements its own physical state, map and temporal index for the robotics workload.

P3's `p3.robot_replay.encode(root)` consumes relative timestamps and image paths from `work/tum-sensors.jsonl`. Export a P4 run with `python -m integrations.p3 RUN/observations NEW_BUNDLE`. The bundle contains independent copies of the images, the original capture schedule with its gaps, calibration and any depth-association or ROS timing sidecar. Each manifest row retains the optical frame, RGB and depth capture stamps, and pair availability. The actual P3 encoder at revision `a230a7e87325f2df19661039d3498c6892dd4661` encoded the 230-image flagship over 23.5 s with 0.0 s maximum timestamp round-trip error. The manifest retains nanoseconds even though the P3 video uses milliseconds.

The future P8 interface reads estimated tracking, camera, keyframe and pose with `python -m integrations.agent observe RUN NS`. At a logical query time, the latest delivered camera exposure is visible. Tracking advances through the contiguous delivered prefix in capture order. A lost state clears the current pose. Keyframes use the pose emitted online at creation. This replay clock excludes workstation computation time. It accepts bounded named simulation movements through `python -m integrations.agent execute SIM NEW_RUN advance 2`. One-to-five-second requests end with a one-second stop and run against the C++ device contract. The tested two-second advance produced a complete clocked drive log. The interface requires neither a language model nor a physical actuator.
