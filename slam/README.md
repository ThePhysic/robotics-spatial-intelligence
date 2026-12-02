# Metric RGB-D SLAM

A registered depth image supplies metric scale. RGB appearance supplies associations, pose constraints and place recognition. The incremental estimator accepts acquisition time, a grayscale image and an aligned axial-depth image. It fixes the map frame at the first valid camera. IMU, motor commands and reference poses have no input path into the estimator.

From the repository root, activate an environment with the root requirements and run the following commands. Choose a fresh estimate directory for each experiment.

```sh
python -m slam track --observations work/indoor/observations --output work/indoor/estimate
python -m evaluation.trajectory work/indoor work/indoor/estimate/trajectory.csv
python -m slam.loop_validation work/indoor work/indoor/estimate
python -m pytest -q slam/test_slam.py
```

For standalone tracking, `slam/requirements.txt` provides the smaller dependency set. Both OpenCV packages provide the same Python module. Install one variant per environment. The repository-level environment also contains the established odometry baseline.

## Frame and time contract

`frames.csv` contains `capture_ns,delivery_ns,rgb,depth`. Image paths are relative to the observations directory. The manifest orders unique acquisitions by timestamp. The upstream adapter pairs RGB and depth and handles delivery reordering. An empty pair represents an explicit missing acquisition. A sensor adapter must rectify images and align depth to color before calling the tracker. Calibration records dimensions, pixel focal lengths and principal point, and integer depth units per metre. The physical depth interval accepted here is 0.15–25 m.

A pose named `A_from_B` maps points expressed in B into A. Optical axes are right, down and forward. Translation uses metres and serialized quaternions use x, y, z, w. For a point with axial depth z at pixel (u,v), unprojection gives ((u−cx)z/fx, (v−cy)z/fy, z). Projection divides x and y by z before applying intrinsics. Only the evaluator reads world-frame reference poses.

## Estimation

1. ORB detects and describes up to 1,200 features. Descriptor matching uses a Hamming-distance cutoff, a nearest-to-second-nearest ratio, and one-to-one target assignment. Tracking first matches the most recent keyframe and can fall back to the previous tracked frame.
2. Reference depth places matched landmarks in the reference optical frame. RANSAC PnP followed by inlier refinement estimates `current_from_reference`. Cheirality, pixel reprojection, agreement with measured current depth when available, and image-space spread filter the solution. Inversion and composition with the reference pose yield `map_from_current`. OpenCV supplies ORB, descriptor search and the numerical PnP routines. [OpenCV pose convention](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html)
3. Translation, rotation, elapsed time or recovery triggers keyframe creation. Tracks link observations of the same landmark. Valid registered depth initializes metric landmarks. A two-view triangulator fills unassigned tracks without depth in either frame when parallax, positive depth and two-view reprojection checks pass. Triangulated positions initialize map landmarks. Their raw image observations retain missing depth and contribute only pixel residuals. Map points retain their anchor keyframe so loop corrections also move the points.
4. Every third keyframe, local bundle adjustment jointly refines a configurable window of camera poses and at most 80 multi-view landmarks. For landmark X and camera i, let (x,y,d) = `camera_i_from_map` X. The residual is (fx·x/d+cx−u, fy·y/d+cy−v, (d−z)/(0.025+0.012z)). The third component applies when a depth observation exists. A Huber loss limits outlier influence. The oldest pose fixes the six-dimensional gauge and measured depth fixes scale. The solver skips windows with no measured depth or cameras disconnected from that anchor. Rotation vectors and translations parameterize each pose. Each observation touches one point and one pose, which allows sparse finite differences. SciPy performs the nonlinear solve. [SciPy least-squares solver](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html)
5. Histograms of ORB descriptor bytes rank historical keyframes. A separate geometric test requires at least 16 distributed inliers and depth consistency to verify a loop or recover a lost pose. Loop search excludes the recent neighborhood and requires an intervening excursion. The graph combines measured relative rotations and translations, fixes node zero, and uses a robust loss. During an outage, the first recovered keyframe attaches to the verified historical reference. The estimator emits no pose for missing acquisitions, an uninitialized camera, or tracking loss.

`Tracker.update` runs synchronously under a single owner. Replay processes every scheduled observation in order and can run slower than the acquisition stream. Live adapters own buffering and report discarded pairs. Local optimization and graph correction run inline and can exceed one camera period. Active adjustment is bounded, while the historical keyframe and landmark archive grows with exploration. A feature first measured in a single view remains a candidate until subsequent keyframes confirm it. Repetitive textures and dominant moving objects can still produce erroneous associations. This implementation supports registered RGB-D.

## Artifacts

| File | Interpretation |
| --- | --- |
| `online.csv`, `trajectory.csv` | Poses at emission and the final graph-corrected poses. Missing estimates are omitted from both. |
| `states.csv`, `invalid.csv` | Every scheduled acquisition, tracking state and timing, plus reasons for malformed or unreadable images. |
| `tracks.csv`, `landmarks.csv`, `keyframes.csv` | Pixel observations with map IDs, final map points with observation counts and first-seen times, and corrected camera poses. |
| `loops.csv`, `recognition.csv` | Verified loop edges including measured `matched_from_camera`, inlier count and correction distance, plus recognition attempts. |
| `optimization.csv` | Selected window sizes in points and observations, componentwise RMS pixel error before and after BA, and solver time. |
| `map.npz` | Versioned, pickle-free keyframe retrieval map. `python -m slam.map MAP CALIBRATION RGB DEPTH` localizes a new image pair against the saved map. |
| `INCOMPLETE` | Present during recording and retained after failure. Successful finalization removes the marker. |

The image-based regression fixture contains a calibrated translating camera, missing acquisition, and path reversal. It checks metric errors against known displacement, actual detection and recovery, verified loop constraints, and saved-map localization at a held-out camera position. Additional tests exercise corrupted correspondences, degenerate triangulation, pose composition and gauge-constrained optimization.

## Measurements

On the supplied seeded 10 Hz indoor recording, the 1.8–2.3 s camera outage accounted for all six missing estimates among 236 scheduled acquisitions. Tracking recovered on the first subsequent image at 2.4 s. Four verified loop constraints had independent relative translation errors between 4.4 and 25.3 mm and rotation errors between 0.06° and 0.40°. Using a 0.2 m and 5° correctness threshold, all four passed. The system emitted an accurate constraint to an eligible earlier keyframe at three of nine close revisit keyframes. Those opportunities require a 1 m excursion, return within 0.5 m and 22.5°, a four-second gap, and at least five keyframes of separation. The cooldown deliberately suppresses closely spaced corrections. [Loop measurements](results/loop-validation.json)

The following runs use the same 320×240 images and initial configuration. The light/blur variant attenuates intensity to 35% and applies a nine-pixel horizontal kernel from 7 to 13 s. All six configurations estimated 230 of 236 poses. Translation error uses rigid alignment without scale fitting. Each row is one complete run on Windows 11, Ryzen 9 7940HS, Python 3.12.5 and OpenCV 4.12 with one OpenCV thread and OS-managed file caching. Timings include image decode through pose computation with concurrent workstation activity. [Experiment configuration and results](results/indoor-ablations.json)

| Configuration | Keyframes | Loops | ATE RMSE (m) | 1 s rotational RPE RMSE (°) | Frame p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default | 37 | 4 | 0.0237 | 0.436 | 372 |
| Focal lengths +10% | 37 | 4 | 0.0670 | 0.991 | 318 |
| Reduced light and blur | 37 | 4 | 0.0312 | 0.673 | 253 |
| Translation keyframe threshold 0.56 m | 34 | 4 | 0.0203 | 0.433 | 224 |
| Local adjustment disabled | 37 | 4 | 0.0239 | 0.415 | 290 |
| Loop correction disabled | 37 | 0 | 0.0440 | 0.465 | 197 |

This route shows a trade-off. Graph correction reduced trajectory error and increased tail latency. Local BA had a small translation benefit and a small rotational regression. During the default replay, mean processing time was 113.9 ms and 45 of 236 acquisitions exceeded the 100 ms camera period. Two public-dataset replays ran concurrently during this measurement. The estimator supports offline replay and soft real-time evaluation.

Batching local BA residual evaluation replaced a Python loop over observations with indexed rotation, projection and depth-error arrays. For three poses, 80 points and 240 observations, 51 interleaved measurements of 12 calls each gave median 1,599 µs before and 77 µs after. The largest absolute residual difference was 1.14×10⁻¹³. The timings apply to one residual evaluation. [Residual benchmark](results/batch-residual.json)

On the final three recorded keyframes, residual evaluation consumed 198 ms of a 301 ms scalar BA solve. The batched implementation used 16 ms of a 103 ms solve (medians across seven paired runs, 181 observations). The two solutions differed by at most 0.53 mm in translation and 0.015° in rotation. [Full-window profile](results/window-profile.json)

```sh
python -m slam.profile_window work/indoor work/indoor/estimate
python -m slam.benchmark
python -m slam.experiments work/indoor work/ablations
```

