# Simulated and recorded RGB-D observations

The indoor simulation and the Bonn Balloon recording both presented approximately ten selected RGB acquisitions per second. The equivalent rate on TUM Pioneer 360 was 5.66 Hz, and the average rate of usable RGB-D pairs fell to 3.86 Hz. The same estimator received calibrated RGB-D pairs in all three runs. Every selected acquisition contributes to the coverage denominator. [Machine-readable comparison](sensor-comparison.json)

| Measured quantity | Indoor simulation | TUM Pioneer 360 | Bonn Balloon |
| --- | ---: | ---: | ---: |
| Image size | 320×240 | 640×480 | 640×480 |
| Source RGB cadence, Hz | 10.00 scheduled | 16.98 captured | 29.84 captured |
| Selected / usable pairs / emitted poses | 236 / 230 / 230 | 409 / 279 / 97 | 147 / 146 / 146 |
| Usable pair cadence, Hz | 9.74 | 3.86 | 9.95 |
| Longest interval between usable pairs, ms | 700 | 1,068 | 101 |
| Absolute RGB–depth skew, median / p95 ms | 0 / 0 | 0.026 / 3.133 | 8.740 / 15.903 |
| Capture-to-delivery delay, median / p95 ms | 23.93 / 27.55 modeled | unavailable | unavailable |
| Decode through valid pose return, median / p95 ms | 80 / 393 | 107 / 923 | 76 / 210 |
| Estimated coverage | 97.5% | 23.7% | 99.3% |
| Rigid-aligned ATE RMSE, m | 0.0237 | 0.1418 | 0.0688 |
| One-second relative translation RMSE, m | 0.0227 | 0.1080 | unavailable |
| Independently referenced pose estimates / relative pairs | 230 / 214 | 97 / 33 | 146 / 0 |

The simulator sampled RGB and depth at a shared event, then delayed delivery and interrupted the camera for six acquisitions. Both public adapters selected every third RGB exposure across the entire sequence and accepted a unique depth timestamp within 20 ms. Both selections retained the first and last source exposure, allowing source cadence to be computed from the original RGB count and elapsed time. Skew statistics describe accepted pairs. On TUM, 130 RGB acquisitions had no qualifying depth partner and 182 paired acquisitions yielded no pose. These represent different causes of missing coverage.

**What transfers between runs.** Measured acquisition cadence, association gaps, RGB-D pairing skew, and coverage have compatible units and definitions. Each recording also supports comparison of estimates against its own reference. The simulator followed a seeded ground-robot loop with a moving object and covered 11.45 m of sampled reference motion. TUM used a Kinect on a joystick-operated Pioneer robot executing a turn. Its sampled reference positions accumulated 16.23 m. Bonn supplied a dynamic physical indoor scene with balloon activity and optical motion-capture reference, covering 2.75 m at the available reference samples. Bonn’s aligned position error compares the camera estimate to the marker origin. The camera-to-marker extrinsic remains unverified, so camera-frame relative translation and orientation errors are unavailable. These distinct paths, motions, environments and cameras limit conclusions about simulation fidelity. [TUM sequence description](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download) · [Bonn dataset description](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/)

**What was timed.** The replay timer uses the workstation's monotonic clock from before image decode to estimator return. The table includes acquisitions that returned a valid pose. The JSON separately reports paired acquisitions that failed. Public manifest delivery times record the later exposure as the earliest logical availability of the pair. Physical transport latency and exposure-to-live-pose latency are unavailable. The simulated delivery delay uses simulation time and was measured independently of workstation processing. The replays ran concurrently on a shared Windows 11 Ryzen 9 7940HS workstation, Python 3.12.5 and OpenCV 4.12. The physical recordings belong to the dataset providers. Deployment and timing on project-owned robot hardware remain unvalidated.

Run the flagship and public benchmark as described in the repository README, then pass the three completed run directories. The example uses the paths of the measured runs. Timing fields vary when the estimators are rerun.

```sh
python -m evaluation.sensor_comparison build/indoor-sim-v2 work/public-validation/tum work/public-validation/bonn --output reports/sensor-comparison.json
python -m pytest -q evaluation/test_sensor_comparison.py
```
