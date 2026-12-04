# Reproduce the public-sequence comparison

Use Python 3.12 and install the root requirements. Both workloads span the full source recording with every third RGB timestamp selected before association. An absent depth match is an explicit gap. The association limit is 20 ms, depth frames are used once, and the adapter records actual skew. Logical pair availability uses the later RGB or depth acquisition. The archives have no transport timestamps. Readers of legacy public manifests reconstruct this bound from the association table.

| Recording | Why it is here | Input geometry |
|---|---|---|
| TUM RGB-D Freiburg 2 Pioneer 360 | Physical mobile-robot rotation and substantial RGB/depth asynchrony | Authors' recommended ROS-default pinhole for registered depth, 5000 integer units/m |
| Bonn RGB-D Dynamic balloon | A moving person and balloon in front of the camera | Published intrinsics and distortion, rectified RGB and registered depth, nearest-neighbor depth remap |

Sturm et al. document the TUM sequences, motion capture and CC BY 3.0 terms. Palazzolo et al. document the Bonn sequence and its OptiTrack reference. Raw sensor data stays in the local cache. The importer pins archive SHA-256 digests. [TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) · [TUM file formats](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats) · [Bonn dataset and calibration](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/)

```sh
python -m evaluation.fetch tum work/datasets
python -m evaluation.fetch bonn work/datasets
python -m evaluation.data work/datasets/rgbd_dataset_freiburg2_pioneer_360 work/tum --family tum
python -m evaluation.data work/datasets/rgbd_bonn_balloon work/bonn --family bonn
for seq in tum bonn; do
  python -m slam track --observations work/$seq/observations --output work/$seq/estimate
  python -m evaluation.baseline work/$seq/observations work/$seq/baseline
done
python -m evaluation.report work/tum work/bonn --output work/public-results
```

An existing author-provided archive can be passed to the fetch command with `--archive FILE`. The depth pairing runs on the selected timestamps. Coverage uses **every selected exposure**, including an exposure with no matching depth image. The baseline uses OpenCV's dense photometric and ICP odometry with the same pinhole calibration, registered metric depth, default solver settings, a fixed seed, and one OpenCV thread. OpenCV returns destination-from-source; the baseline inverts this increment and composes it onto the last successfully localized frame. It retains that frame when a pair is missing or rejected. The project's estimator explicitly attempts keyframe relocalization after loss. [OpenCV RGB-D odometry](https://docs.opencv.org/4.x/df/ddc/classcv_1_1rgbd_1_1Odometry.html)

## Trajectory metrics

The evaluator interpolates translation linearly and rotation with SLERP between bracketing reference measurements up to 50 ms apart. It never extrapolates. The first row at a repeated TUM motion-capture timestamp wins. Rigid least-squares alignment uses a proper rotation and translation without scale fitting. ATE is the RMS Euclidean error for matched estimated positions. Orientations are available for first-pose alignment and endpoint-relative error on the simulator and TUM. The one-second RPE pairs endpoints within 50 ms of the target interval. An endpoint pair may span a recovery. Bonn scores use aligned camera and marker positions. The unverified marker-to-camera extrinsic leaves a possible lever-arm error and prevents a camera-frame relative-pose comparison.

Each method is scored over its own supported poses. Check the sample counts, coverage and untracked intervals before comparing errors across methods. Processing times cover decode and the per-frame algorithm call on one shared Windows workstation. They exclude upstream acquisition, sensor delay, recording finalization and presentation. System-level latency uses both clocks only when capture and processing timestamps share a calibrated clock domain. [Machine-readable measurements](../reports/public-evaluation.json)
