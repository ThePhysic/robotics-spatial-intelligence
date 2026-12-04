# Recorded replay and release provenance

The hosted replay derives from `flagship-v3.p4db` in release tag `flagship-v2`. Release tags identify the publication. File suffixes identify recording revisions. The earlier `flagship-v1` release contains the historical `flagship-v2.*` files used in the original WSL viewer benchmarks. Both releases preserve their original file names and hashes. [Audited release](https://github.com/ThePhysic/robotics-spatial-intelligence/releases/tag/flagship-v2) · [Earlier release](https://github.com/ThePhysic/robotics-spatial-intelligence/releases/tag/flagship-v1)

The 23.5-second indoor route used scenario seed 41873. The browser displays the selected RGB capture as lossless WebP with unchanged pixel dimensions. It pairs tracking state, inliers, processing time, the online pose and simulated IMU z specific force at that exact capture timestamp. The simulator's estimated delivery delay is shown separately. A gap keeps its timestamp and has no image or pose. Event buttons come from recorded outage, relocalization and verified loop messages. The trajectory uses the estimator's X/Z map plane and reflects the pose emitted at each capture.

| Audited file | Bytes | SHA-256 |
| --- | ---: | --- |
| `flagship-v3.p4db` | 95,428,608 | `9b4d7902c081192f842657a4b985fa4128eb943396bed737817f688fbd09ae9c` |
| `flagship-v3.rrd` | 13,893,717 | `0156e865b25aa2ae0cc6dd0df06d838b5508812b8c7d7536027c7bee5819bf5c` |

The GitHub Pages build downloads and verifies the frozen database before generating a static export. The export includes 230 RGB images and a compact JSON timeline. The complete site is about 5 MB, and the browser requests image files as needed. Open the native recording for depth, camera calibration, the reference trajectory, the final map and other streams.

```sh
python -m pip install Pillow==13.0.0
PYTHONPATH=visualization/python python scripts/build_pages.py /path/to/flagship-v3.p4db work/preview/robotics-spatial-intelligence
python -m http.server 8754 --bind 127.0.0.1 --directory work/preview
```

Visit `http://127.0.0.1:8754/robotics-spatial-intelligence/`. A second HTML mode shares the layout and interaction code with the Rust loopback server. Figures and the share image can be rebuilt with `python scripts/presentation_figures.py` using the main Python requirements. [Hosted replay](https://thephysic.github.io/robotics-spatial-intelligence/) · [Flagship measurements](../reports/flagship.json)
