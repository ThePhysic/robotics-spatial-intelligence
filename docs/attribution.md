# Rights and third-party attribution

The original project code, documentation, and author-generated recordings are published for inspection. No license grant is stated for the original project materials. Third-party software and datasets retain their own terms.

| Source | Use in this project |
| --- | --- |
| [Bullet Physics](https://github.com/bulletphysics/bullet3/blob/master/LICENSE.txt) | Rigid-body integration and contact solving. |
| [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/) | Message types, clocks, middleware, and transform publication. Consult the licenses of the individual ROS packages. |
| [OpenCV](https://opencv.org/license/), [NumPy](https://numpy.org/doc/stable/license.html), [SciPy](https://scipy.org/) | Feature extraction, pose-solving primitives, the RGB-D ICP baseline and numerical optimization. |
| [SQLite](https://sqlite.org/copyright.html), [wgpu](https://github.com/gfx-rs/wgpu), [egui](https://github.com/emilk/egui) | Transactional storage, graphics API, and desktop UI framework. Rust dependency versions are listed in the Cargo lockfile. |
| [Rerun](https://github.com/rerun-io/rerun) | Export and verification of the interoperable RRD recording. |
| [TUM RGB-D, Sturm et al.](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) and [Bonn RGB-D Dynamic, Palazzolo et al.](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/) | Public evaluation sequences. Obtain data from the providers and follow their published terms. The repository carries derived results and plots. The hosted demonstration and release recordings use only the generated indoor simulation. |

The exact Python dependency versions for the evaluation are in `requirements.txt`. The SDK's optional Rerun export dependencies are declared separately. [Original engineering contributions](portfolio.md) · [Evaluation protocol and dataset citations](evaluation.md)
