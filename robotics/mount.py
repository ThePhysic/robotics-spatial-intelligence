"""Read a surveyed rigid camera-to-body transform, in metres and xyzw order."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


class Mount:
    def __init__(self, data):
        self.body = data["parent_frame"]
        self.optical = data["child_frame"]
        if (
            not all(
                isinstance(f, str) and f and f.strip() == f and not f.startswith("/")
                for f in (self.body, self.optical)
            )
            or self.body == self.optical
        ):
            raise ValueError("invalid mount frames")
        t = np.array(data["translation_m"], dtype=float)
        q = np.array(data["quaternion_xyzw"], dtype=float)
        if (
            t.shape != (3,)
            or q.shape != (4,)
            or not np.all(np.isfinite(t))
            or not np.isclose(np.linalg.norm(q), 1.0, atol=1e-6)
        ):
            raise ValueError(
                "mount requires a finite translation and unit xyzw quaternion"
            )
        self.body_from_optical = np.eye(4)
        self.body_from_optical[:3, :3] = Rotation.from_quat(q).as_matrix()
        self.body_from_optical[:3, 3] = t
        self.optical_from_body = np.linalg.inv(self.body_from_optical)

    @classmethod
    def read(cls, path):
        return cls(json.loads(Path(path).read_text()))
