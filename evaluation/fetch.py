"""Download and verify published archives, extracting only the RGB-D benchmark inputs."""

import argparse
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen

SOURCES = {
    "tum": (
        "https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_pioneer_360.tgz",
        "rgbd_dataset_freiburg2_pioneer_360",
        "35bd9d764e29a52a90c166ae93fe648a1c540f636c5f690d87aca5f884e2c8ce",
    ),
    "bonn": (
        "https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/rgbd_bonn_balloon.zip",
        "rgbd_bonn_balloon",
        "36fb4aa54b10d7533a94a1aec79a7693a8f4aa35fd88510ecfbae1382952175a",
    ),
}


def download(url, path):
    """Bound each transfer and retry interrupted byte ranges."""
    with urlopen(Request(url, method="HEAD"), timeout=30) as response:
        length = int(response.headers["Content-Length"])
    chunk = 4 * 1024 * 1024

    def read_part(start):
        end = min(length, start + chunk) - 1
        target = path.parent / f"{start}.part"
        for trial in range(3):
            try:
                req = Request(url, headers={"Range": f"bytes={start}-{end}"})
                with urlopen(req, timeout=90) as r, target.open("wb") as f:
                    if (
                        r.status != 206
                        or r.headers["Content-Range"] != f"bytes {start}-{end}/{length}"
                    ):
                        raise ValueError("source did not honor byte range")
                    shutil.copyfileobj(r, f)
                if target.stat().st_size != end - start + 1:
                    raise OSError("incomplete range")
                return target
            except OSError:
                if trial == 2:
                    raise

    with ThreadPoolExecutor(max_workers=4) as pool, path.open("wb") as out:
        for part in pool.map(read_part, range(0, length, chunk)):
            with part.open("rb") as f:
                shutil.copyfileobj(f, out)
            part.unlink()


def fetch(family, cache, archive=None):
    url, name, expected = SOURCES[family]
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / name
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=cache) as temporary:
        stage = Path(temporary)
        if archive is None:
            archive = stage / "archive"
            download(url, archive)
        with archive.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if expected and expected != digest:
            raise ValueError("dataset archive digest mismatch")
        extracted = stage / name

        def copy(filename, file):
            parts = PurePosixPath(filename).parts
            if not parts or ".." in parts:
                return
            if parts[-1] in {"rgb.txt", "depth.txt", "groundtruth.txt"}:
                relative = Path(parts[-1])
            elif (
                len(parts) > 1
                and parts[-2] in {"rgb", "depth"}
                and parts[-1].endswith(".png")
            ):
                relative = Path(*parts[-2:])
            else:
                return
            target = extracted / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as out, file() as source:
                shutil.copyfileobj(source, out)

        if zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as z:
                for item in z.infolist():
                    if not item.is_dir():
                        copy(item.filename, lambda item=item: z.open(item))
        else:
            with tarfile.open(archive) as z:
                for item in z:
                    if item.isfile():
                        copy(item.name, lambda item=item: z.extractfile(item))
        for required in ("rgb.txt", "depth.txt", "groundtruth.txt"):
            if not (extracted / required).is_file():
                raise ValueError(f"archive lacks {required}")
        (extracted / "source.json").write_text(
            json.dumps({"url": url, "sha256": digest}, indent=2)
        )
        os.rename(extracted, dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=SOURCES)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--archive", type=Path)
    a = parser.parse_args()
    print(fetch(a.family, a.cache, a.archive))
