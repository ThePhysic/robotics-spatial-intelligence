"""Typed recording SDK. Capture and delivery timestamps are signed integer nanoseconds."""

from __future__ import annotations

import json
import math
import operator
import sqlite3
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

CHUNK = 128 * 1024
MAX_SAMPLE = 32 * 1024 * 1024
KINDS = frozenset(
    [
        "color",
        "depth",
        "pose",
        "points",
        "tracks",
        "scalar",
        "vector",
        "state",
        "event",
        "loop",
        "calibration",
    ]
)


@dataclass(frozen=True)
class Sample:
    seq: int
    capture_ns: int
    delivery_ns: int
    missing: bool
    data: object


def _json(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode()


def _nanoseconds(value):
    if isinstance(value, bool):
        raise TypeError("timestamp must be signed integer nanoseconds")
    try:
        value = operator.index(value)
    except TypeError as exc:
        raise TypeError("timestamp must be signed integer nanoseconds") from exc
    if not -(2**63) <= value < 2**63:
        raise ValueError("timestamp outside signed 64-bit range")
    return value


def _finite_number(value):
    return (
        isinstance(value, (float, int))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _vector(value, size=None):
    return (
        isinstance(value, (list, tuple))
        and (size is None or len(value) == size)
        and all(_finite_number(v) for v in value)
    )


class Writer:
    def __init__(self, path):
        path = Path(path)
        with path.open("xb"):
            pass
        self.db = sqlite3.connect(path)
        self.db.executescript(
            "PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON; BEGIN IMMEDIATE;\n"
            + files(__package__).joinpath("schema.sql").read_text()
            + "\nCOMMIT;"
        )
        self.entries = self.nbytes = 0

    def log(self, entity, kind, capture_ns, data, *, frame="", delivery_ns=None):
        if (
            not isinstance(entity, str)
            or not 1 <= len(entity.encode()) <= 512
            or not isinstance(frame, str)
            or kind not in KINDS
        ):
            raise ValueError("invalid entity or telemetry kind")
        capture_ns = _nanoseconds(capture_ns)
        delivery_ns = capture_ns if delivery_ns is None else _nanoseconds(delivery_ns)
        if data is None:
            raw = b""
        elif kind in {"color", "depth"}:
            if not isinstance(data, bytes):
                raise TypeError("image samples require encoded bytes")
            raw = data
        else:
            if kind == "pose" and (
                not _vector(data, 7) or abs(math.hypot(*data[3:]) - 1) > 1e-4
            ):
                raise ValueError("pose requires xyz and a unit xyzw quaternion")
            if kind == "points" and (
                not isinstance(data, (list, tuple))
                or any(
                    not _vector(xyz, 3)
                    or any(abs(x) > 3.4028234663852886e38 for x in xyz)
                    for xyz in data
                )
            ):
                raise ValueError("invalid point cloud")
            if kind == "scalar" and not _finite_number(data):
                raise ValueError("invalid scalar")
            if kind == "vector" and not _vector(data):
                raise ValueError("invalid vector")
            raw = _json(data)
        if len(raw) > MAX_SAMPLE:
            raise ValueError("sample exceeds 32 MiB")
        if not self.db.in_transaction:
            self.db.execute("BEGIN IMMEDIATE")
        self.db.execute("SAVEPOINT sample")
        try:
            self.db.execute(
                "INSERT INTO entities(path,kind,frame) VALUES(?,?,?) ON CONFLICT(path) DO NOTHING",
                (entity, kind, frame),
            )
            row = self.db.execute(
                "SELECT id FROM entities WHERE path=? AND kind=? AND frame=?",
                (entity, kind, frame),
            ).fetchone()
            if row is None:
                raise ValueError("incompatible kind or frame for existing entity")
            cursor = self.db.execute(
                "INSERT INTO samples(entity,capture_ns,delivery_ns,missing,nbytes) VALUES(?,?,?,?,?)",
                (
                    row[0],
                    capture_ns,
                    delivery_ns,
                    data is None,
                    len(raw),
                ),
            )
            for part, offset in enumerate(range(0, len(raw), CHUNK)):
                self.db.execute(
                    "INSERT INTO chunks VALUES(?,?,?)",
                    (cursor.lastrowid, part, raw[offset : offset + CHUNK]),
                )
            self.db.execute("RELEASE sample")
        except Exception:
            self.db.execute("ROLLBACK TO sample")
            self.db.execute("RELEASE sample")
            raise
        self.entries += 1
        self.nbytes += len(raw)
        if self.entries >= 128 or self.nbytes >= 4 * 1024 * 1024:
            self.flush()

    def flush(self):
        """Publish a committed batch immediately to live viewers."""
        self.db.commit()
        self.entries = self.nbytes = 0

    def finish(self):
        self.flush()
        self.db.execute("UPDATE meta SET value='complete' WHERE key='state'")
        self.db.commit()
        self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        if kind is None:
            self.finish()
        else:
            self.db.close()


class Recording:
    def __init__(self, path):
        self.db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
        self.db.execute("PRAGMA cache_size=-4096")
        self.db.execute("PRAGMA mmap_size=0")
        if (
            self.db.execute("PRAGMA application_id").fetchone()[0] != 1345606722
            or self.db.execute("PRAGMA user_version").fetchone()[0] != 1
        ):
            self.db.close()
            raise ValueError("unsupported P4 recording")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.db.close()

    @property
    def complete(self):
        return (
            self.db.execute("SELECT value FROM meta WHERE key='state'").fetchone()[0]
            == "complete"
        )

    def entities(self):
        return self.db.execute(
            "SELECT path,kind,frame FROM entities ORDER BY path"
        ).fetchall()

    def _sample(self, row):
        seq, capture, delivery, missing, size, kind = row
        if not 0 <= size <= MAX_SAMPLE or (missing and size):
            raise ValueError("invalid sample length")
        data = bytearray()
        for index, (part, chunk) in enumerate(
            self.db.execute(
                "SELECT part,body FROM chunks WHERE seq=? ORDER BY part", (seq,)
            )
        ):
            if part != index or len(chunk) > CHUNK or len(data) + len(chunk) > size:
                raise ValueError("invalid recording chunk")
            data.extend(chunk)
        if len(data) != size:
            raise ValueError("incomplete sample")
        return Sample(
            seq,
            capture,
            delivery,
            bool(missing),
            None
            if missing
            else bytes(data)
            if kind in {"color", "depth"}
            else json.loads(data),
        )

    _query = (
        "SELECT seq,capture_ns,delivery_ns,missing,nbytes,kind FROM samples "
        "JOIN entities ON samples.entity=entities.id WHERE path=? "
    )

    def latest(self, entity, ns):
        row = self.db.execute(
            self._query + "AND capture_ns<=? ORDER BY capture_ns DESC,seq DESC LIMIT 1",
            (entity, _nanoseconds(ns)),
        ).fetchone()
        return self._sample(row) if row else None

    def range(self, entity, start=-(2**63), end=2**63 - 1):
        for row in self.db.execute(
            self._query + "AND capture_ns BETWEEN ? AND ? ORDER BY capture_ns,seq",
            (entity, _nanoseconds(start), _nanoseconds(end)),
        ):
            yield self._sample(row)
