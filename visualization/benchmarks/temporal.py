"""Compare B-tree latest-at with a table scan for identical random lookups."""

import argparse
import json
import random
import sqlite3
import statistics
from pathlib import Path
from time import perf_counter_ns


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("recording", type=Path)
    args = arg.parse_args()
    db = sqlite3.connect(args.recording.resolve().as_uri() + "?mode=ro", uri=True)
    db.execute("PRAGMA cache_size=-4096")
    db.execute("PRAGMA mmap_size=0")
    entity = db.execute("SELECT id FROM entities WHERE path='robot/imu'").fetchone()[0]
    lo, hi, n = db.execute(
        "SELECT min(capture_ns),max(capture_ns),count(*) FROM samples WHERE entity=?",
        (entity,),
    ).fetchone()
    count = db.execute("SELECT count(*) FROM samples").fetchone()[0]
    rng = random.Random(4788)
    times = [rng.randint(lo, hi) for _ in range(220)]
    measurements = {"index": [], "scan": []}
    db.execute("BEGIN")
    for i, t in enumerate(times):
        rows = []
        for label in ("scan", "index") if i % 2 else ("index", "scan"):
            lookup = "INDEXED BY temporal" if label == "index" else "NOT INDEXED"
            start = perf_counter_ns()
            rows.append(
                db.execute(
                    "SELECT seq,capture_ns FROM samples "
                    + lookup
                    + " WHERE entity=? AND capture_ns<=? ORDER BY capture_ns DESC,seq DESC LIMIT 1",
                    (entity, t),
                ).fetchone()
            )
            elapsed_us = (perf_counter_ns() - start) / 1000
            if i >= 20:
                measurements[label].append(elapsed_us)
        assert rows[0] == rows[1]
    print(
        json.dumps(
            {
                "entity": "robot/imu",
                "observations": n,
                "total_samples": count,
                "queries": len(times) - 20,
                "median_us": {
                    label: statistics.median(xs) for label, xs in measurements.items()
                },
                "p95_us": {
                    label: sorted(xs)[189] for label, xs in measurements.items()
                },
            }
        )
    )


if __name__ == "__main__":
    main()
