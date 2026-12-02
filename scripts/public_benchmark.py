"""Run both estimators on the same prepared datasets and regenerate the evidence."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.data import prepare
from evaluation.fetch import SOURCES
from evaluation.report import report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path, help="directory of extracted source sequences")
    p.add_argument("output", type=Path, help="fresh benchmark directory")
    p.add_argument("--tum", type=Path, help="existing extracted TUM sequence")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    runs = []
    for family, (_, name, _) in SOURCES.items():
        run = a.output / family
        source = a.tum if family == "tum" and a.tum else a.cache / name
        prepare(source, run, family)
        for args in [
            [
                "slam",
                "track",
                "--observations",
                str((run / "observations").resolve()),
                "--output",
                str((run / "estimate").resolve()),
            ],
            [
                "evaluation.baseline",
                str((run / "observations").resolve()),
                str((run / "baseline").resolve()),
            ],
        ]:
            subprocess.run([sys.executable, "-m", *args], cwd=ROOT, check=True)
        runs.append(run)
    report(runs, a.output / "reports")


if __name__ == "__main__":
    main()
