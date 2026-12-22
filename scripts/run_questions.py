"""Run the answers to the five official question documents and save their output.

    python scripts/run_questions.py            # all five parts
    python scripts/run_questions.py 1 4        # selected parts

Each part runs in its own Spark session. Output goes to artifacts/questions/partN/.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import build_spark  # noqa: E402
from questions import run_part  # noqa: E402

PARTS = {1: "part1_hadoop_hive", 2: "part2_spark_eda", 3: "part3_spark_ml", 4: "part4_streaming", 5: "part5_parallelism"}


def main(argv: list[str]) -> None:
    for part in [int(a) for a in argv] or list(PARTS):
        importlib.import_module(f"questions.{PARTS[part]}")
        # FAIR scheduling only matters for part 5, where jobs are submitted from several threads.
        extra = {"spark.scheduler.mode": "FAIR"} if part == 5 else {}
        spark = build_spark(f"module7-questions-part{part}", shuffle_partitions=4, extra_conf=extra)
        try:
            run_part(part, {"spark": spark})
        finally:
            spark.stop()


if __name__ == "__main__":
    main(sys.argv[1:])
