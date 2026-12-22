"""Run only the data-parallelism benchmark (1.81M-row workload).

This is the long stage of the notebook, as a separate script, so it can
be repeated without the modelling and streaming sections.

    python scripts/run_benchmark.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import BENCH_DIR, DATA_DIR, build_spark  # noqa: E402
from benchmark import run_benchmark  # noqa: E402


def main() -> None:
    spark = build_spark("ff-benchmark-standalone")
    try:
        full = spark.read.csv(str(DATA_DIR / "bank-full.csv"), sep=";", header=True, inferSchema=True)
        spark, df, summary = run_benchmark(spark, full)
        print(df.to_string(index=False))
        print(json.dumps(summary, indent=2))
    finally:
        try:
            spark.stop()
        except Exception:
            pass


if __name__ == "__main__":
    main()
