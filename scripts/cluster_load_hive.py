"""Cluster helper: read raw CSVs from HDFS and build the Hive warehouse tables.

Invoked by ``hadoop/01_load_to_hdfs.sh`` via ``spark-submit``.  Uses the exact
same functions as the local pipeline; only the storage/metastore URIs change
(``FF_MASTER``, ``FF_WAREHOUSE``, ``FF_HIVE_METASTORE_URI``, ``FF_RAW_DIR``).

Example
-------
    FF_MASTER=yarn FF_WAREHOUSE=hdfs:///warehouse \\
    FF_HIVE_METASTORE_URI=thrift://hive-metastore:9083 \\
    FF_RAW_DIR=hdfs:///data/bank \\
    spark-submit scripts/cluster_load_hive.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import build_spark  # noqa: E402
from hive_layer import build_hive_warehouse, run_hive_queries  # noqa: E402


def main() -> None:
    raw_dir = os.environ.get("FF_RAW_DIR", "hdfs:///data/bank").rstrip("/")
    spark = build_spark("ff-cluster-load-hive")
    try:
        clients = spark.read.csv(f"{raw_dir}/bank.csv", sep=";", header=True, inferSchema=True)
        full = spark.read.csv(f"{raw_dir}/bank-full.csv", sep=";", header=True, inferSchema=True)
        print(f"Read {clients.count():,} clients and {full.count():,} full rows from {raw_dir}")
        meta = build_hive_warehouse(spark, clients, full)
        results, evidence = run_hive_queries(spark)
        print("Hive tables:", meta["tables"], "| partitions:", meta["partition_count"])
        print("Partition pruning:", evidence["partition_pruning"]["explain_where_may_contains_partition_filters"])
        print(json.dumps({k: v["rows"] for k, v in evidence["tables"].items()}, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
