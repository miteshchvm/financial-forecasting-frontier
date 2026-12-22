#!/usr/bin/env bash
# Run the full Module 7 pipeline on a YARN cluster against the Hive metastore.
# NOT executed in the local Windows run; see hadoop/README.md.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export FF_MASTER="${FF_MASTER:-yarn}"
export FF_WAREHOUSE="${FF_WAREHOUSE:-hdfs:///warehouse}"
export FF_HIVE_METASTORE_URI="${FF_HIVE_METASTORE_URI:-thrift://hive-metastore:9083}"
export FF_RAW_DIR="${FF_RAW_DIR:-hdfs:///data/bank}"

echo "Running full pipeline on ${FF_MASTER} (warehouse ${FF_WAREHOUSE})"
# The benchmark stage restarts Spark with local[1]/local[4] sessions, which is
# only meaningful on a single machine; on a cluster use --skip-benchmark and
# run the benchmark separately with spark-submit on the same data volume.
spark-submit \
  --master "${FF_MASTER}" \
  --deploy-mode client \
  --num-executors 4 \
  --executor-cores 2 \
  --executor-memory 4g \
  --conf "spark.sql.warehouse.dir=${FF_WAREHOUSE}" \
  --conf "spark.hadoop.hive.metastore.uris=${FF_HIVE_METASTORE_URI}" \
  --conf spark.sql.catalogImplementation=hive \
  --conf spark.sql.shuffle.partitions=32 \
  "${PROJECT_ROOT}/scripts/run_pipeline.py" --skip-benchmark

echo "Done. Artifacts written under ${PROJECT_ROOT}/artifacts, models/, reports/figures/."
