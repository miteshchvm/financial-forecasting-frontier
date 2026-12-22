#!/usr/bin/env bash
# Load the UCI Bank Marketing CSVs to HDFS and create the Hive-partitioned
# Parquet warehouse tables.  Run on a Hadoop edge node (NOT executed in the
# local Windows run; see hadoop/README.md).
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HDFS_DATA="${HDFS_DATA:-/data/bank}"
HDFS_WAREHOUSE="${HDFS_WAREHOUSE:-/warehouse}"
HIVE_DB="${HIVE_DB:-bankdb}"

echo "[1/4] Creating HDFS directories"
hdfs dfs -mkdir -p "${HDFS_DATA}" "${HDFS_WAREHOUSE}"

echo "[2/4] Uploading raw CSVs"
hdfs dfs -put -f "${PROJECT_ROOT}/data/bank.csv"       "${HDFS_DATA}/bank.csv"
hdfs dfs -put -f "${PROJECT_ROOT}/data/bank-full.csv"  "${HDFS_DATA}/bank-full.csv"
hdfs dfs -put -f "${PROJECT_ROOT}/data/bank-names.txt" "${HDFS_DATA}/bank-names.txt"
hdfs dfs -ls -h "${HDFS_DATA}"

echo "[3/4] Creating Hive database and loading partitioned Parquet tables with Spark"
# Run the Hive-layer builder against the cluster catalog.  The same functions
# are used by the local pipeline; only the environment differs.
export FF_MASTER="${FF_MASTER:-yarn}"
export FF_WAREHOUSE="${HDFS_WAREHOUSE}"
export FF_HIVE_METASTORE_URI="${FF_HIVE_METASTORE_URI:-thrift://hive-metastore:9083}"

spark-submit \
  --master "${FF_MASTER}" \
  --deploy-mode client \
  --conf "spark.sql.warehouse.dir=${HDFS_WAREHOUSE}" \
  --conf "spark.hadoop.hive.metastore.uris=${FF_HIVE_METASTORE_URI}" \
  --conf spark.sql.catalogImplementation=hive \
  --conf spark.sql.sources.partitionOverwriteMode=dynamic \
  --conf spark.hadoop.hive.exec.dynamic.partition.mode=nonstrict \
  "${PROJECT_ROOT}/scripts/cluster_load_hive.py"

echo "[4/4] Done. Verify with:  beeline -u jdbc:hive2://hive-server2:10000/${HIVE_DB} -e 'SHOW PARTITIONS bank_clients;'"
