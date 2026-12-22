"""Hadoop/Hive storage layer of the project.

Local execution uses Spark's Hive support: an embedded Derby Hive metastore and
a Hive-managed warehouse on the local filesystem.  The HiveQL below is real
HiveQL executed through the Hive catalog (``spark.sql`` with
``spark.sql.catalogImplementation=hive``); the storage URI is ``file://``
instead of ``hdfs://``.  ``hadoop/`` contains the equivalent cluster-ready
HDFS/Hive scripts for a real deployment (not executed in this local run).
"""
from __future__ import annotations

import json
from pathlib import Path

from config import ARTIFACT_DIR, DATA_DIR, HIVE_CLIENTS_TABLE, HIVE_DB, HIVE_FULL_TABLE, HIVE_WAREHOUSE
import pyspark.sql.functions as F

HIVE_ARTIFACT_DIR = ARTIFACT_DIR / "hive"

MONTH_ORDER = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def load_raw(spark):
    """Read bank.csv (brief dataset) and bank-full.csv (scale-out benchmark)."""
    clients = spark.read.csv(str(DATA_DIR / "bank.csv"), sep=";", header=True, inferSchema=True)
    full = spark.read.csv(str(DATA_DIR / "bank-full.csv"), sep=";", header=True, inferSchema=True)
    return clients, full


def build_hive_warehouse(spark, clients, full):
    """Create the Hive database and load both datasets as partitioned tables."""
    spark.sql(f"CREATE DATABASE IF NOT EXISTS {HIVE_DB}")
    spark.sql(f"USE {HIVE_DB}")
    spark.sql(f"DROP TABLE IF EXISTS {HIVE_CLIENTS_TABLE}")
    spark.sql(f"DROP TABLE IF EXISTS {HIVE_FULL_TABLE}")

    # Managed Hive tables, partitioned by contact month (12 partitions).
    # The files land in hive_warehouse/bankdb.db/<table>/month=<m>/ as Parquet.
    (clients.write.mode("overwrite").partitionBy("month").saveAsTable(f"{HIVE_DB}.{HIVE_CLIENTS_TABLE}"))
    (full.write.mode("overwrite").partitionBy("month").saveAsTable(f"{HIVE_DB}.{HIVE_FULL_TABLE}"))

    tables = [r.tableName for r in spark.sql(f"SHOW TABLES IN {HIVE_DB}").collect()]
    partitions = [r[0] for r in spark.sql(f"SHOW PARTITIONS {HIVE_DB}.{HIVE_CLIENTS_TABLE}").collect()]
    return {"tables": sorted(tables), "partitions": sorted(partitions),
            "partition_count": len(partitions)}


def run_hive_queries(spark):
    """Run the HiveQL queries that back the data-management section.

    Returns ``(results, evidence)`` where ``results`` maps a query id to a
    pandas DataFrame and ``evidence`` is a JSON-serialisable dict.
    """
    HIVE_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    spark.sql(f"USE {HIVE_DB}")

    queries = {
        "hive_q1_target": f"""
            SELECT y AS subscribed,
                   COUNT(*) AS clients,
                   ROUND(AVG(balance), 1) AS avg_balance,
                   ROUND(AVG(duration), 1) AS avg_duration_sec,
                   ROUND(AVG(age), 1) AS avg_age
            FROM {HIVE_CLIENTS_TABLE}
            GROUP BY y
            ORDER BY subscribed
        """,
        "hive_q2_rate_by_job": f"""
            SELECT job,
                   COUNT(*) AS clients,
                   SUM(CASE WHEN y = 'yes' THEN 1 ELSE 0 END) AS subscribers,
                   ROUND(100.0 * SUM(CASE WHEN y = 'yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS subscribe_rate_pct
            FROM {HIVE_CLIENTS_TABLE}
            GROUP BY job
            ORDER BY subscribe_rate_pct DESC
        """,
        "hive_q3_rate_by_month": f"""
            SELECT month,
                   COUNT(*) AS clients,
                   SUM(CASE WHEN y = 'yes' THEN 1 ELSE 0 END) AS subscribers,
                   ROUND(100.0 * SUM(CASE WHEN y = 'yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS subscribe_rate_pct
            FROM {HIVE_CLIENTS_TABLE}
            GROUP BY month
        """,
        "hive_q4_rate_by_contact_poutcome": f"""
            SELECT contact, poutcome,
                   COUNT(*) AS clients,
                   SUM(CASE WHEN y = 'yes' THEN 1 ELSE 0 END) AS subscribers,
                   ROUND(100.0 * SUM(CASE WHEN y = 'yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS subscribe_rate_pct
            FROM {HIVE_CLIENTS_TABLE}
            GROUP BY contact, poutcome
            ORDER BY subscribe_rate_pct DESC
        """,
        "hive_q5_top_segments": f"""
            SELECT job, education,
                   COUNT(*) AS clients,
                   SUM(CASE WHEN y = 'yes' THEN 1 ELSE 0 END) AS subscribers,
                   ROUND(100.0 * SUM(CASE WHEN y = 'yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS subscribe_rate_pct
            FROM {HIVE_CLIENTS_TABLE}
            GROUP BY job, education
            HAVING COUNT(*) >= 50
            ORDER BY subscribe_rate_pct DESC
            LIMIT 10
        """,
        "hive_q6_full_table_partitions": f"""
            SELECT month, COUNT(*) AS clients,
                   ROUND(100.0 * SUM(CASE WHEN y = 'yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS subscribe_rate_pct
            FROM {HIVE_FULL_TABLE}
            GROUP BY month
        """,
    }

    results = {}
    for qid, sql in queries.items():
        pdf = spark.sql(sql).toPandas()
        if qid == "hive_q3_rate_by_month":
            pdf["month"] = pdf["month"].astype(str)
            pdf["_ord"] = pdf["month"].map({m: i for i, m in enumerate(MONTH_ORDER)})
            pdf = pdf.sort_values("_ord").drop(columns="_ord").reset_index(drop=True)
        if qid == "hive_q6_full_table_partitions":
            pdf["month"] = pdf["month"].astype(str)
            pdf["_ord"] = pdf["month"].map({m: i for i, m in enumerate(MONTH_ORDER)})
            pdf = pdf.sort_values("_ord").drop(columns="_ord").reset_index(drop=True)
        pdf.to_csv(HIVE_ARTIFACT_DIR / f"{qid}.csv", index=False)
        results[qid] = pdf

    # --- evidence: table metadata, partitions and partition pruning ----------
    count_clients = spark.sql(f"SELECT COUNT(*) AS n FROM {HIVE_CLIENTS_TABLE}").collect()[0]["n"]
    count_full = spark.sql(f"SELECT COUNT(*) AS n FROM {HIVE_FULL_TABLE}").collect()[0]["n"]
    describe = [r for r in spark.sql(f"DESCRIBE FORMATTED {HIVE_CLIENTS_TABLE}").collect()]
    describe_rows = [(r["col_name"], r["data_type"], r["comment"]) for r in describe if r["col_name"]]
    explain_may = "\n".join(r[0] for r in spark.sql(
        f"EXPLAIN SELECT COUNT(*) FROM {HIVE_CLIENTS_TABLE} WHERE month = 'may'").collect())
    explain_all = "\n".join(r[0] for r in spark.sql(
        f"EXPLAIN SELECT COUNT(*) FROM {HIVE_CLIENTS_TABLE}").collect())
    may_partition_rows = spark.sql(
        f"SELECT COUNT(*) AS n FROM {HIVE_CLIENTS_TABLE} WHERE month = 'may'").collect()[0]["n"]
    all_rows = count_clients

    evidence = {
        "engine": "Spark 4.3.0 with Hive support (spark.sql.catalogImplementation=hive)",
        "database": HIVE_DB,
        "metastore": "embedded Apache Derby (Hive metastore schema)",
        "warehouse_dir": HIVE_WAREHOUSE.as_posix(),
        "tables": {
            HIVE_CLIENTS_TABLE: {"rows": int(count_clients), "partitions": 12, "partition_col": "month"},
            HIVE_FULL_TABLE: {"rows": int(count_full), "partitions": 12, "partition_col": "month"},
        },
        "describe_bank_clients": [list(r) for r in describe_rows if r[0] in
                                  ("age", "job", "marital", "education", "default", "balance", "housing",
                                   "loan", "contact", "day", "month", "duration", "campaign", "pdays",
                                   "previous", "poutcome", "y", "# Partition Information")],
        "partition_pruning": {
            "query": "SELECT COUNT(*) FROM bank_clients WHERE month = 'may'",
            "rows_returned": int(may_partition_rows),
            "total_rows": int(all_rows),
            "share_of_rows": round(may_partition_rows / all_rows, 4),
            "explain_where_may_contains_partition_filters": "PartitionFilters" in explain_may,
            "explain_full_scan_contains_partition_filters": "PartitionFilters" in explain_all,
            "explain_where_may_plan_excerpt": explain_may[:2000],
        },
        "queries": list(queries.keys()),
    }
    with open(HIVE_ARTIFACT_DIR / "hive_evidence.json", "w", encoding="utf-8") as fh:
        json.dump(evidence, fh, indent=2, default=str)
    with open(HIVE_ARTIFACT_DIR / "hive_queries.sql", "w", encoding="utf-8") as fh:
        fh.write("-- HiveQL executed through Spark's Hive catalog (local embedded metastore)\n")
        fh.write(f"CREATE DATABASE IF NOT EXISTS {HIVE_DB};\nUSE {HIVE_DB};\n\n")
        for qid, sql in queries.items():
            fh.write(f"-- {qid}\n{sql.strip()};\n\n")
    return results, evidence
