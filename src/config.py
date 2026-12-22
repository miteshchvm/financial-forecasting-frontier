"""Shared configuration for the Module 7 distributed-ML project.

Everything in this project runs on a *local* Spark cluster (``local[4]`` by default)
with Spark's Hive support enabled: an embedded Derby Hive metastore and a
Hive-managed warehouse on the local filesystem.  The same code paths map to a
real cluster by changing ``master``, the warehouse URI and the metastore URI
(see ``hadoop/`` for cluster-ready scripts).

The set-up below is needed on Windows:

* ``TEMP``/``TMP`` are redirected into the project so Spark's ``spark-class``
  launcher can write its temporary command file (some sandboxed shells deny
  writes from grandchild processes to the user temp directory).
* ``HADOOP_HOME`` points at the ``winutils.exe`` downloaded by
  ``scripts/setup_env.py``; Hadoop's Windows file layer needs it for Hive.
* ``SPARK_LOCAL_IP`` pins the driver to loopback so the Python gateway does not
  advertise an unresolvable hostname.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
MODEL_DIR = ROOT / "models"
ARTIFACT_DIR = ROOT / "artifacts"
STREAMING_DIR = ROOT / "streaming"
STREAMING_INPUT_DIR = STREAMING_DIR / "input"
STREAMING_OUTPUT_DIR = STREAMING_DIR / "output"
BENCH_DIR = ROOT / "benchmarks"
HIVE_WAREHOUSE = ROOT / "hive_warehouse"

RUNTIME_DIR = ROOT / ".runtime"
SPARK_TMP = RUNTIME_DIR / "spark_tmp"
HIVE_METASTORE_DIR = RUNTIME_DIR / "hive_metastore"
CHECKPOINT_DIR = RUNTIME_DIR / "checkpoints"
HADOOP_HOME = ROOT / ".tools" / "hadoop"

# --- Project metadata ---------------------------------------------------------
AUTHOR = "Mitesh Chavan"
DATE = "December 2026"
GITHUB_URL = "https://github.com/miteshchvm/financial-forecasting-frontier"
PROJECT_TITLE = "Financial Forecasting Frontier: Distributed ML"
MODULE_NAME = "Module 7: Distributed Machine Learning"
DATASET_NAME = "UCI Bank Marketing (bank.csv)"

SEED = 42
TARGET = "y"
POSITIVE_LABEL = "yes"

# Spark defaults.  local[4] is enough to exercise parallel execution on this
# machine while keeping the notebook well inside a normal PC's memory.
DEFAULT_MASTER = "local[4]"
DRIVER_MEMORY = "2g"

# Columns exactly as described in the project brief.
RAW_COLUMNS = [
    "age", "job", "marital", "education", "default", "balance", "housing",
    "loan", "contact", "day", "month", "duration", "campaign", "pdays",
    "previous", "poutcome", "y",
]
CATEGORICAL_COLUMNS = [
    "job", "marital", "education", "default", "housing", "loan", "contact",
    "month", "poutcome",
]
NUMERIC_COLUMNS = ["age", "balance", "day", "campaign", "pdays", "previous"]
# ``duration`` is known only after the call (UCI documentation warns it is
# highly correlated with the target).  It is excluded from the deployable
# "pre-call" model and used only in a post-call benchmark.
POST_CALL_NUMERIC = ["duration"]

HIVE_DB = "bankdb"
HIVE_CLIENTS_TABLE = "bank_clients"
HIVE_FULL_TABLE = "bank_full"

BENCH_REPLICATION = 40  # bank-full.csv (45,211 rows) x 40 = 1,808,440 rows


def configure_environment() -> None:
    """Set process-level environment variables needed by Spark on Windows."""
    SPARK_TMP.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    # Unconditional: the launcher must not use the user's temp directory.
    os.environ["TEMP"] = str(SPARK_TMP)
    os.environ["TMP"] = str(SPARK_TMP)
    os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"
    # Make Spark's Python workers use this interpreter (the project venv), not
    # whatever ``python`` resolves to on PATH (on Windows that can be the
    # Microsoft Store alias, which fails with "Python was not found").
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    if (HADOOP_HOME / "bin" / "winutils.exe").exists():
        os.environ["HADOOP_HOME"] = str(HADOOP_HOME)
        bin_dir = str(HADOOP_HOME / "bin")
        if bin_dir.lower() not in os.environ.get("PATH", "").lower():
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")


def build_spark(app_name: str = "financial-forecasting-frontier", master: str | None = None,
                driver_memory: str = DRIVER_MEMORY, shuffle_partitions: int = 8,
                extra_conf: dict[str, str] | None = None):
    """Create a Hive-enabled SparkSession wired to the local warehouse.

    Cluster overrides (optional environment variables, used by the scripts in
    ``hadoop/``): ``FF_MASTER`` (e.g. ``yarn``), ``FF_WAREHOUSE`` (e.g.
    ``hdfs:///warehouse``), ``FF_HIVE_METASTORE_URI`` (e.g.
    ``thrift://hive-metastore:9083``).  When none are set the session uses
    ``local[4]``, the local ``hive_warehouse/`` directory and the embedded
    Derby metastore under ``.runtime/hive_metastore/``. ``extra_conf`` adds or
    overrides single Spark settings (for example the FAIR scheduler).
    """
    configure_environment()
    HIVE_WAREHOUSE.mkdir(parents=True, exist_ok=True)
    HIVE_METASTORE_DIR.mkdir(parents=True, exist_ok=True)

    from pyspark.sql import SparkSession

    master = master or os.environ.get("FF_MASTER", DEFAULT_MASTER)
    warehouse = os.environ.get("FF_WAREHOUSE", HIVE_WAREHOUSE.as_posix())
    metastore_uri = os.environ.get("FF_HIVE_METASTORE_URI")
    local = master.startswith("local")
    builder = (
        SparkSession.builder.master(master)
        .appName(app_name)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.sql.warehouse.dir", warehouse)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.autoBroadcastJoinThreshold", "10m")
        .enableHiveSupport()
    )
    if local:
        metastore_db = (HIVE_METASTORE_DIR / "metastore_db").as_posix()
        builder = (
            builder
            .config("spark.ui.enabled", "false")
            .config("spark.driver.host", "127.0.0.1")
            .config("spark.driver.bindAddress", "127.0.0.1")
            .config("spark.driver.memory", driver_memory)
            .config("spark.hadoop.javax.jdo.option.ConnectionURL",
                    f"jdbc:derby:;databaseName={metastore_db};create=true")
        )
    elif metastore_uri:
        builder = builder.config("spark.hadoop.hive.metastore.uris", metastore_uri)
    for key, value in (extra_conf or {}).items():
        builder = builder.config(key, value)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def sha256(path: Path) -> str:
    """SHA-256 of a file (used to fingerprint the bundled data)."""
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
