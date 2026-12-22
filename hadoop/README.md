# Hadoop and Hive: local MapReduce and cluster scripts

- `mapreduce/` holds the MapReduce jobs. They ran locally. `run_local.py` starts separate mapper processes, sorts by key and starts the reducers, as Hadoop Streaming does.
- `01` to `05` are scripts for a real cluster. They were not executed.

The local run uses the same Hive and Spark code with local storage and an embedded
metastore:

| Layer | Local implementation (executed in this repo) | On a cluster (these scripts) |
|---|---|---|
| Storage | `file://` + Hive-managed Parquet under `hive_warehouse/bankdb.db/` | HDFS: `/data/bank/` raw CSVs, `/warehouse/bankdb.db/` managed tables |
| Metastore | embedded Apache Derby (`jdbc:derby:;databaseName=.runtime/hive_metastore/metastore_db;create=true`) | Hive Metastore service (`thrift://hive-metastore:9083`) backed by PostgreSQL/MySQL |
| Query | HiveQL through Spark's Hive catalog (`spark.sql.catalogImplementation=hive`) | HiveServer2 / Beeline or Spark SQL against the same metastore |
| Batch / ML | `local[4]` PySpark, Spark SQL + Spark MLlib | `yarn` (or Kubernetes) with the same `src/` code |
| Streaming | `readStream` file source, 1-second trigger, memory sink | Kafka source (`readStream.format("kafka")`), Delta/Iceberg or JDBC sink |

I could not run the cluster scripts, because the project ran on a Windows PC
without HDFS, YARN or a running Docker daemon. Every number in the report comes
from the local run.

## Files

| File | Purpose |
|---|---|
| `01_load_to_hdfs.sh` | Uploads the two CSV files to HDFS, creates the Hive database and writes the partitioned Parquet files with Spark |
| `02_hive_ddl.sql` | External Hive tables over the HDFS warehouse + partition registration |
| `03_hiveql_queries.sql` | The HiveQL used in the report (same queries as `src/hive_layer.py`) |
| `04_run_pipeline_cluster.sh` | `spark-submit` on YARN with the remote metastore. Runs the full pipeline and notebook build |
| `05_run_mapreduce_cluster.sh` | Runs the same mappers and reducers with Hadoop Streaming |
| `mapreduce/` | Mapper, reducer and combiner scripts, and the local runner (executed) |

## Typical run

```bash
# on an edge node with HADOOP_CONF_DIR and Hive configured
export HADOOP_CONF_DIR=/etc/hadoop/conf
export FF_MASTER=yarn
export FF_WAREHOUSE=hdfs:///warehouse
export FF_HIVE_METASTORE_URI=thrift://hive-metastore:9083
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk

bash hadoop/01_load_to_hdfs.sh
hive -f hadoop/02_hive_ddl.sql
hive -f hadoop/03_hiveql_queries.sql
bash hadoop/04_run_pipeline_cluster.sh
```

## What changes in the code

Only environment variables change, the source files stay the same:

- `FF_MASTER=yarn` sets `SparkSession.builder.master("yarn")`
- `FF_WAREHOUSE=hdfs:///warehouse` sets `spark.sql.warehouse.dir`
- `FF_HIVE_METASTORE_URI=thrift://…` sets `spark.hadoop.hive.metastore.uris`

`src/config.py` reads them. Without them it uses `local[4]`, the local
`hive_warehouse/` directory and the embedded Derby metastore.

## Streaming on a cluster

The local job reads JSON micro-batches from `streaming/input/`. On a cluster,
replace the file source with Kafka:

```python
raw = (spark.readStream.format("kafka")
       .option("kafka.bootstrap.servers", "kafka:9092")
       .option("subscribe", "card-transactions")
       .option("startingOffsets", "latest")
       .load()
       .select(F.from_json(F.col("value").cast("string"), schema).alias("t"))
       .select("t.*"))
```

The watermark, 5-minute windows, rule scoring and alert schema stay unchanged.
Sinks would be Kafka topic `fraud-alerts` or JDBC/Delta for case management.
