-- =============================================================================
-- Hive DDL for the cluster deployment (HDFS-backed external tables)
-- Not executed in the local Windows run; the local run creates the same logical
-- tables as Hive-managed tables in hive_warehouse/bankdb.db/ via Spark.
--
-- Prerequisite: run hadoop/01_load_to_hdfs.sh (which partition-writes Parquet
-- to hdfs:///warehouse/bankdb.db/bank_clients/month=<m>/ and bank_full/...).
-- =============================================================================

CREATE DATABASE IF NOT EXISTS bankdb
COMMENT 'Module 7 - Financial Forecasting Frontier: Distributed ML'
LOCATION 'hdfs:///warehouse/bankdb.db';

USE bankdb;

-- ---------------------------------------------------------------------------
-- bank_clients: the brief dataset (bank.csv, 4,521 rows), partitioned by the
-- last-contact month (12 partitions). Stored as Parquet for columnar scans.
-- ---------------------------------------------------------------------------
DROP TABLE IF EXISTS bank_clients;

CREATE EXTERNAL TABLE bank_clients (
  age       INT,
  job       STRING,
  marital   STRING,
  education STRING,
  `default` STRING,
  balance   INT,
  housing   STRING,
  loan      STRING,
  contact   STRING,
  day       INT,
  duration  INT,
  campaign  INT,
  pdays     INT,
  previous  INT,
  poutcome  STRING,
  y         STRING
)
PARTITIONED BY (month STRING)
STORED AS PARQUET
LOCATION 'hdfs:///warehouse/bankdb.db/bank_clients'
TBLPROPERTIES ('parquet.compression'='SNAPPY');

-- Register the 12 month partitions (Hive partition pruning needs metadata).
ALTER TABLE bank_clients ADD IF NOT EXISTS PARTITION (month='jan') LOCATION 'hdfs:///warehouse/bankdb.db/bank_clients/month=jan';
ALTER TABLE bank_clients ADD IF NOT EXISTS PARTITION (month='feb') LOCATION 'hdfs:///warehouse/bankdb.db/bank_clients/month=feb';
ALTER TABLE bank_clients ADD IF NOT EXISTS PARTITION (month='mar') LOCATION 'hdfs:///warehouse/bankdb.db/bank_clients/month=mar';
ALTER TABLE bank_clients ADD IF NOT EXISTS PARTITION (month='apr') LOCATION 'hdfs:///warehouse/bankdb.db/bank_clients/month=apr';
ALTER TABLE bank_clients ADD IF NOT EXISTS PARTITION (month='may') LOCATION 'hdfs:///warehouse/bankdb.db/bank_clients/month=may';
ALTER TABLE bank_clients ADD IF NOT EXISTS PARTITION (month='jun') LOCATION 'hdfs:///warehouse/bankdb.db/bank_clients/month=jun';
ALTER TABLE bank_clients ADD IF NOT EXISTS PARTITION (month='jul') LOCATION 'hdfs:///warehouse/bankdb.db/bank_clients/month=jul';
ALTER TABLE bank_clients ADD IF NOT EXISTS PARTITION (month='aug') LOCATION 'hdfs:///warehouse/bankdb.db/bank_clients/month=aug';
ALTER TABLE bank_clients ADD IF NOT EXISTS PARTITION (month='sep') LOCATION 'hdfs:///warehouse/bankdb.db/bank_clients/month=sep';
ALTER TABLE bank_clients ADD IF NOT EXISTS PARTITION (month='oct') LOCATION 'hdfs:///warehouse/bankdb.db/bank_clients/month=oct';
ALTER TABLE bank_clients ADD IF NOT EXISTS PARTITION (month='nov') LOCATION 'hdfs:///warehouse/bankdb.db/bank_clients/month=nov';
ALTER TABLE bank_clients ADD IF NOT EXISTS PARTITION (month='dec') LOCATION 'hdfs:///warehouse/bankdb.db/bank_clients/month=dec';

-- ---------------------------------------------------------------------------
-- bank_full: 45,211 rows, used only for the data-parallelism benchmark.
-- ---------------------------------------------------------------------------
DROP TABLE IF EXISTS bank_full;

CREATE EXTERNAL TABLE bank_full (
  age       INT,
  job       STRING,
  marital   STRING,
  education STRING,
  `default` STRING,
  balance   INT,
  housing   STRING,
  loan      STRING,
  contact   STRING,
  day       INT,
  duration  INT,
  campaign  INT,
  pdays     INT,
  previous  INT,
  poutcome  STRING,
  y         STRING
)
PARTITIONED BY (month STRING)
STORED AS PARQUET
LOCATION 'hdfs:///warehouse/bankdb.db/bank_full'
TBLPROPERTIES ('parquet.compression'='SNAPPY');

ALTER TABLE bank_full ADD IF NOT EXISTS PARTITION (month='jan') LOCATION 'hdfs:///warehouse/bankdb.db/bank_full/month=jan';
ALTER TABLE bank_full ADD IF NOT EXISTS PARTITION (month='feb') LOCATION 'hdfs:///warehouse/bankdb.db/bank_full/month=feb';
ALTER TABLE bank_full ADD IF NOT EXISTS PARTITION (month='mar') LOCATION 'hdfs:///warehouse/bankdb.db/bank_full/month=mar';
ALTER TABLE bank_full ADD IF NOT EXISTS PARTITION (month='apr') LOCATION 'hdfs:///warehouse/bankdb.db/bank_full/month=apr';
ALTER TABLE bank_full ADD IF NOT EXISTS PARTITION (month='may') LOCATION 'hdfs:///warehouse/bankdb.db/bank_full/month=may';
ALTER TABLE bank_full ADD IF NOT EXISTS PARTITION (month='jun') LOCATION 'hdfs:///warehouse/bankdb.db/bank_full/month=jun';
ALTER TABLE bank_full ADD IF NOT EXISTS PARTITION (month='jul') LOCATION 'hdfs:///warehouse/bankdb.db/bank_full/month=jul';
ALTER TABLE bank_full ADD IF NOT EXISTS PARTITION (month='aug') LOCATION 'hdfs:///warehouse/bankdb.db/bank_full/month=aug';
ALTER TABLE bank_full ADD IF NOT EXISTS PARTITION (month='sep') LOCATION 'hdfs:///warehouse/bankdb.db/bank_full/month=sep';
ALTER TABLE bank_full ADD IF NOT EXISTS PARTITION (month='oct') LOCATION 'hdfs:///warehouse/bankdb.db/bank_full/month=oct';
ALTER TABLE bank_full ADD IF NOT EXISTS PARTITION (month='nov') LOCATION 'hdfs:///warehouse/bankdb.db/bank_full/month=nov';
ALTER TABLE bank_full ADD IF NOT EXISTS PARTITION (month='dec') LOCATION 'hdfs:///warehouse/bankdb.db/bank_full/month=dec';
