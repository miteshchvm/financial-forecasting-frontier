"""Part 1: Data Analysis and Management using Hadoop and Hive."""
from __future__ import annotations

import sys

from config import DATA_DIR, ROOT, RUNTIME_DIR
from questions import question

sys.path.insert(0, str(ROOT / "hadoop" / "mapreduce"))
from run_local import run_job  # noqa: E402  (path set above)

BANK_CSV = DATA_DIR / "bank.csv"
HADOOP, HIVE = "Hadoop", "Hive"
LOCAL_NOTE = ("The mapper and reducer are ordinary Hadoop Streaming scripts. They were run locally as separate "
              "processes over four input splits, with a sort in between. No HDFS or YARN daemon was running. "
              "hadoop/05_run_mapreduce_cluster.sh submits the same files to a cluster.")


@question(1, "H1", HADOOP, "Create a directory in HDFS and transfer the banking dataset from the local system to the HDFS directory.",
          "On a cluster this is two shell commands: hdfs dfs -mkdir and hdfs dfs -put (hadoop/01_load_to_hdfs.sh). No HDFS "
          "daemon was available here, so the same two operations were run through Hadoop's own FileSystem API, the class "
          "behind those commands, against a local file system. The printed URI shows file:, not hdfs:.")
def ingest_with_hadoop_filesystem(ctx):
    sc = ctx["spark"].sparkContext
    Path = sc._jvm.org.apache.hadoop.fs.Path
    fs = sc._jvm.org.apache.hadoop.fs.FileSystem.getLocal(sc._jsc.hadoopConfiguration())
    target = Path((RUNTIME_DIR / "hdfs_stand_in" / "data" / "bank").as_posix())
    fs.delete(target, True)
    print("file system :", fs.getUri().toString(), "(on a cluster: hdfs://namenode:8020)")
    print("mkdirs      :", fs.mkdirs(target))                              # hdfs dfs -mkdir -p /data/bank
    fs.copyFromLocalFile(Path(BANK_CSV.as_posix()), target)                # hdfs dfs -put bank.csv /data/bank
    for status in fs.listStatus(target):                                   # hdfs dfs -ls /data/bank
        print("listed      :", status.getPath().getName(), status.getLen(), "bytes, replication", status.getReplication())
    print("size matches source:", fs.getFileStatus(Path(target, "bank.csv")).getLen() == BANK_CSV.stat().st_size)


@question(1, "H2", HADOOP, "Write a MapReduce program in Python that calculates the average account balance for each job type.",
          "The mapper emits job, balance and a count of one. The combiner and reducer add sums and counts, and only the final "
          "reducer divides. Averaging partial averages would give a wrong answer. " + LOCAL_NOTE)
def mapreduce_balance_by_job(ctx):
    output, counters = run_job("balance_by_job", BANK_CSV)
    print("counters:", counters)
    print("job\taverage_balance\tclients")
    print(output)


@question(1, "H3", HADOOP, "Write another MapReduce program that counts the number of individuals with and without a housing loan in each education category.",
          "A composite key, education plus housing flag, turns this into a word count. " + LOCAL_NOTE)
def mapreduce_housing_by_education(ctx):
    output, counters = run_job("housing_by_education", BANK_CSV)
    print("counters:", counters)
    print("education|housing\tclients")
    print(output)


@question(1, "H4", HADOOP, "Perform a MapReduce job to determine the number of clients contacted in each month and their subscription status to term deposits ('y' column).",
          "Same pattern with month plus outcome as the key. Each row of bank.csv is one client, so the counts are clients by the "
          "month of their last contact. " + LOCAL_NOTE)
def mapreduce_contacts_by_month(ctx):
    output, counters = run_job("contacts_by_month", BANK_CSV)
    print("counters:", counters)
    print("month|y\tclients")
    print(output)


@question(1, "H5", HADOOP, "Analyze the average duration of contact (in seconds) per campaign outcome ('poutcome').",
          "The averaging reducer from the first job is reused; only the mapper changes. " + LOCAL_NOTE)
def mapreduce_duration_by_poutcome(ctx):
    output, counters = run_job("duration_by_poutcome", BANK_CSV)
    print("counters:", counters)
    print("poutcome\taverage_duration_seconds\tclients")
    print(output)


@question(1, "H6", HADOOP, "Examine the relationship between the age of clients and their balance, and present findings in a summarized form.",
          "The mapper emits the sums that a mean and a Pearson correlation need, once under a ten-year age band and once under "
          "ALL. The correlation is therefore computed in one pass, without collecting raw rows. " + LOCAL_NOTE)
def mapreduce_age_balance(ctx):
    output, counters = run_job("age_balance", BANK_CSV)
    print("counters:", counters)
    print(output)


@question(1, "V1", HIVE, "Create a Hive database named banking_data.",
          "HiveQL run through Spark's Hive catalog with an embedded Derby metastore. The same statements work in Beeline.")
def hive_create_database(ctx):
    spark = ctx["spark"]
    spark.sql("DROP DATABASE IF EXISTS banking_data CASCADE")
    spark.sql("CREATE DATABASE banking_data COMMENT 'Module 7, bank marketing data'")
    spark.sql("SHOW DATABASES").show()


@question(1, "V2", HIVE, "Define and create a Hive table client_info with appropriate data types for the bank.csv dataset.",
          "The file has a header, semicolons and quoted text. OpenCSVSerde parses that but returns every column as a string. So a "
          "raw staging table reads the file as it is, and client_info holds the typed columns. Counts and amounts are INT, "
          "categories are STRING.")
def hive_create_tables(ctx):
    spark = ctx["spark"]
    spark.sql("USE banking_data")
    names = ["age", "job", "marital", "education", "`default`", "balance", "housing", "loan", "contact", "day",
             "month", "duration", "campaign", "pdays", "previous", "poutcome", "y"]
    spark.sql(f"""
        CREATE TABLE client_info_raw ({", ".join(n + " STRING" for n in names)})
        ROW FORMAT SERDE 'org.apache.hadoop.hive.serde2.OpenCSVSerde'
        WITH SERDEPROPERTIES ('separatorChar' = ';', 'quoteChar' = '"')
        STORED AS TEXTFILE""")
    spark.sql("""
        CREATE TABLE client_info (
            age INT, job STRING, marital STRING, education STRING, `default` STRING, balance INT,
            housing STRING, loan STRING, contact STRING, day INT, month STRING, duration INT,
            campaign INT, pdays INT, previous INT, poutcome STRING, y STRING)
        STORED AS PARQUET""")
    spark.sql("DESCRIBE client_info").show(20, truncate=False)


@question(1, "V3", HIVE, "Load the data from the bank.csv file into the client_info table.",
          "LOAD DATA copies the file into the staging table. INSERT ... SELECT drops the header line and casts the numbers. A cast "
          "that fails would produce NULL, so the check counts NULLs after loading.")
def hive_load_data(ctx):
    spark = ctx["spark"]
    spark.sql(f"LOAD DATA LOCAL INPATH '{BANK_CSV.as_posix()}' OVERWRITE INTO TABLE client_info_raw")
    spark.sql("""
        INSERT OVERWRITE TABLE client_info
        SELECT CAST(age AS INT), job, marital, education, `default`, CAST(balance AS INT), housing, loan, contact,
               CAST(day AS INT), month, CAST(duration AS INT), CAST(campaign AS INT), CAST(pdays AS INT),
               CAST(previous AS INT), poutcome, y
        FROM client_info_raw
        WHERE age <> 'age'""")
    spark.sql("""
        SELECT COUNT(*) AS loaded_rows,
               SUM(CASE WHEN age IS NULL OR balance IS NULL OR duration IS NULL OR pdays IS NULL THEN 1 ELSE 0 END) AS failed_casts
        FROM client_info""").show()


@question(1, "V4", HIVE, "Write a HiveQL query to count the total number of clients in the dataset.", "One row is one client.")
def hive_count_clients(ctx):
    ctx["spark"].sql("SELECT COUNT(*) AS total_clients FROM client_info").show()


@question(1, "V5", HIVE, "Display the first 10 rows of the dataset.",
          "LIMIT without ORDER BY returns any ten rows. Here the table is one small file, so they match the top of bank.csv.")
def hive_first_rows(ctx):
    ctx["spark"].sql("SELECT * FROM client_info LIMIT 10").show(10)


@question(1, "V6", HIVE, "Retrieve all records of clients who are married and have a personal loan.",
          "Two equality filters. The full result is saved as married_with_personal_loan.csv; the first ten rows are shown.")
def hive_married_with_loan(ctx):
    rows = ctx["spark"].sql("SELECT * FROM client_info WHERE marital = 'married' AND loan = 'yes'")
    rows.toPandas().to_csv(ctx["out_dir"] / "married_with_personal_loan.csv", index=False)
    print("records:", rows.count())
    rows.show(10)


@question(1, "V7", HIVE, "List the top 10 clients with the highest balance, displaying their job, marital status, and balance.",
          "A global sort with a limit.")
def hive_top_balances(ctx):
    ctx["spark"].sql("SELECT job, marital, balance FROM client_info ORDER BY balance DESC LIMIT 10").show()


@question(1, "V8", HIVE, "Calculate the average age of clients for each job category.", "GROUP BY job.")
def hive_average_age_by_job(ctx):
    ctx["spark"].sql("""
        SELECT job, COUNT(*) AS clients, ROUND(AVG(age), 1) AS average_age
        FROM client_info GROUP BY job ORDER BY average_age DESC""").show()


@question(1, "V9", HIVE, "Find the total number of clients for each education level who have defaulted on credit.",
          "The rate is added next to the count, because the education groups differ in size.")
def hive_defaults_by_education(ctx):
    ctx["spark"].sql("""
        SELECT education, COUNT(*) AS clients,
               SUM(CASE WHEN `default` = 'yes' THEN 1 ELSE 0 END) AS defaulted,
               ROUND(100.0 * AVG(CASE WHEN `default` = 'yes' THEN 1 ELSE 0 END), 2) AS default_pct
        FROM client_info GROUP BY education ORDER BY defaulted DESC""").show()


@question(1, "V10", HIVE, "Identify the top 5 job categories with the highest average balance and the percentage of clients in each of these job categories who have subscribed to a term deposit.",
          "Both measures come from one pass, then the five highest balances are kept.")
def hive_top_jobs(ctx):
    ctx["spark"].sql("""
        SELECT job, COUNT(*) AS clients, ROUND(AVG(balance), 2) AS average_balance,
               ROUND(100.0 * AVG(CASE WHEN y = 'yes' THEN 1 ELSE 0 END), 2) AS subscribed_pct
        FROM client_info GROUP BY job ORDER BY average_balance DESC LIMIT 5""").show()


@question(1, "V11", HIVE, "Determine the month with the highest number of contacts and the success rate of the campaign in that month (percentage of clients who subscribed to a term deposit).",
          "Clients are counted by month of last contact. The campaign column is also summed, because one client can receive several "
          "calls. Both measures are shown so the answer does not depend on the definition.")
def hive_busiest_month(ctx):
    ctx["spark"].sql("""
        SELECT month, COUNT(*) AS clients_contacted, SUM(campaign) AS calls_made,
               ROUND(100.0 * AVG(CASE WHEN y = 'yes' THEN 1 ELSE 0 END), 2) AS success_pct
        FROM client_info GROUP BY month ORDER BY clients_contacted DESC""").show()


@question(1, "V12", HIVE, "Calculate the correlation between age and balance for the clients.", "Hive's built-in CORR gives the Pearson coefficient.")
def hive_correlation(ctx):
    ctx["spark"].sql("SELECT ROUND(CORR(age, balance), 4) AS corr_age_balance FROM client_info").show()


@question(1, "V13", HIVE, "Analyze the year-over-year trend in the number of clients contacted.",
          "bank.csv has no year column and is a random sample, so it cannot answer this. The full file, bank-full.csv, is documented "
          "by its authors as ordered by date from May 2008 to November 2010. The year can be rebuilt from that order: when "
          "the month steps backwards, a new year has begun. That happens exactly twice, which matches the documented period. "
          "The year is therefore inferred, not recorded.")
def hive_year_over_year(ctx):
    from pyspark.sql import functions as F
    from pyspark.sql import Window

    spark = ctx["spark"]
    months = "jan feb mar apr may jun jul aug sep oct nov dec".split()
    full = spark.read.csv(str(DATA_DIR / "bank-full.csv"), sep=";", header=True, inferSchema=True).coalesce(1)
    month_no = F.create_map(*[F.lit(v) for i, m in enumerate(months, 1) for v in (m, i)])[F.col("month")]
    in_file_order = Window.orderBy("line")
    dated = (full.withColumn("line", F.monotonically_increasing_id())
             .withColumn("month_no", month_no)
             .withColumn("new_year", (F.col("month_no") < F.lag("month_no").over(in_file_order)).cast("int"))
             .withColumn("year", 2008 + F.coalesce(F.sum("new_year").over(in_file_order), F.lit(0))))
    dated.createOrReplaceTempView("contacts_dated")
    print("month steps backwards:", dated.agg(F.sum("new_year")).first()[0], "times")
    spark.sql("""
        SELECT year, COUNT(*) AS clients_all_months,
               COUNT(DISTINCT month) AS months_present,
               SUM(CASE WHEN month_no BETWEEN 5 AND 11 THEN 1 ELSE 0 END) AS clients_may_to_nov,
               ROUND(100.0 * AVG(CASE WHEN y = 'yes' THEN 1 ELSE 0 END), 2) AS subscribed_pct
        FROM contacts_dated GROUP BY year ORDER BY year""").show()
    spark.sql("""
        WITH yearly AS (SELECT year, COUNT(*) AS clients FROM contacts_dated WHERE month_no BETWEEN 5 AND 11 GROUP BY year)
        SELECT year, clients AS clients_may_to_nov,
               ROUND(100.0 * (clients / LAG(clients) OVER (ORDER BY year) - 1), 1) AS change_vs_previous_year_pct
        FROM yearly ORDER BY year""").show()


@question(1, "V14", HIVE, "Identify any unusual patterns in the average yearly balance across different education levels.",
          "The mean is compared with the median and with a mean that leaves out the top one percent of balances. A large gap between "
          "them means a few accounts drive the average.")
def hive_balance_anomalies(ctx):
    ctx["spark"].sql("""
        WITH cut AS (SELECT PERCENTILE(balance, 0.99) AS p99 FROM client_info)
        SELECT education, COUNT(*) AS clients, ROUND(AVG(balance), 1) AS mean_balance,
               PERCENTILE(balance, 0.5) AS median_balance,
               ROUND(AVG(CASE WHEN balance <= p99 THEN balance END), 1) AS mean_without_top_1pct,
               ROUND(STDDEV(balance), 1) AS stddev_balance, MAX(balance) AS max_balance,
               ROUND(100.0 * AVG(CASE WHEN balance < 0 THEN 1 ELSE 0 END), 1) AS negative_pct
        FROM client_info CROSS JOIN cut GROUP BY education ORDER BY mean_balance DESC""").show()


@question(1, "V15", HIVE, "Analyze the impact of previous campaign outcomes (poutcome) on the current campaign's success. Calculate the subscription rate (to term deposits) for each poutcome category.",
          "A rate per group. The group size is shown because 'success' is small.")
def hive_poutcome_effect(ctx):
    ctx["spark"].sql("""
        SELECT poutcome, COUNT(*) AS clients, SUM(CASE WHEN y = 'yes' THEN 1 ELSE 0 END) AS subscribed,
               ROUND(100.0 * AVG(CASE WHEN y = 'yes' THEN 1 ELSE 0 END), 2) AS subscribed_pct
        FROM client_info GROUP BY poutcome ORDER BY subscribed_pct DESC""").show()


@question(1, "V16", HIVE, "Compare the average contact duration for clients who subscribed and who did not subscribe to a term deposit.",
          "Mean and median, because call length is right-skewed.")
def hive_duration_by_outcome(ctx):
    ctx["spark"].sql("""
        SELECT y AS subscribed, COUNT(*) AS clients, ROUND(AVG(duration), 1) AS mean_seconds,
               PERCENTILE(duration, 0.5) AS median_seconds
        FROM client_info GROUP BY y ORDER BY y""").show()
