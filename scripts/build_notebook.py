"""Build and execute ``notebooks/Financial_Forecasting_Frontier_Distributed_ML.ipynb``.

The notebook is the executable narrative of the project: it calls the same
``src/`` functions as ``scripts/run_pipeline.py`` and displays every table and
figure inline.  Running this script rebuilds the notebook from scratch,
executes it, and stops with an error if any cell fails.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import nbformat as nbf  # noqa: E402

NOTEBOOK_PATH = ROOT / "notebooks" / "Financial_Forecasting_Frontier_Distributed_ML.ipynb"
KERNEL_NAME = "python3"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(text: str):
    return nbf.v4.new_code_cell(text.strip("\n"))


def build_cells():
    cells = []

    # ---------------------------------------------------------------- title
    cells.append(md(r"""
# Financial Forecasting Frontier: Distributed ML

MS in Computer Science: Machine Learning & AI Engineering, AlmaBetter · Module 7: Distributed Machine Learning · Project ID 96

Author: Mitesh Chavan · Date: December 2026 · Repository: https://github.com/miteshchvm/financial-forecasting-frontier  
Presentation video: link to be added

---

## What this notebook does

This notebook works through the five parts of the project brief on the UCI Bank Marketing data (Moro et al., 2011/2014). The data describes the phone campaigns of a Portuguese bank, and the task is to predict whether a client subscribes to a term deposit.

| Objective in the brief | What I do here |
|---|---|
| 1. Data analysis and management with Hadoop and Hive | Hive-managed Parquet tables (`bankdb.bank_clients`, `bankdb.bank_full`) with 12 month partitions, HiveQL queries and partition pruning, on local `file://` storage with an embedded Hive metastore. The MapReduce jobs are in `hadoop/mapreduce/` and run as local processes. The HDFS and Hive cluster scripts in `hadoop/` have not been executed |
| 2. EDA with Spark | Spark SQL and DataFrame aggregations, chi-square tests, 12 figures |
| 3. Predictive modelling with Spark ML | Logistic regression, random forest and gradient-boosted trees in Spark ML pipelines. Stratified 60/20/20 split. Model and threshold chosen on the validation set. The 904 test clients were not used for any choice |
| 4. Real-time transaction analysis | A Structured Streaming job on a simulated transaction feed: file source, 10-minute watermark, 5-minute windows, rules, memory sink, comparison with batch mode |
| 5. Data parallelism | A benchmark with different numbers of partitions on 1.81M rows (copies of `bank-full.csv`), `local[4]` against `local[1]`, 7 repeats |

The 67 questions and steps of the five question documents are answered one by one in `reports/parts/`, with the code in `src/questions/`. This notebook is the main analysis.

**Two limits to know first.** The dataset has no transactions, so the real-time stream is simulated from real client profiles. The selected model is a pre-call model: it does not use `duration`, because the length of a call is only known after the call. Models with `duration` appear only to show how much the leakage would inflate the result.
"""))

    cells.append(md(r"""
## Contents

1. [Setup: Spark + Hive environment](#1-setup-spark--hive-environment)
2. [Data and the Hive warehouse](#2-data-and-the-hive-warehouse)
3. [Exploratory analysis with Spark](#3-exploratory-analysis-with-spark)
4. [Predictive modelling with Spark ML](#4-predictive-modelling-with-spark-ml)
5. [Real-time transaction analysis with Structured Streaming](#5-real-time-transaction-analysis-with-structured-streaming)
6. [Data parallelism and efficiency](#6-data-parallelism-and-efficiency)
7. [Conclusions, limitations and reproducibility](#7-conclusions-limitations-and-reproducibility)
"""))

    # ---------------------------------------------------------------- setup
    cells.append(md(r"""
## 1. Setup: Spark + Hive environment

I use PySpark 4.3.0 on one machine (`local[4]`) with Hive support switched on. The metastore is an embedded Apache Derby database, and the warehouse is a folder on the local disk. `src/config.py` also handles two details of Windows. It sets `TEMP`, so that Spark's launcher can write its command file, and it points `HADOOP_HOME` to the folder with `winutils.exe`, which Hadoop needs on Windows for Hive.

On a real cluster, three settings change: the `master` (`yarn` or `k8s://…`), the warehouse URI (`hdfs://…`) and the metastore URI. The scripts for that case are in `hadoop/`.
"""))

    cells.append(code(r"""
import os, sys, json, time
from pathlib import Path

ROOT = Path.cwd()
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 90)

from config import (
    build_spark, DATA_DIR, FIG_DIR, MODEL_DIR, ARTIFACT_DIR, STREAMING_OUTPUT_DIR,
    HIVE_WAREHOUSE, AUTHOR, DATE, GITHUB_URL, SEED,
)

t0 = time.time()
spark = build_spark("financial-forecasting-frontier-notebook")
print(f"Spark {spark.version} | master = {spark.sparkContext.master} | default parallelism = {spark.sparkContext.defaultParallelism}")
print("Hive catalog implementation:", spark.conf.get("spark.sql.catalogImplementation"))
print("Hive warehouse:", spark.conf.get("spark.sql.warehouse.dir"))
print("Spark UI:", spark.conf.get("spark.ui.enabled"), "(disabled for headless execution)")
"""))

    # ---------------------------------------------------------------- data + hive
    cells.append(md(r"""
## 2. Data and the Hive warehouse

### 2.1 Dataset

The brief describes `bank.csv` with 17 columns (`age` to `y`) from the phone campaigns of a Portuguese bank between May 2008 and November 2010. The file is a 10% random sample of `bank-full.csv` from the UCI Machine Learning Repository (Moro, Laureano & Cortez, 2011, DOI 10.24432/C5K306, CC BY 4.0). Both files are in `data/` with the original `bank-names.txt`. The source and the citation are in `data/README.md`.

I use `bank.csv` (4,521 rows) for the exploration, the main Hive queries and the models, as the brief asks. `bank-full.csv` (45,211 rows, same 17 columns) is loaded into a second Hive table and serves as the workload for the benchmark. The question documents also use it to compare the years. I never evaluate a model on it, because it contains the rows of `bank.csv`.
"""))

    cells.append(code(r"""
from hive_layer import load_raw

clients, full = load_raw(spark)
print(f"bank.csv:      {clients.count():,} rows × {len(clients.columns)} columns")
print(f"bank-full.csv: {full.count():,} rows × {len(full.columns)} columns")
clients.printSchema()
clients.show(5, truncate=False)
"""))

    cells.append(md(r"""
### 2.2 Data quality

Spark checks missing values, duplicate rows, the target, special codes and impossible values. There are no missing values and no duplicate rows. The target is imbalanced (11.52% yes). `pdays = -1` means "never contacted before" and appears for 81.95% of the clients. It is a code and not a number of days, so I add the feature `was_contacted_before` and keep the raw `pdays`. `duration` is the length of the call in seconds and is known only after the call.
"""))

    cells.append(code(r"""
import pyspark.sql.functions as F

quality = clients.select([
    F.sum(F.col(c).isNull().cast("int")).alias(c) for c in clients.columns
]).collect()[0].asDict()
n = clients.count()
target = {r["y"]: r["count"] for r in clients.groupBy("y").count().collect()}
facts = {
    "rows": n,
    "columns": len(clients.columns),
    "missing_values_total": int(sum(quality.values())),
    "duplicate_rows": n - clients.dropDuplicates(clients.columns).count(),
    "target_counts": target,
    "positive_rate": round(target["yes"] / n, 4),
    "negative_balance_rows": clients.filter(F.col("balance") < 0).count(),
    "pdays_minus1_share": round(clients.filter(F.col("pdays") == -1).count() / n, 4),
    "duration_min_max": [clients.agg(F.min("duration")).collect()[0][0], clients.agg(F.max("duration")).collect()[0][0]],
    "age_min_max": [clients.agg(F.min("age")).collect()[0][0], clients.agg(F.max("age")).collect()[0][0]],
    "balance_min_max": [clients.agg(F.min("balance")).collect()[0][0], clients.agg(F.max("balance")).collect()[0][0]],
}
print(json.dumps(facts, indent=2))
"""))

    cells.append(md(r"""
### 2.3 Hive-managed tables

`build_hive_warehouse` creates the database `bankdb` with two managed Hive tables. Both are stored as Parquet under `hive_warehouse/bankdb.db/` and have one partition per contact month (12 each). `SHOW TABLES`, `SHOW PARTITIONS`, `DESCRIBE FORMATTED` and the HiveQL queries all go through the Hive catalog. For a cluster, `hadoop/02_hive_ddl.sql` defines external tables over HDFS.
"""))

    cells.append(code(r"""
from hive_layer import build_hive_warehouse, run_hive_queries

hive_meta = build_hive_warehouse(spark, clients, full)
print("Hive tables:", hive_meta["tables"])
print("Partitions (bank_clients):", hive_meta["partition_count"])
print(hive_meta["partitions"][:6], "...")

hive_results, hive_evidence = run_hive_queries(spark)
print("\nWarehouse files:")
for p in sorted((HIVE_WAREHOUSE / "bankdb.db").glob("*")):
    print(" -", p.relative_to(HIVE_WAREHOUSE), "(dir)" if p.is_dir() else "")
"""))

    cells.append(md(r"""
### 2.4 HiveQL results and partition pruning

The queries calculate a summary by target, the subscription rate by job, by month and by contact channel and previous outcome, the best combinations of job and education, and a check of the larger `bank_full` table. The plan of the query with `WHERE month = 'may'` contains `PartitionFilters`, and the plan of the full scan does not. Only one partition is read, with 1,398 of the 4,521 rows.
"""))

    cells.append(code(r"""
pp = hive_evidence["partition_pruning"]
print("Partition pruning evidence")
print("  query:", pp["query"])
print("  rows returned:", pp["rows_returned"], "of", pp["total_rows"], f"({pp['share_of_rows']:.1%})")
print("  PartitionFilters in filtered plan:", pp["explain_where_may_contains_partition_filters"])
print("  PartitionFilters in full-scan plan:", pp["explain_full_scan_contains_partition_filters"])
print("\nEXPLAIN excerpt (filtered):")
print("\n".join(line for line in pp["explain_where_may_plan_excerpt"].splitlines() if "PartitionFilters" in line or "bank_clients" in line)[:700])

print("\nHiveQL: target summary")
display(hive_results["hive_q1_target"])
print("HiveQL: top job × education segments (n ≥ 50)")
display(hive_results["hive_q5_top_segments"])
print("HiveQL: contact × prior outcome")
display(hive_results["hive_q4_rate_by_contact_poutcome"].head(8))
"""))

    # ---------------------------------------------------------------- EDA
    cells.append(md(r"""
## 3. Exploratory analysis with Spark

### 3.1 Questions and short answers

All numbers in this section come from Spark aggregations (`groupBy`, `agg`, `stat.corr`) on the 4,521 rows. The charts answer five questions:

1. How imbalanced is the target? There are 521 subscribers (11.52%). A rule that always says "no" is right in 88.5% of the cases and finds nobody.
2. Which groups subscribe more often? Retired clients (23.5%) and students (22.6%) are at the top and blue-collar clients (7.3%) at the bottom. The strongest signal is a success in the previous campaign (64.3%).
3. Which months have a high rate? May has 31% of all clients but a rate of only 6.7%. October (46%), December (45%) and March (43%) have high rates but very few clients, so these rates are uncertain. The month also partly stands in for the year. In `bank-full.csv` the rate for May was 3.2% in 2008, 9.6% in 2009 and 57.3% in 2010 (`reports/parts/Part_1_Hadoop_and_Hive.docx`).
4. Is there leakage? The median call is 2.6 times longer for subscribers (442 s against 167 s, r = 0.40). This is only known after the call, so it cannot be an input to a model that decides whom to call.
5. Which columns are related to the target? Chi-square tests show no link for `default` (p = 1.0). `poutcome`, `month` and `contact` have the strongest links by Cramér's V.

SciPy runs the chi-square test on contingency tables that Spark builds.
"""))

    cells.append(code(r"""
from eda import run_eda

eda_agg, n_eda_figures = run_eda(spark, clients, hive_results)
print(f"EDA produced {n_eda_figures} figures in {FIG_DIR}")
print("\nBase rate:", eda_agg["facts"]["base_rate"], "| rows:", eda_agg["facts"]["rows"])
"""))

    cells.append(md(r"""
### 3.2 Segment tables

The tables add some detail to the charts. After a previous success 64.3% of 129 clients subscribed. With an unknown contact channel it was 4.6% of 1,324 clients. Clients without a housing loan subscribe more often (15.3%) than clients with one (8.6%). The rate is 13.8% for clients who were contacted once in this campaign and 7.2% for those with six or more contacts.
"""))

    cells.append(code(r"""
print("Subscription rate by job")
display(eda_agg["rates"]["job"])
print("Subscription rate by prior campaign outcome")
display(eda_agg["rates"]["poutcome"])
print("Subscription rate by contact channel")
display(eda_agg["rates"]["contact"])
"""))

    cells.append(code(r"""
print("Association tests (chi-square on Spark contingency tables)")
display(eda_agg["chi"])
print("Numeric summaries by target (median = p50)")
display(eda_agg["num_by_target"]["duration"])
display(eda_agg["num_by_target"]["balance"])
"""))

    cells.append(md(r"""
### 3.3 What this means for the model

- Accuracy is a poor measure for this target. I use AUC and PR-AUC and tune the decision threshold on the validation set.
- `poutcome`, `contact`, `month`, `housing` and `job` are related to the target. They are one-hot encoded in the pipeline.
- `default` has no link with the target (p = 1.0, only 76 positive rows). I keep it for completeness.
- `duration` is only known after the call. The selected model does not use it, and I measure its effect separately.
- `pdays = -1` is a code. I add `was_contacted_before` and keep the raw `pdays`.
- The balance is skewed and can be negative, so I add a signed log transform (`balance_log`).
"""))

    # ---------------------------------------------------------------- MODELLING
    cells.append(md(r"""
## 4. Predictive modelling with Spark ML

### 4.1 Target, features and validation

The target is 1 for `y = yes` (the client subscribed) and 0 otherwise. The brief also mentions loan default. The column `default` has only 76 positive rows, too few for a usable model, and it records an existing credit status and not a later default.

The features of the pre-call model are:

- numeric: `age`, `balance`, `day`, `campaign`, `pdays`, `previous`, and the derived `balance_log` and `was_contacted_before`
- categorical (one-hot): `job`, `marital`, `education`, `default`, `housing`, `loan`, `contact`, `month`, `poutcome`
- not used: `duration`, because it is measured during the call

`day`, `month` and `campaign` are known when a call is planned or the campaign is running. The model therefore fits the ordering of calls within a campaign. A forecast before the campaign starts would have to drop them too, which is a limitation.

**Split.** Stratified 60/20/20 with a fixed seed: 2,713 clients for training, 904 for validation and 904 for testing, each with 11.5% subscribers. The model and the threshold are chosen on the validation set. The comparison table also shows the test scores of every candidate, but they were not used for any choice.

**Models.** Logistic regression with several strengths of L2 regularisation, random forests (200 or 300 trees, depth 6 to 12) and gradient-boosted trees (50 or 100 iterations, depth 4). One version of each family uses class weights (`w_pos = 4.33`, `w_neg = 0.565`). A logistic regression in scikit-learn on the same split checks that the Spark pipeline gives similar results.

**Selection rule.** The pre-call model with the highest validation PR-AUC is selected, because the positive class is rare. Validation AUC and then F1 would break a tie. The threshold is the one with the highest F1 on the validation set.
"""))

    cells.append(code(r"""
from modeling import build_splits, run_modeling

train, val, test, split_summary = build_splits(clients)
display(split_summary)
"""))

    cells.append(code(r"""
model_out = run_modeling(spark, train, val, test)
best_name = model_out["best_name"]
best_th = model_out["best_threshold"]
print(f"SELECTED: {best_name} | threshold = {best_th:.2f}")
"""))

    cells.append(md(r"""
### 4.2 Model comparison

The table lists the validation scores, the test scores and the confusion matrix of every candidate.

- The random forest with 300 trees and depth 10 has the highest validation PR-AUC (0.403) and is selected. On the test set it has an AUC of 0.774, a PR-AUC of 0.379, an accuracy of 87.0%, a precision of 43.5%, a recall of 45.2% and an F1 of 0.443 at the threshold 0.19.
- At the default threshold of 0.5 the same model has an accuracy of 89.3% but finds only 14.4% of the subscribers.
- Gradient boosting has the best PR-AUC of the pre-call models on the test set (0.429) but a lower one on the validation set (0.361). The rule uses the validation set, so the random forest stays selected. The 95% bootstrap interval of the difference on the test set is −0.003 to +0.096. The two are close, and gradient boosting may well be the better model.
- Class weights made the tree models worse. The validation PR-AUC fell from 0.384 to 0.333 for the random forest and from 0.361 to 0.285 for gradient boosting. Tuning the threshold of an unweighted model worked better.
- The models with `duration` reach an AUC of about 0.90. This is leakage, and they cannot be used before a call.
- The logistic regression in scikit-learn has a test AUC of 0.752, and the Spark model with reg=0.05 has 0.753. The Spark pipeline behaves as expected.
"""))

    cells.append(code(r"""
comp = model_out["comparison"]
show_cols = ["model", "deployable", "val_auc", "val_pr_auc", "val_threshold", "val_f1",
             "test_auc", "test_pr_auc", "test_accuracy", "test_precision", "test_recall", "test_f1"]
display(comp[show_cols].round(3))
"""))

    cells.append(code(r"""
print("Selected model: test confusion matrix and threshold view")
meta = model_out["metadata"]
print(json.dumps({"model": meta["model"], "threshold": meta["threshold"],
                  "validation": meta["metrics"]["validation"],
                  "test": meta["metrics"]["test"],
                  "test_at_default_0.5": meta["metrics"]["test_at_default_0.5"]}, indent=2))
print("\nLift by decile (test set)")
display(model_out["lift"].round(3))
"""))

    cells.append(md(r"""
### 4.3 What the ranking is worth

The 10% of test clients with the highest scores (91 clients) contain 40 of the 104 subscribers. **That is 38.5% of all subscribers and a lift of 3.82** over the average rate of 11.5%. The top 20% contain 54.8% (lift 2.74) and the top 40% contain 76.0%. A team that calls only the top 20% of this list would reach more than half of the subscribers. The score only sets the order of the calls. At a precision of 43.5%, most of the marked clients still say no.
"""))

    cells.append(code(r"""
display(model_out["feature_importance"]["feature_importance"].head(12).round(3))
print("\nFeature importance table saved to models/feature_importance.csv")
print("Model saved to:", MODEL_DIR / "best_model")
"""))

    cells.append(md(r"""
### 4.4 Which features matter

In the logistic regression, a previous success (+1.80), March (+1.22), October (+1.09) and a cellular contact (+0.32) raise the odds. An unknown contact channel (−0.38), a previous failure (−0.32), more calls in the campaign (−0.09) and a housing loan (−0.09) lower them. The random forest spreads its importance over previous success (0.104), `age` (0.097), `day` (0.078), `balance` (0.077) and `balance_log` (0.061).

`day` and `month` show when the bank chose to call. They do not tell the bank when it should call. The model does not know the year, and `month` carries part of its effect. In real use, the model would have to be retrained on recent data and monitored.
"""))

    # ---------------------------------------------------------------- STREAMING
    cells.append(md(r"""
## 5. Real-time transaction analysis with Structured Streaming

### 5.1 The simulation

`bank.csv` contains campaign records and no transactions. For the streaming part I simulate 30 minutes of card transactions (30 Nov 2026, 09:00–09:30 UTC) for 300 real client profiles (age, job, education, balance band). The feed has 1,985 transactions in 15 JSON files. In 30 customer windows I planted an anomaly of one of three types:

| Planted pattern | How it looks | Windows |
|---|---|---:|
| High value | a purchase of €2,800–6,500, online or electronics | 10 |
| Velocity | 4 payments of €520–880 within about 3 minutes | 10 |
| Account takeover | 3 payments abroad from a new device (risk 0.80–0.98), one of €1,600–2,900 | 10 |

I also planted normal cases that look suspicious: foreign-travel purchases of €900–1,400 to test the location rule, and small bursts of 4 transactions to test the velocity rule. The JSON files are in `streaming/input/`, and the list of planted anomalies is `streaming/output/ground_truth_windows.csv`. The anomalies are synthetic, and I knew them when I set the rules. The detection results below therefore check the pipeline and do not estimate how well it would find real fraud.
"""))

    cells.append(code(r"""
from streaming import build_customers, simulate_transactions, run_streaming, batch_parity_check, RULES
from streaming_figures import streaming_figures

customers = build_customers(clients)
batches, txns, gt = simulate_transactions(customers)
print(f"Customers: {len(customers)} | Transactions: {len(txns):,} | Micro-batch files: {len(batches)} | Injected anomaly windows: {len(gt)}")
print("Batch sizes:", [len(r) for _, r in batches])
print("First transaction:", json.dumps(txns[0], indent=2))
print("Rules:", json.dumps(RULES, indent=2))
"""))

    cells.append(md(r"""
### 5.2 The streaming job

`run_streaming` starts two queries before any file is visible. Then the 15 files arrive in `streaming/input/`, one every 0.8 seconds.

1. The first query raises the alerts. It reads the JSON files with `readStream` (`maxFilesPerTrigger=2`), parses the event time, sets a watermark of 10 minutes (`withWatermark`), groups by customer and 5-minute window and applies the rules. The result goes to a memory sink (`customer_window_alerts`) in complete output mode, with a trigger every second and a checkpoint under `.runtime/checkpoints/`.
2. The second query uses the same source, windows and watermark and shows the activity per channel (`channel_activity`).

Structured Streaming does not allow `countDistinct` on a stream. The location rule therefore counts domestic (`PT`) and foreign transactions separately, which is exact.

The rules are:

- high value: one payment of at least €1,500
- velocity: at least 4 transactions with a total of at least €1,500
- rapid drain: a total of at least €2,500
- takeover risk: device risk of at least 0.80 and a total of at least €300
- location: domestic and foreign payments with a total of at least €800

Each alert gets the list of matching rules and a `risk_score` between 0 and 1 to order the queue.
"""))

    cells.append(code(r"""
stream_summary, alerts, channels, gtp = run_streaming(spark, batches, gt, write_interval_s=0.8)
parity = batch_parity_check(spark, batches, gt, alerts)
stream_summary["parity"] = parity
with open(STREAMING_OUTPUT_DIR / "streaming_summary.json", "w", encoding="utf-8") as fh:
    json.dump(stream_summary, fh, indent=2, default=str)
stream_figs = streaming_figures(alerts, channels, gtp, stream_summary)

print("Streaming summary")
print(json.dumps({k: stream_summary[k] for k in [
    "transactions", "files", "batches", "input_rows_processed", "total_batch_seconds",
    "alert_windows", "ground_truth_windows", "tp", "fp", "fn",
    "precision", "recall", "f1", "detection_rate_by_type", "wall_clock_seconds"]}, indent=2))
print("\nBatch parity check:", json.dumps(parity, indent=2))
"""))

    cells.append(code(r"""
print("Alert queue (top 10 by risk score)")
display(alerts.sort_values("risk_score", ascending=False).head(10)[
    ["window_start", "customer_id", "txn_count", "window_amount", "max_amount", "risk_score", "alert_reasons"]
].round(2))
print("\nChannel activity (first 10 rows)")
display(channels.sort_values(["window_start", "channel"]).head(10))
print("\nMicro-batch stats")
display(pd.read_csv(STREAMING_OUTPUT_DIR / "micro_batch_stats.csv"))
"""))

    cells.append(md(r"""
### 5.3 What the stream showed

- All 1,985 rows were read in 9 micro-batches.
- The job raised 35 alerts: all 30 planted anomalies (10 of each type) and 5 false positives. No anomaly was missed. This gives a precision of 0.857, a recall of 1.000 and an F1 of 0.923 per window.
- The 5 false positives are planted travel cases, a normal foreign purchase next to a domestic one with a total above €800. A list of announced trips could suppress them.
- The same rules in batch mode over the same files give the same 35 windows, so the streaming logic and the batch logic agree.
- The rules fit synthetic patterns. For real use, the thresholds would have to come from labelled fraud cases, and velocity should also be checked over several days.
"""))

    # ---------------------------------------------------------------- BENCHMARK
    cells.append(md(r"""
## 6. Data parallelism and efficiency

### 6.1 Benchmark design

For this test 4,521 rows are too few. I copy the 45,211 rows of `bank-full.csv` 40 times into a Parquet table with 1,808,440 rows, which is used only here and never for modelling. The timed query groups by job, education, marital status, month, previous outcome and contact channel, calculates counts, sums, averages, standard deviations and distinct counts, then filters, sorts and collects the result.

I vary the number of input partitions with `repartition(n)` for n = 1, 2, 4, 8 and 16 and run the same code on `local[4]` and `local[1]`, which separates the effect of cores from that of partitions. Each setting gets a warm-up run and 7 timed runs, interleaved with the other settings, and I report the median. Spark's adaptive query execution (AQE) is off, so that it does not merge partitions. The timings come from a Windows PC that was also running other programs, with Spark limited to four cores. They will differ on another machine.
"""))

    cells.append(code(r"""
from benchmark import run_benchmark

spark, bench_df, bench_summary = run_benchmark(spark, full)
print("Benchmark: 1.81M rows, 7 interleaved repeats, AQE off")
display(bench_df[["master", "parallel_cores", "partitions", "median_seconds", "min_seconds", "max_seconds",
                  "speedup_vs_1_partition", "rows_per_second"]])
print(json.dumps({k: bench_summary[k] for k in [
    "total_rows", "local4_median_seconds", "local4_speedup", "local1_median_seconds", "local1_speedup",
    "speedup_1_to_4_partitions_local4", "slowdown_16_vs_4_partitions_local4",
    "speedup_local4_vs_local1_at_4_partitions", "speedup_local4_vs_local1_at_8_partitions", "caveat"]}, indent=2))
"""))

    cells.append(md(r"""
### 6.2 Reading the benchmark

- On 4 cores, going from 1 to 4 partitions shortens the run time (the speed-up is shown above). With 8 partitions the job is slower again, and with 16 even more so, because scheduling and shuffling the extra tasks costs time and no core is free to run them.
- On one core, more partitions only add work. Parallelism helps when each task has its own core and the data is large enough to pay for the overhead.
- For another machine I would start near the number of cores and measure. Four partitions were best here, and the usual Spark guide is two to three tasks per core. To reduce the number of partitions without a shuffle, `coalesce` is the better choice than `repartition`.
- Partition pruning in Hive (Section 2.4) saves time in another way. `WHERE month = 'may'` reads one of the 12 partitions, 1,398 of the 4,521 rows (31%).
"""))

    # ---------------------------------------------------------------- conclusions
    cells.append(md(r"""
## 7. Conclusions, limitations and reproducibility

### What I built

The notebook covers Hive tables with partitions, the exploratory analysis in Spark, Spark ML pipelines with selection on a validation set, a streaming job with time windows and alerts, and a benchmark of partitions and cores.

### Main results

| Question | Answer |
|---|---|
| Can Spark ML predict a subscription before the call? | Moderately well. The random forest (300 trees, depth 10) has a test AUC of 0.774, a PR-AUC of 0.379 and an F1 of 0.443 at the threshold 0.19. The top 10% have a lift of 3.82. |
| How much does the call duration inflate the result? | The AUC rises from 0.761 to 0.897 for logistic regression and from 0.766 to 0.896 for gradient boosting. These models cannot be used before a call. |
| Does the streaming job work? | It read 1,985 rows in 9 micro-batches, raised 35 alerts, found 30 of 30 planted anomalies and gave 5 false positives. Batch mode gives the same alerts. |
| Do more partitions help? | Up to the number of cores. On 4 cores, 16 partitions were slower than 4. |

### Limitations

- The data is small: 4,521 rows with 521 subscribers, and a test set of 904 rows with 104. The 95% bootstrap interval of the test AUC is 0.721 to 0.823. The random forest and gradient boosting are close.
- "Financial forecasting" means predicting the behaviour of clients for a campaign. The project does not predict share prices or trading signals.
- The transactions and the anomalies in them are synthetic. The detection results check the pipeline and do not measure real fraud detection.
- Hive ran locally with `file://` storage and an embedded Derby metastore. No HDFS or YARN daemon ran, and the cluster scripts in `hadoop/` were not executed.
- `day`, `month` and `campaign` are only known once a call is planned. The model orders calls within a campaign.
- The lift comes from one random split and shows no cause. A real campaign needs a random control group, the cost of a call and the margin of a deposit to choose the threshold.
- The stream covers one 30-minute window without late events. Late data is tested separately in Part 4 (`reports/parts/`).
- The timings come from a PC with other programs running. They are medians of 7 interleaved runs.

### How to repeat the project

- The seed is 42 for the split, the models and the streaming simulator.
- `scripts/setup_env.py` downloads `winutils.exe` and `hadoop.dll` if they are missing (needed for Hive on Windows).
- `scripts/run_pipeline.py` runs all steps without the notebook. `scripts/build_notebook.py` writes and runs this notebook.
- `scripts/run_questions.py` and `scripts/build_parts.py` rebuild the five question documents.
"""))

    cells.append(code(r"""
# --- final summary, written to artifacts/notebook_execution.json ---
spark.stop()
summary = {
    "notebook": "notebooks/Financial_Forecasting_Frontier_Distributed_ML.ipynb",
    "author": AUTHOR,
    "date": DATE,
    "github": GITHUB_URL,
    "figures": sorted(p.name for p in FIG_DIR.glob("*.png")),
    "headline": {
        "best_model": model_out["best_name"],
        "threshold": model_out["best_threshold"],
        "test_auc": model_out["metadata"]["metrics"]["test"]["auc"],
        "test_pr_auc": model_out["metadata"]["metrics"]["test"]["pr_auc"],
        "test_f1": model_out["metadata"]["metrics"]["test"]["f1"],
        "test_precision": model_out["metadata"]["metrics"]["test"]["precision"],
        "test_recall": model_out["metadata"]["metrics"]["test"]["recall"],
        "streaming_precision": stream_summary["precision"],
        "streaming_recall": stream_summary["recall"],
        "streaming_f1": stream_summary["f1"],
        "benchmark_speedup_1_to_4": bench_summary["speedup_1_to_4_partitions_local4"],
    },
    "spark_version": "4.3.0",
    "total_units": "notebook execution finished without errors",
}
with open(ARTIFACT_DIR / "notebook_execution.json", "w", encoding="utf-8") as fh:
    json.dump(summary, fh, indent=2)
print(json.dumps(summary["headline"], indent=2))
print(f"\nNotebook finished cleanly in {time.time() - t0:.0f}s. Figures: {len(summary['figures'])}")
"""))

    return cells


def main() -> None:
    from nbclient import NotebookClient

    nb = nbf.v4.new_notebook()
    nb["cells"] = build_cells()
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python",
                       "name": KERNEL_NAME},
        "language_info": {"name": "python", "version": "3.13.5"},
        "title": "Financial Forecasting Frontier: Distributed ML",
        "authors": [{"name": "Mitesh Chavan"}],
    }
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(NOTEBOOK_PATH))
    print(f"Notebook written ({len(nb['cells'])} cells); executing ...", flush=True)

    t0 = time.time()
    client = NotebookClient(
        nb,
        kernel_name=KERNEL_NAME,
        timeout=2400,
        startup_timeout=120,
        allow_errors=False,
        record_timing=True,
        resources={"metadata": {"path": str(ROOT)}},
    )
    client.execute()
    elapsed = time.time() - t0
    nbf.write(nb, str(NOTEBOOK_PATH))

    errors = []
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                errors.append((i, out.get("ename"), out.get("evalue")))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    with_outputs = [c for c in code_cells if c.get("outputs")]
    images = sum(1 for c in code_cells for o in c.get("outputs", []) if "image/png" in o.get("data", {}))
    print(f"Executed in {elapsed:.0f}s | code cells: {len(code_cells)} | cells with output: {len(with_outputs)} | inline images: {images} | errors: {len(errors)}")
    if errors:
        raise SystemExit(f"Notebook execution errors: {errors}")
    print("Execution finished without errors.")


if __name__ == "__main__":
    main()
