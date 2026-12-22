"""Part 5: Efficient Data Handling through Data Parallelism."""
from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import psutil
from pyspark import inheritable_thread_target
from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier
from pyspark.sql import functions as F
from sklearn.metrics import average_precision_score, roc_auc_score

from config import DATA_DIR, SEED
from modeling import NUMERIC_PRECALL, _scores, build_splits, preprocess_stages
from plotting import CORAL, NAVY, TEAL, apply_style, plt
from questions import question

PREP, PROC, TRAIN, MONITOR, TASKS = ("Data preparation and partitioning", "Data analysis and processing in parallel",
                                     "Model training on partitioned data", "Resource monitoring and management",
                                     "Task management and scheduling")
CORES = 4


@question(5, "P1", PREP, "Load the \"bank.csv\" dataset into a Spark DataFrame and inspect the first few rows.",
          "The file is 461 KB, so Spark reads it as one partition. That is the problem the next step solves.")
def load_data(ctx):
    df = ctx["spark"].read.csv(str(DATA_DIR / "bank.csv"), sep=";", header=True, inferSchema=True)
    ctx["df"] = df
    df.show(5)
    print("rows:", df.count(), "| partitions after reading:", df.rdd.getNumPartitions(), "| cores:", ctx["spark"].sparkContext.defaultParallelism)


@question(5, "P2", PREP, "Implement a method to divide the dataset into smaller partitions for parallel processing. What strategy did you use for partitioning, and why?",
          "Two strategies are compared. repartition(4) spreads rows evenly, one partition per core. repartition(4, 'job') puts all rows of "
          "one job together, which suits work grouped by job, but the jobs differ a lot in size. The even split is used from here on, because a "
          "stage is only as fast as its largest partition.")
def partition_data(ctx):
    def sizes(frame):
        return [r["count"] for r in frame.groupBy(F.spark_partition_id().alias("p")).count().orderBy("p").collect()]

    even = ctx["df"].repartition(CORES).cache()
    by_job = ctx["df"].repartition(CORES, "job")
    for name, frame in [("repartition(4)", even), ("repartition(4, 'job')", by_job)]:
        s = sizes(frame)
        print(f"{name:<22} rows per partition {s}, largest / mean = {max(s) / (sum(s) / CORES):.2f}")
    ctx["parts"] = even


@question(5, "P3", PROC, "Identify and calculate the average balance for each job category in the \"bank.csv\" dataset. Use parallel processing to perform this calculation. Describe your approach and the results.",
          "Written with the RDD API so the parallel steps are visible. Each partition builds its own (sum, count) per job, and only those small "
          "summaries are shuffled and added. The DataFrame version does the same internally, and the results are compared.")
def average_balance(ctx):
    pairs = ctx["parts"].select("job", "balance").rdd.map(lambda r: (r["job"], r["balance"]))
    add_value = lambda acc, v: (acc[0] + v, acc[1] + 1)            # inside one partition
    merge = lambda a, b: (a[0] + b[0], a[1] + b[1])                # across partitions
    local = pairs.mapPartitionsWithIndex(lambda i, rows: [(i, len({job for job, _ in rows}))]).collect()
    print("job summaries built by each partition:", dict(local), "| rows shuffled at most:", sum(n for _, n in local), "instead of", pairs.count())
    result = pairs.aggregateByKey((0, 0), add_value, merge).mapValues(lambda t: (round(t[0] / t[1], 2), t[1])).collect()
    table = pd.DataFrame([(job, avg, n) for job, (avg, n) in result], columns=["job", "average_balance", "clients"])
    print(table.sort_values("average_balance", ascending=False).to_string(index=False))
    check = {r["job"]: r["a"] for r in ctx["parts"].groupBy("job").agg(F.avg("balance").alias("a")).collect()}
    print("largest difference from the DataFrame result:", round(max(abs(check[j] - a) for j, (a, _) in result), 3))


@question(5, "P4", PROC, "Perform a parallel operation to identify the top 5 age groups in the dataset that have the highest loan amounts. Explain your methodology and present your findings.",
          "bank.csv has no loan amount. The loan column only says yes or no for a personal loan, so the question cannot be answered as written. "
          "The nearest measure is used instead: the number of clients with a personal loan in each ten-year age group, with the share as a second "
          "column. The counts are built inside each partition and then merged with reduceByKey.")
def loans_by_age_group(ctx):
    def to_pair(row):
        low = row["age"] // 10 * 10
        return f"{low}-{low + 9}", (int(row["loan"] == "yes"), int(row["housing"] == "yes"), 1)

    totals = (ctx["parts"].select("age", "loan", "housing").rdd.map(to_pair)
              .reduceByKey(lambda a, b: tuple(x + y for x, y in zip(a, b))).collect())
    table = pd.DataFrame([(g, loans, round(100 * loans / n, 1), round(100 * homes / n, 1), n) for g, (loans, homes, n) in totals],
                         columns=["age_group", "personal_loans", "loan_share_pct", "housing_loan_share_pct", "clients"])
    print(table.sort_values("personal_loans", ascending=False).head(5).to_string(index=False))


@question(5, "P5", TRAIN, "Choose a classification model to predict whether a client will subscribe to a term deposit (target variable 'y'). Briefly explain why you selected this model.",
          "Random forest, the same model as in the predictive modelling part. Its trees do not depend on each other, so many can be trained "
          "at once. Boosted trees must be built one after the other, which leaves less to run in parallel.")
def choose_model(ctx):
    forest = RandomForestClassifier(featuresCol="features", labelCol="label", numTrees=300, maxDepth=10, seed=SEED)
    ctx["pipeline"] = Pipeline(stages=preprocess_stages(NUMERIC_PRECALL, scale=False) + [forest])
    print({p.name: forest.getOrDefault(p) for p in (forest.numTrees, forest.maxDepth, forest.featureSubsetStrategy, forest.maxMemoryInMB)})


@question(5, "P6", TRAIN, "Partition the dataset into training and testing sets and train your model on these partitions. Discuss any challenges you faced in parallelizing the training process and how you addressed them.",
          "The split is the project's stratified one. The same forest is trained on 1, 2, 4, 8 and 16 partitions of the training rows. Each time is "
          "the median of three fits, after one warm-up fit.")
def train_on_partitions(ctx):
    train, _, test, split = build_splits(ctx["df"])
    ctx["train"] = train
    print(split.to_string(index=False), "\n")
    ctx["pipeline"].fit(train)                                     # warm-up, not timed
    rows = []
    for n in (1, 2, 4, 8, 16):
        data = train.repartition(n).cache()
        data.count()
        times = []
        for _ in range(3):
            start = time.perf_counter()
            model = ctx["pipeline"].fit(data)
            times.append(time.perf_counter() - start)
        s = _scores(model, test)
        rows.append((n, round(sorted(times)[1], 2), round(roc_auc_score(s["label"], s["score"]), 4),
                     round(average_precision_score(s["label"], s["score"]), 4)))
        data.unpersist()
    table = pd.DataFrame(rows, columns=["partitions", "median_fit_seconds", "test_auc", "test_pr_auc"])
    table["speedup_vs_1"] = (table["median_fit_seconds"][0] / table["median_fit_seconds"]).round(2)
    table.to_csv(ctx["out_dir"] / "training_partitions.csv", index=False)
    print(table.to_string(index=False))


class ResourceMonitor:
    """Sample CPU and memory of this Python process and the Spark JVM it started."""

    def __init__(self, interval: float = 0.25):
        self.interval, self.samples, self.phase = interval, [], "idle"
        self._stop = threading.Event()

    def __enter__(self):
        self.root = psutil.Process(os.getpid())
        self.known = {}
        self.start = time.perf_counter()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self.thread.join()

    def _run(self):
        while not self._stop.wait(self.interval):
            cpu, jvm, python = 0.0, 0, 0
            for p in [self.root, *self.root.children(recursive=True)]:
                p = self.known.setdefault(p.pid, p)                # cpu_percent needs the same object each time
                try:
                    cpu += p.cpu_percent()
                    if "java" in p.name().lower():
                        jvm += p.memory_info().rss
                    else:
                        python += p.memory_info().rss
                except psutil.Error:                               # the process has ended
                    continue
            self.samples.append((time.perf_counter() - self.start, self.phase, cpu / 100, jvm / 2**20, python / 2**20))

    def table(self):
        return pd.DataFrame(self.samples, columns=["seconds", "phase", "cores_used", "jvm_mb", "python_mb"])


@question(5, "P7", MONITOR, "Implement resource monitoring during data processing and model training. What observations did you make regarding CPU and memory usage?",
          "A background thread reads CPU and memory four times per second with psutil. It adds up this Python process and the Spark JVM below it, so "
          "other programs on the machine are not counted. CPU is shown as cores in use. Spark was started with four task slots.",
          images=("resource_usage.png",))
def monitor_resources(ctx):
    big = ctx["spark"].read.csv(str(DATA_DIR / "bank-full.csv"), sep=";", header=True, inferSchema=True)
    big = big.crossJoin(ctx["spark"].range(40)).repartition(CORES)
    with ResourceMonitor() as monitor:
        time.sleep(2)
        monitor.phase = "aggregate 1.8M rows"
        for _ in range(3):
            big.groupBy("job", "education", "marital", "month").agg(F.avg("balance"), F.stddev("duration"), F.countDistinct("day")).collect()
        monitor.phase = "train forest"
        for _ in range(2):
            ctx["pipeline"].fit(ctx["train"].repartition(CORES))
        monitor.phase = "idle after"
        time.sleep(2)
    samples = monitor.table()
    samples.round(3).to_csv(ctx["out_dir"] / "resource_samples.csv", index=False)
    summary = samples.groupby("phase", sort=False).agg(samples=("seconds", "size"), mean_cores=("cores_used", "mean"), peak_cores=("cores_used", "max"),
                                                       mean_jvm_mb=("jvm_mb", "mean"), peak_jvm_mb=("jvm_mb", "max"), peak_python_mb=("python_mb", "max"))
    print(summary.round(1).to_string())
    print("task slots:", CORES, "| JVM heap limit:", ctx["spark"].conf.get("spark.driver.memory"), "| logical CPUs on the machine:", psutil.cpu_count())
    apply_style()
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True)
    top.plot(samples["seconds"], samples["cores_used"], color=CORAL)
    top.axhline(CORES, color=NAVY, ls="--", lw=1)
    top.set(title="CPU: cores in use (dashed line: four task slots)", ylabel="Cores")
    bottom.plot(samples["seconds"], samples["jvm_mb"], color=TEAL, label="Spark JVM")
    bottom.plot(samples["seconds"], samples["python_mb"], color=NAVY, label="Python")
    bottom.set(title="Memory", ylabel="MB", xlabel="Seconds")
    bottom.legend()
    top.set_ylim(0, 10)
    for i, (phase, part) in enumerate(samples.groupby("phase", sort=False)):
        top.axvline(part["seconds"].iloc[0], color="#9CA3AF", lw=0.8)
        top.text(part["seconds"].iloc[0], 9.1 - i % 2, " " + phase, fontsize=9)
    fig.tight_layout()
    fig.savefig(ctx["out_dir"] / "resource_usage.png", bbox_inches="tight")
    plt.close(fig)


@question(5, "P8", TASKS, "Manage multiple parallel tasks, such as different preprocessing tasks. How did you ensure the effective management of these tasks?",
          "Four preprocessing jobs are submitted first one after the other, then from four threads. Spark's FAIR scheduler shares the task slots between "
          "them, and each thread uses its own pool, so a long job cannot block a short one. Each result is collected through its "
          "future, which raises any error instead of hiding it. The median of three runs is reported.")
def parallel_tasks(ctx):
    sc = ctx["spark"].sparkContext
    data = ctx["spark"].read.csv(str(DATA_DIR / "bank-full.csv"), sep=";", header=True, inferSchema=True)
    data = data.crossJoin(ctx["spark"].range(20)).repartition(CORES).cache()
    print("rows:", data.count(), "| scheduler:", sc.getConf().get("spark.scheduler.mode"))
    tasks = {
        "missing values": lambda: data.select([F.sum(F.col(f"`{c}`").isNull().cast("int")) for c in data.columns]).collect(),
        "category counts": lambda: [data.groupBy(c).count().collect() for c in ("job", "education", "month")],
        "outlier fences": lambda: data.approxQuantile(["balance", "campaign"], [0.25, 0.75], 0.001),
        "scaling statistics": lambda: data.select(*[f(c) for c in ("age", "balance") for f in (F.avg, F.stddev)]).collect(),
    }

    def run(name):
        sc.setLocalProperty("spark.scheduler.pool", name)
        start = time.perf_counter()
        tasks[name]()
        return name, time.perf_counter() - start

    def in_sequence():
        return [run(name) for name in tasks]

    def in_parallel():
        with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
            futures = [pool.submit(inheritable_thread_target(ctx["spark"])(run), name) for name in tasks]
            return [f.result() for f in as_completed(futures)]     # result() re-raises any failure

    in_sequence()                                                  # warm-up, not timed
    for label, runner in [("one after the other", in_sequence), ("four threads, FAIR pools", in_parallel)]:
        totals = []
        for _ in range(3):
            start = time.perf_counter()
            finished = runner()
            totals.append(time.perf_counter() - start)
        print(f"{label:<26} total {sorted(totals)[1]:.2f} s | last run: " + ", ".join(f"{n} {t:.2f} s" for n, t in finished))
    data.unpersist()
