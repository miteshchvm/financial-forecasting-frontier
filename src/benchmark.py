"""Data-parallelism benchmark on a 40x scale-out copy of bank-full.csv.

The benchmark times the same groupBy
aggregation under different input partition counts (and under ``local[4]`` vs
``local[1]``) so the report can show where parallelism helps and where shuffle
and task overhead start to dominate.

The 1.81M-row table is a 40x replication of the 45,211 real rows in
bank-full.csv, used only as a throughput workload (never for modelling).
"""
from __future__ import annotations

import json
import shutil
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import BENCH_DIR, DEFAULT_MASTER, build_spark
from plotting import AMBER, CORAL, LIGHT_TEAL, MUTED, NAVY, SLATE, TEAL, apply_style, save_fig, style_axes

REPLICATES = 40
REPEATS = 7
PARTITIONS_LOCAL4 = [1, 2, 4, 8, 16]
PARTITIONS_LOCAL1 = [1, 2, 4, 8]
BENCH_QUERY = (
    "groupBy(job, education, marital, month, poutcome, contact) over 1.81M rows: "
    "count, sum/avg/stddev balance, avg/stddev duration, countDistinct(day, campaign), "
    "sum(y=yes), min/max age; filter n > 100; order by balance; collect"
)


def _aggregate(df):
    import pyspark.sql.functions as F

    return (df.groupBy("job", "education", "marital", "month", "poutcome", "contact")
              .agg(F.count("*").alias("n"),
                   F.sum("balance").alias("bal"),
                   F.avg("balance").alias("avg_bal"),
                   F.avg("duration").alias("dur"),
                   F.stddev("duration").alias("sd"),
                   F.countDistinct("day").alias("days"),
                   F.countDistinct("campaign").alias("camps"),
                   F.sum(F.when(F.col("y") == "yes", 1).otherwise(0)).alias("yes"),
                   F.max("age").alias("max_age"),
                   F.min("age").alias("min_age"))
              .filter(F.col("n") > 100)
              .orderBy(F.desc("bal"))
              .collect())


def _time_once(spark, parquet_path, n):
    spark.conf.set("spark.sql.shuffle.partitions", str(n))
    d = spark.read.parquet(parquet_path).repartition(n).cache()
    d.count()
    t = time.perf_counter()
    rows = _aggregate(d)
    elapsed = time.perf_counter() - t
    d.unpersist()
    return elapsed, len(rows)


def run_benchmark(spark, full_df, replicates: int = REPLICATES, repeats: int = REPEATS):
    """Run the benchmark, persist CSV/JSON/figure and return a fresh SparkSession."""
    apply_style()
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    parquet_path = str((BENCH_DIR / "scale_parquet").as_posix())
    if (BENCH_DIR / "scale_parquet").exists():
        shutil.rmtree(BENCH_DIR / "scale_parquet", ignore_errors=True)

    rows_source = full_df.count()
    rep = full_df.crossJoin(spark.range(replicates).withColumnRenamed("id", "copy_id"))
    total_rows = rep.count()
    rep.repartition(16).write.mode("overwrite").parquet(parquet_path)

    old_aqe = spark.conf.get("spark.sql.adaptive.enabled", "true")
    old_shuffle = spark.conf.get("spark.sql.shuffle.partitions", "8")
    spark.conf.set("spark.sql.adaptive.enabled", "false")

    results = []
    available_cores = int(spark.sparkContext.defaultParallelism)

    def measure(spark_session, master, partitions, cores):
        # Warm-up (JIT / cache / file metadata), then interleaved repeats.
        for n in partitions:
            _time_once(spark_session, parquet_path, n)
        times = {n: [] for n in partitions}
        for _ in range(repeats):
            for n in partitions:
                el, _ = _time_once(spark_session, parquet_path, n)
                times[n].append(el)
        medians = {n: float(np.median(times[n])) for n in partitions}
        base_med = medians[1]
        for n in partitions:
            ts = sorted(times[n])
            results.append({
                "master": master, "parallel_cores": cores, "partitions": n,
                "repeats": repeats, "median_seconds": round(medians[n], 3),
                "min_seconds": round(ts[0], 3), "max_seconds": round(ts[-1], 3),
                "speedup_vs_1_partition": round(base_med / medians[n], 2),
                "rows": int(total_rows),
                "rows_per_second": int(total_rows / medians[n]),
                "times_json": json.dumps([round(x, 3) for x in times[n]]),
            })

    measure(spark, DEFAULT_MASTER, PARTITIONS_LOCAL4, available_cores)
    spark.stop()

    # --- local[1] comparison (same code, one core) ---------------------------
    spark1 = build_spark("ff-bench-local1", master="local[1]", shuffle_partitions=8)
    spark1.conf.set("spark.sql.adaptive.enabled", "false")
    measure(spark1, "local[1]", PARTITIONS_LOCAL1, 1)
    spark1.stop()

    # --- restore a normal session for any later cell --------------------------
    spark_back = build_spark("ff-restored", master=DEFAULT_MASTER, shuffle_partitions=int(old_shuffle))
    if str(old_aqe).lower() == "true":
        spark_back.conf.set("spark.sql.adaptive.enabled", "true")

    df = pd.DataFrame(results)
    df.to_csv(BENCH_DIR / "parallelism_benchmark.csv", index=False)

    l4 = df[df["master"] == DEFAULT_MASTER].set_index("partitions")
    l1 = df[df["master"] == "local[1]"].set_index("partitions")
    summary = {
        "workload": BENCH_QUERY,
        "source_rows": int(rows_source),
        "replicates": int(replicates),
        "total_rows": int(total_rows),
        "repeats": int(repeats),
        "timing": "median of interleaved repeats; warm-up run discarded; Spark AQE disabled",
        "available_cores_local4": available_cores,
        "local4_median_seconds": {str(k): float(v) for k, v in l4["median_seconds"].items()},
        "local4_speedup": {str(k): float(v) for k, v in l4["speedup_vs_1_partition"].items()},
        "local1_median_seconds": {str(k): float(v) for k, v in l1["median_seconds"].items()},
        "local1_speedup": {str(k): float(v) for k, v in l1["speedup_vs_1_partition"].items()},
        "speedup_1_to_4_partitions_local4": round(float(l4.loc[1, "median_seconds"] / l4.loc[4, "median_seconds"]), 2),
        "slowdown_16_vs_4_partitions_local4": round(float(l4.loc[16, "median_seconds"] / l4.loc[4, "median_seconds"]), 2),
        "speedup_local4_vs_local1_at_4_partitions": round(float(l1.loc[4, "median_seconds"] / l4.loc[4, "median_seconds"]), 2),
        "speedup_local4_vs_local1_at_8_partitions": round(float(l1.loc[8, "median_seconds"] / l4.loc[8, "median_seconds"]), 2),
        "runtime_seconds_total": round(float(df["median_seconds"].sum()), 2),
        "caveat": "Shared Windows PC, Spark limited to the cores in local[n]; other programs ran at the same time. Medians of 7 interleaved runs; absolute times are environment-specific, the shape of the curve is the finding.",
    }
    with open(BENCH_DIR / "benchmark_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    plot_benchmark(df, summary)
    shutil.rmtree(BENCH_DIR / "scale_parquet", ignore_errors=True)
    return spark_back, df, summary


def plot_benchmark(df, summary):
    """Draw fig_21 from a benchmark results frame (also usable standalone)."""
    apply_style()
    l4 = df[df["master"] == DEFAULT_MASTER].set_index("partitions")
    l1 = df[df["master"] == "local[1]"].set_index("partitions")
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
    ax = axes[0]
    ax.plot(l4.index, l4["median_seconds"], marker="o", color=NAVY, linewidth=2.2, markersize=7, label="local[4] (4 cores)")
    ax.plot(l1.index, l1["median_seconds"], marker="s", color=CORAL, linewidth=2.0, markersize=6, label="local[1] (1 core)")
    for k, v in l4["median_seconds"].items():
        ax.annotate(f"{v:.2f}s", (k, v), textcoords="offset points", xytext=(0, -16), ha="center", fontsize=8.2, color=NAVY)
    for k, v in l1["median_seconds"].items():
        ax.annotate(f"{v:.2f}s", (k, v), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8.2, color=CORAL)
    ax.axvline(4, color=TEAL, linestyle=":", linewidth=1.4)
    ax.text(4.12, 0.16, "4 partitions ≈ available cores", fontsize=8.2, color=TEAL)
    ax.set_xticks(PARTITIONS_LOCAL4)
    ax.set_xlabel("Input partitions (repartition(n))")
    ax.set_ylabel("Median wall time (seconds)")
    ax.set_ylim(0, max(l4["median_seconds"].max(), l1["median_seconds"].max()) * 1.22)
    ax.legend(loc="upper center", ncol=2, fontsize=8.5)
    style_axes(ax, "Runtime vs input partitions", f"1.81M rows (45,211 × 40), 7 repeats, AQE off")

    ax = axes[1]
    ax.plot(l4.index, l4["speedup_vs_1_partition"], marker="o", color=NAVY, linewidth=2.2, markersize=7, label="local[4]")
    ax.plot(l1.index, l1["speedup_vs_1_partition"], marker="s", color=CORAL, linewidth=2.0, markersize=6, label="local[1]")
    ideal = pd.Series({n: min(n, 4) for n in PARTITIONS_LOCAL4})
    ax.plot(ideal.index, ideal.values, color="#B8C2CC", linestyle=":", linewidth=1.5, label="Ideal on 4 cores (min(n, 4))")
    ax.axhline(1.0, color=SLATE, linestyle="--", linewidth=0.9)
    ax.set_xticks(PARTITIONS_LOCAL4)
    ax.set_xlabel("Input partitions (repartition(n))")
    ax.set_ylabel("Speed-up vs 1 partition")
    ax.set_ylim(0, 4.6)
    ax.legend(loc="upper left", fontsize=8.5)
    style_axes(ax, "Speed-up saturates at the core count; 16 partitions regress",
               "Beyond 4 partitions, task scheduling and shuffle overhead outweigh extra parallelism")
    save_fig(fig, "fig_21_parallelism_benchmark.png", source="Source: bank-full.csv replicated 40 times (1,808,440 rows) · Spark 4.3")
