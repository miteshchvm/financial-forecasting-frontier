"""Run the full Module 7 pipeline headlessly (same functions the notebook uses).

Usage
-----
    python scripts/run_pipeline.py            # everything
    python scripts/run_pipeline.py --skip-benchmark

Outputs: hive_warehouse/, artifacts/, models/, streaming/, benchmarks/ and
reports/figures/.  Re-running reproduces the reported numbers (seed 42).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import ARTIFACT_DIR, MODEL_DIR, STREAMING_OUTPUT_DIR, build_spark  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-benchmark", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    timings = {}
    spark = build_spark("financial-forecasting-frontier-pipeline")

    from hive_layer import build_hive_warehouse, load_raw, run_hive_queries
    from eda import run_eda
    from modeling import build_splits, run_modeling
    from streaming import batch_parity_check, build_customers, run_streaming, simulate_transactions
    from streaming_figures import streaming_figures

    t = time.time()
    clients, full = load_raw(spark)
    print(f"[1] loaded raw data: {clients.count():,} clients, {full.count():,} full rows", flush=True)
    timings["load"] = round(time.time() - t, 1)

    t = time.time()
    hive_meta = build_hive_warehouse(spark, clients, full)
    hive_results, hive_evidence = run_hive_queries(spark)
    print(f"[2] Hive warehouse: tables={hive_meta['tables']} partitions={hive_meta['partition_count']}", flush=True)
    print("    partition pruning:", hive_evidence["partition_pruning"]["explain_where_may_contains_partition_filters"],
          "rows may =", hive_evidence["partition_pruning"]["rows_returned"], flush=True)
    timings["hive"] = round(time.time() - t, 1)

    t = time.time()
    eda_agg, n_figs = run_eda(spark, clients, hive_results)
    print(f"[3] EDA done: {n_figs} figures, facts={eda_agg['facts']['rows']} rows, base rate={eda_agg['facts']['base_rate']}", flush=True)
    timings["eda"] = round(time.time() - t, 1)

    t = time.time()
    train, val, test, split_summary = build_splits(clients)
    model_out = run_modeling(spark, train, val, test)
    print(f"[4] modelling done: best={model_out['best_name']} threshold={model_out['best_threshold']}", flush=True)
    print("    test metrics:", {k: v for k, v in model_out["metadata"]["metrics"]["test"].items() if k in ("auc", "pr_auc", "accuracy", "precision", "recall", "f1")}, flush=True)
    timings["modeling"] = round(time.time() - t, 1)

    t = time.time()
    customers = build_customers(clients)
    batches, txns, gt = simulate_transactions(customers)
    stream_summary, alerts, channels, gtp = run_streaming(spark, batches, gt, write_interval_s=0.8)
    parity = batch_parity_check(spark, batches, gt, alerts)
    stream_summary["parity"] = {k: v for k, v in parity.items() if k != "batch_alert_keys"}
    with open(STREAMING_OUTPUT_DIR / "streaming_summary.json", "w", encoding="utf-8") as fh:
        json.dump(stream_summary, fh, indent=2, default=str)
    sfigs = streaming_figures(alerts, channels, gtp, stream_summary)
    print(f"[5] streaming done: txns={stream_summary['transactions']} batches={stream_summary['batches']} "
          f"alerts={stream_summary['alert_windows']} tp={stream_summary['tp']} fp={stream_summary['fp']} fn={stream_summary['fn']} "
          f"precision={stream_summary['precision']} recall={stream_summary['recall']} parity={parity['batch_matches_stream']}", flush=True)
    timings["streaming"] = round(time.time() - t, 1)

    bench_summary = None
    if not args.skip_benchmark:
        t = time.time()
        from benchmark import run_benchmark

        spark, bench_df, bench_summary = run_benchmark(spark, full)
        print(f"[6] benchmark done: local4={bench_summary['local4_median_seconds']} speedup={bench_summary['local4_speedup']}", flush=True)
        timings["benchmark"] = round(time.time() - t, 1)

    # --- run manifest ---------------------------------------------------------
    manifest = {
        "project": "Financial Forecasting Frontier: Distributed ML",
        "author": "Mitesh Chavan",
        "date": "December 2026",
        "pipeline_run": "scripts/run_pipeline.py",
        "spark": {"version": spark.version, "master": "local[4]", "hive_catalog": True,
                  "warehouse": "hive_warehouse", "metastore": "embedded Derby"},
        "timings_seconds": timings,
        "total_seconds": round(time.time() - t0, 1),
        "headline": {
            "rows": int(eda_agg["facts"]["rows"]),
            "base_rate": float(eda_agg["facts"]["base_rate"]),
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
            "benchmark_speedup_1_to_4": bench_summary["speedup_1_to_4_partitions_local4"] if bench_summary else None,
        },
        "figures": sorted(p.name for p in (ROOT / "reports" / "figures").glob("*.png")),
    }
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    with open(ARTIFACT_DIR / "run_manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, default=str)
    print(f"[done] total {manifest['total_seconds']}s; figures={len(manifest['figures'])}", flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
