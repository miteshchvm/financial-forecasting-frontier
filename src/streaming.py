"""Simulated real-time transaction feed and the Spark Structured Streaming job.

The bank-marketing dataset contains no transactions, so this module builds a
*simulated* card/account transaction stream from the real client profiles in
``bank.csv`` and processes it with Spark Structured Streaming (event-time
tumbling windows, watermark, micro-batches, memory sink).

Everything is deterministic (seed 42) and the raw JSON micro-batches are kept
under ``streaming/input/`` so the run is reproducible and reviewable.

Note: the injected anomaly patterns are synthetic. Detection
metrics computed here validate the streaming pipeline and the rule logic on
data with known ground truth; they are **not** estimates of real fraud
detection performance.
"""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from config import (
    CHECKPOINT_DIR,
    SEED,
    STREAMING_INPUT_DIR,
    STREAMING_OUTPUT_DIR,
    TARGET,
)

BASE_TIME = datetime(2026, 11, 30, 9, 0, 0, tzinfo=timezone.utc)
WINDOW_MINUTES = 5
N_WINDOWS = 6
N_CUSTOMERS = 300
N_FILES = 15
FILE_MINUTES = 2
ANOMALY_WINDOWS_PER_TYPE = 10

CHANNELS = ["mobile_app", "online", "pos", "atm", "branch"]
CHANNEL_P = [0.42, 0.24, 0.19, 0.10, 0.05]
MERCHANTS = [
    "groceries", "restaurants", "utilities", "transport", "fashion",
    "electronics", "health", "entertainment", "travel", "cash_withdrawal",
    "transfer", "subscriptions",
]
MERCHANT_P = [0.20, 0.16, 0.10, 0.10, 0.08, 0.07, 0.06, 0.06, 0.05, 0.06, 0.04, 0.02]
HOME_COUNTRY = "PT"
FOREIGN_COUNTRIES = ["ES", "FR", "DE", "GB", "US", "BR", "NL"]

# Rule thresholds used by the Structured Streaming job and by the batch
# parity check.  Kept in one place so the report, slides and code agree.
RULES = {
    "high_value_amount": 1500.0,
    "velocity_count": 4,
    "velocity_amount": 1500.0,
    "rapid_drain_amount": 2500.0,
    "takeover_risk": 0.80,
    "takeover_amount": 300.0,
    "geo_amount": 800.0,
    "geo_foreign_min": 1,
    "geo_domestic_min": 1,
}


@dataclass
class StreamRun:
    transactions: int
    files: int
    batches: int
    input_rows_processed: int
    total_batch_seconds: float
    alert_windows: int
    ground_truth_windows: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    detection_rate_by_type: dict


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def build_customers(bank_df, seed: int = SEED):
    """Take a reproducible sample of 300 real client profiles from bank.csv."""
    rng = np.random.RandomState(seed)
    rows = bank_df.select("age", "job", "marital", "education", "balance", "housing", "loan", "y").collect()
    idx = rng.choice(len(rows), size=N_CUSTOMERS, replace=False)
    customers = []
    for i, j in enumerate(sorted(idx)):
        r = rows[j]
        bal = float(r["balance"])
        if bal < 0:
            band = "negative"
        elif bal < 500:
            band = "0-500"
        elif bal < 1500:
            band = "500-1500"
        elif bal < 5000:
            band = "1500-5000"
        else:
            band = "5000+"
        customers.append({
            "customer_id": f"C{i + 1:03d}",
            "age": int(r["age"]),
            "job": r["job"],
            "marital": r["marital"],
            "education": r["education"],
            "balance": bal,
            "balance_band": band,
            "housing": r["housing"],
            "loan": r["loan"],
            "subscribed": r["y"],
        })
    return customers


def _normal_txn(rng, cust, event_time, amount=None, country=None, risk=None, new_device=None, channel=None, merchant=None):
    if amount is None:
        amount = float(np.clip(rng.lognormal(mean=3.55, sigma=0.80), 3.0, 600.0))
    if country is None:
        country = HOME_COUNTRY if rng.rand() < 0.94 else str(rng.choice(FOREIGN_COUNTRIES))
    if risk is None:
        risk = float(np.clip(rng.beta(1.6, 14.0), 0.01, 0.55))
    if new_device is None:
        new_device = bool(rng.rand() < 0.05)
    if channel is None:
        channel = str(rng.choice(CHANNELS, p=CHANNEL_P))
    if merchant is None:
        merchant = str(rng.choice(MERCHANTS, p=MERCHANT_P))
    return {
        "event_time": _iso(event_time),
        "customer_id": cust["customer_id"],
        "age": cust["age"],
        "job": cust["job"],
        "balance_band": cust["balance_band"],
        "channel": channel,
        "merchant_category": merchant,
        "amount_eur": round(float(amount), 2),
        "country": country,
        "device_risk_score": round(float(risk), 3),
        "is_new_device": new_device,
    }


def simulate_transactions(customers, seed: int = SEED):
    """Generate deterministic micro-batches, ground truth and raw transactions.

    Returns ``(batches, transactions, ground_truth)`` where ``batches`` is a
    list of ``(filename, rows)`` and ``ground_truth`` marks the injected
    anomalous customer-windows.
    """
    rng = np.random.RandomState(seed)
    window_seconds = WINDOW_MINUTES * 60
    anomaly_windows: dict[tuple[str, int], str] = {}

    # Pick distinct anomalous (customer, window) pairs: 10 per type.
    all_pairs = [(c["customer_id"], w) for c in customers for w in range(N_WINDOWS)]
    order = rng.permutation(len(all_pairs))
    types = ["high_value"] * ANOMALY_WINDOWS_PER_TYPE + ["velocity"] * ANOMALY_WINDOWS_PER_TYPE + [
        "account_takeover"] * ANOMALY_WINDOWS_PER_TYPE
    for k, t in enumerate(types):
        cid, w = all_pairs[order[k]]
        anomaly_windows[(cid, w)] = t

    # A few deliberately hard normal windows: a foreign transaction plus a
    # large legitimate purchase that trips the geo rule (false positives).
    hard_geo = set()
    remaining = [p for p in all_pairs if p not in anomaly_windows]
    for k in rng.permutation(len(remaining))[:18]:
        hard_geo.add(remaining[k])

    cust_by_id = {c["customer_id"]: c for c in customers}
    txns = []
    txn_seq = 0

    def add(cust, event_time, **kw):
        nonlocal txn_seq
        txn_seq += 1
        t = _normal_txn(rng, cust, event_time, **kw)
        t["txn_id"] = f"T{txn_seq:06d}"
        return t

    for w in range(N_WINDOWS):
        w_start = BASE_TIME + timedelta(seconds=w * window_seconds)
        for cust in customers:
            cid = cust["customer_id"]
            key = (cid, w)
            if key in anomaly_windows:
                atype = anomaly_windows[key]
                if atype == "high_value":
                    times = [w_start + timedelta(seconds=int(rng.randint(5, 280))) for _ in range(2)]
                    txns.append(add(cust, times[0], amount=float(rng.uniform(2800, 6500)), channel="online",
                                    merchant="electronics"))
                    txns.append(add(cust, times[1], amount=float(rng.uniform(40, 250)), channel="pos",
                                    merchant="groceries"))
                elif atype == "velocity":
                    base = int(rng.randint(5, 200))
                    for k in range(4):
                        t = w_start + timedelta(seconds=base + k * int(rng.randint(25, 55)))
                        txns.append(add(cust, min(t, w_start + timedelta(seconds=295)),
                                        amount=float(rng.uniform(520, 880)), channel="mobile_app",
                                        merchant=str(rng.choice(["transfer", "electronics", "travel"]))))
                else:  # account_takeover
                    t0 = w_start + timedelta(seconds=int(rng.randint(10, 120)))
                    txns.append(add(cust, t0, amount=float(rng.uniform(1600, 2900)),
                                    channel="online", merchant="electronics",
                                    country=str(rng.choice(FOREIGN_COUNTRIES)),
                                    risk=float(rng.uniform(0.86, 0.98)), new_device=True))
                    for k in range(2):
                        txns.append(add(cust, t0 + timedelta(seconds=60 + 45 * k),
                                        amount=float(rng.uniform(380, 820)), channel="mobile_app",
                                        merchant="transfer", country=str(rng.choice(FOREIGN_COUNTRIES)),
                                        risk=float(rng.uniform(0.80, 0.95)), new_device=True))
                continue

            # Normal customer-window: 0-3 transactions.
            count = int(rng.choice([0, 1, 2, 3], p=[0.30, 0.43, 0.20, 0.07]))
            for k in range(count):
                t = w_start + timedelta(seconds=int(rng.randint(1, 299)))
                txns.append(add(cust, t))
            if key in hard_geo and count >= 2:
                # Replace the last txn with a foreign, high-value legitimate buy.
                txns[-1] = add(cust, w_start + timedelta(seconds=int(rng.randint(100, 290))),
                               amount=float(rng.uniform(900, 1400)), country=str(rng.choice(FOREIGN_COUNTRIES)),
                               channel="online", merchant="travel")

    txns.sort(key=lambda r: (r["event_time"], r["txn_id"]))
    # Assign to 15 files of 2 event-minutes each.
    batches: dict[int, list] = {i: [] for i in range(N_FILES)}
    for t in txns:
        dt = datetime.strptime(t["event_time"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        f = min(N_FILES - 1, int((dt - BASE_TIME).total_seconds() // (FILE_MINUTES * 60)))
        batches[f].append(t)

    batch_list = [(f"stream_{i:03d}.json", batches[i]) for i in range(N_FILES)]

    ground_truth = []
    for (cid, w), atype in sorted(anomaly_windows.items()):
        w_start = BASE_TIME + timedelta(seconds=w * window_seconds)
        ground_truth.append({
            "customer_id": cid,
            "window_start": _iso(w_start),
            "anomaly_type": atype,
        })
    return batch_list, txns, ground_truth


def prepare_stream_files(batches):
    """Write the simulated micro-batches as JSON files for the file source."""
    if STREAMING_INPUT_DIR.exists():
        shutil.rmtree(STREAMING_INPUT_DIR)
    STREAMING_INPUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, rows in batches:
        p = STREAMING_INPUT_DIR / name
        with open(p, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        paths.append(p)
    return paths


def run_streaming(spark, batches, ground_truth, write_interval_s: float = 1.0,
                  max_wait_s: float = 60.0):
    """Run the Structured Streaming job over the pre-generated micro-batches.

    The batches are written into ``streaming/input/`` *while* the query is
    running, so Spark's file source discovers them as new micro-batches.
    """
    import pyspark.sql.functions as F
    from pyspark.sql.types import (
        BooleanType, DoubleType, IntegerType, StringType, StructField, StructType,
    )
    from pyspark.sql import Window

    STREAMING_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for sub in ["customer_window_alerts", "channel_activity"]:
        ck = CHECKPOINT_DIR / sub
        if ck.exists():
            shutil.rmtree(ck, ignore_errors=True)

    # Write raw batches to disk first (they are only *discovered* once the
    # query is running, since the directory is created before the query but
    # the files are moved in one by one below).
    staging = STREAMING_INPUT_DIR.parent / "_staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    for name, rows in batches:
        with open(staging / name, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
    if STREAMING_INPUT_DIR.exists():
        shutil.rmtree(STREAMING_INPUT_DIR)
    STREAMING_INPUT_DIR.mkdir(parents=True)

    schema = StructType([
        StructField("txn_id", StringType()),
        StructField("event_time", StringType()),
        StructField("customer_id", StringType()),
        StructField("age", IntegerType()),
        StructField("job", StringType()),
        StructField("balance_band", StringType()),
        StructField("channel", StringType()),
        StructField("merchant_category", StringType()),
        StructField("amount_eur", DoubleType()),
        StructField("country", StringType()),
        StructField("device_risk_score", DoubleType()),
        StructField("is_new_device", BooleanType()),
    ])

    raw = (
        spark.readStream.schema(schema).option("maxFilesPerTrigger", 2)
        .json(STREAMING_INPUT_DIR.as_posix())
        .withColumn("event_ts", F.to_timestamp("event_time", "yyyy-MM-dd'T'HH:mm:ss'Z'"))
    )

    agg = (
        raw.withWatermark("event_ts", "10 minutes")
        .groupBy(F.window("event_ts", f"{WINDOW_MINUTES} minutes"), "customer_id")
        .agg(
            F.count("*").alias("txn_count"),
            F.round(F.sum("amount_eur"), 2).alias("window_amount"),
            F.round(F.max("amount_eur"), 2).alias("max_amount"),
            F.round(F.avg("amount_eur"), 2).alias("avg_amount"),
            F.round(F.max("device_risk_score"), 3).alias("max_device_risk"),
            # Structured Streaming does not support countDistinct on streaming
            # DataFrames; a pair of conditional sums gives the same signal
            # (domestic + foreign activity inside the window) exactly.
            F.sum(F.when(F.col("country") == "PT", 1).otherwise(0)).alias("domestic_txns"),
            F.sum(F.when(F.col("country") != "PT", 1).otherwise(0)).alias("foreign_txns"),
            F.max(F.col("is_new_device").cast("int")).alias("any_new_device"),
        )
    )

    r = RULES
    scored = (
        agg.withColumn("is_high_value", F.col("max_amount") >= r["high_value_amount"])
        .withColumn("is_velocity", (F.col("txn_count") >= r["velocity_count"]) & (F.col("window_amount") >= r["velocity_amount"]))
        .withColumn("is_rapid_drain", F.col("window_amount") >= r["rapid_drain_amount"])
        .withColumn("is_takeover_risk", (F.col("max_device_risk") >= r["takeover_risk"]) & (F.col("window_amount") >= r["takeover_amount"]))
        .withColumn("is_geo_anomaly", (F.col("foreign_txns") >= r["geo_foreign_min"])
                    & (F.col("domestic_txns") >= r["geo_domestic_min"])
                    & (F.col("window_amount") >= r["geo_amount"]))
        .withColumn("alert", F.col("is_high_value") | F.col("is_velocity") | F.col("is_rapid_drain")
                    | F.col("is_takeover_risk") | F.col("is_geo_anomaly"))
        .withColumn("risk_score", F.round(
            F.least(F.lit(1.0),
                    0.35 * F.least(F.col("max_amount") / r["high_value_amount"], F.lit(1.0))
                    + 0.25 * F.least(F.col("window_amount") / r["rapid_drain_amount"], F.lit(1.0))
                    + 0.15 * F.least(F.col("txn_count") / r["velocity_count"], F.lit(1.0))
                    + 0.15 * F.least(F.col("max_device_risk") / r["takeover_risk"], F.lit(1.0))
                    + 0.10 * F.least((F.col("foreign_txns") + F.col("domestic_txns")) / F.lit(2.0), F.lit(1.0))), 3))
        .withColumn("window_start", F.col("window.start"))
        .withColumn("window_end", F.col("window.end"))
        .withColumn("alert_reasons", F.concat_ws("; ",
                    F.when(F.col("is_high_value"), F.lit("high_value")),
                    F.when(F.col("is_velocity"), F.lit("velocity")),
                    F.when(F.col("is_rapid_drain"), F.lit("rapid_drain")),
                    F.when(F.col("is_takeover_risk"), F.lit("takeover_risk")),
                    F.when(F.col("is_geo_anomaly"), F.lit("geo_anomaly"))))
        .filter(F.col("alert"))
        .drop("window")
        .select("window_start", "window_end", "customer_id", "txn_count", "window_amount", "max_amount",
                "avg_amount", "max_device_risk", "domestic_txns", "foreign_txns", "any_new_device",
                "is_high_value", "is_velocity", "is_rapid_drain", "is_takeover_risk", "is_geo_anomaly",
                "alert", "risk_score", "alert_reasons")
    )

    alerts_query = (
        scored.writeStream.format("memory").queryName("customer_window_alerts")
        .outputMode("complete")
        .option("checkpointLocation", (CHECKPOINT_DIR / "customer_window_alerts").as_posix())
        .trigger(processingTime="1 second")
        .start()
    )

    channel_agg = (
        raw.withWatermark("event_ts", "10 minutes")
        .groupBy(F.window("event_ts", f"{WINDOW_MINUTES} minutes"), "channel")
        .agg(F.count("*").alias("txn_count"), F.round(F.sum("amount_eur"), 2).alias("total_amount"),
             F.round(F.avg("amount_eur"), 2).alias("avg_amount"),
             F.round(F.max("device_risk_score"), 3).alias("max_device_risk"))
        .select(F.col("window.start").alias("window_start"), F.col("window.end").alias("window_end"),
                "channel", "txn_count", "total_amount", "avg_amount", "max_device_risk")
    )
    channel_query = (
        channel_agg.writeStream.format("memory").queryName("channel_activity")
        .outputMode("complete")
        .option("checkpointLocation", (CHECKPOINT_DIR / "channel_activity").as_posix())
        .trigger(processingTime="1 second")
        .start()
    )

    t_start = time.perf_counter()
    expected_rows = sum(len(rows) for _, rows in batches)
    # Feed the micro-batches one by one, like a transaction gateway would.
    for name, _ in batches:
        src = staging / name
        dst = STREAMING_INPUT_DIR / name
        src.replace(dst)
        time.sleep(write_interval_s)

    # Wait until every row has been consumed (or timeout).
    deadline = time.time() + max_wait_s
    processed = 0
    while time.time() < deadline:
        processed = sum(int(p.get("numInputRows", 0)) for p in alerts_query.recentProgress)
        if processed >= expected_rows:
            break
        time.sleep(1.0)
    time.sleep(2.0)  # let the final micro-batch publish to the memory sink

    progress = list(alerts_query.recentProgress)
    batch_stats = [{
        "batch_id": p.get("batchId"),
        "num_input_rows": p.get("numInputRows"),
        "batch_duration_ms": p.get("batchDuration"),
        "event_time_max": str(p.get("eventTime", {}).get("max")) if p.get("eventTime") else None,
        "state_operators": len(p.get("stateOperators", [])),
    } for p in progress]
    total_batch_ms = sum(float(p.get("batchDuration") or 0) for p in progress)

    alerts_df = spark.sql("SELECT * FROM customer_window_alerts")
    channels_df = spark.sql("SELECT * FROM channel_activity")
    alerts_pd = alerts_df.toPandas()
    channels_pd = channels_df.toPandas()
    elapsed = time.perf_counter() - t_start

    alerts_query.stop()
    channel_query.stop()

    # --- evaluate alerts against the injected ground truth -------------------
    # The memory sink table is read before the query stops; the confusion
    # matrix is a simple pandas join on (customer_id, window_start).
    import pandas as pd

    gtp = pd.DataFrame(ground_truth)
    gtp["window_start"] = pd.to_datetime(gtp["window_start"], utc=True)
    ap = alerts_pd.copy()
    if len(ap):
        ap["window_start"] = pd.to_datetime(ap["window_start"], utc=True)
        matched = gtp.merge(ap[["window_start", "customer_id"]], on=["window_start", "customer_id"], how="left", indicator=True)
    else:
        matched = gtp.assign(_merge="left_only")
    tp = int((matched["_merge"] == "both").sum())
    fn = int((matched["_merge"] == "left_only").sum())
    fp = int(len(ap) - tp)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    det_by_type = {}
    for atype in ["high_value", "velocity", "account_takeover"]:
        sub = matched[matched["anomaly_type"] == atype]
        det_by_type[atype] = {"injected": int(len(sub)), "detected": int((sub["_merge"] == "both").sum())}

    # Persist outputs.
    ap.to_csv(STREAMING_OUTPUT_DIR / "customer_window_alerts.csv", index=False)
    channels_pd.to_csv(STREAMING_OUTPUT_DIR / "channel_activity.csv", index=False)
    gtp.to_csv(STREAMING_OUTPUT_DIR / "ground_truth_windows.csv", index=False)
    pd.DataFrame(batch_stats).to_csv(STREAMING_OUTPUT_DIR / "micro_batch_stats.csv", index=False)

    summary = StreamRun(
        transactions=expected_rows,
        files=len(batches),
        batches=int(len(progress)),
        input_rows_processed=int(processed),
        total_batch_seconds=round(total_batch_ms / 1000.0, 2),
        alert_windows=int(len(ap)),
        ground_truth_windows=int(len(gtp)),
        tp=tp, fp=fp, fn=fn,
        precision=round(precision, 4), recall=round(recall, 4), f1=round(f1, 4),
        detection_rate_by_type=det_by_type,
    )
    summary_dict = summary.__dict__.copy()
    summary_dict["wall_clock_seconds"] = round(elapsed, 2)
    summary_dict["max_wait_seconds"] = max_wait_s
    summary_dict["rules"] = RULES
    summary_dict["streaming_window_minutes"] = WINDOW_MINUTES
    summary_dict["watermark"] = "10 minutes"
    summary_dict["trigger"] = "processingTime=1 second; maxFilesPerTrigger=2"
    with open(STREAMING_OUTPUT_DIR / "streaming_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary_dict, fh, indent=2, default=str)

    # Clean the staging dir; keep streaming/input as the raw batch evidence.
    shutil.rmtree(staging, ignore_errors=True)
    return summary_dict, alerts_pd, channels_pd, gtp


def batch_parity_check(spark, batches, ground_truth, alerts_pd=None):
    """Run the same windowed rules as a batch job and compare alert sets.

    This is the streaming-vs-batch parity check used in the report: the same
    logic applied to the raw files in batch mode must flag the same windows.
    """
    import pyspark.sql.functions as F

    rows = [t for _, rs in batches for t in rs]
    df = spark.createDataFrame(rows)
    raw = df.withColumn("event_ts", F.to_timestamp("event_time", "yyyy-MM-dd'T'HH:mm:ss'Z'"))
    r = RULES
    agg = (raw.groupBy(F.window("event_ts", f"{WINDOW_MINUTES} minutes"), "customer_id")
           .agg(F.count("*").alias("txn_count"), F.sum("amount_eur").alias("window_amount"),
                F.max("amount_eur").alias("max_amount"), F.max("device_risk_score").alias("max_device_risk"),
                F.sum(F.when(F.col("country") == "PT", 1).otherwise(0)).alias("domestic_txns"),
                F.sum(F.when(F.col("country") != "PT", 1).otherwise(0)).alias("foreign_txns")))
    alert = agg.filter(
        (F.col("max_amount") >= r["high_value_amount"])
        | ((F.col("txn_count") >= r["velocity_count"]) & (F.col("window_amount") >= r["velocity_amount"]))
        | (F.col("window_amount") >= r["rapid_drain_amount"])
        | ((F.col("max_device_risk") >= r["takeover_risk"]) & (F.col("window_amount") >= r["takeover_amount"]))
        | ((F.col("foreign_txns") >= r["geo_foreign_min"]) & (F.col("domestic_txns") >= r["geo_domestic_min"])
           & (F.col("window_amount") >= r["geo_amount"]))
    ).select(F.unix_timestamp(F.col("window.start")).cast("long").alias("ws_epoch"), "customer_id")

    # Compare sets with Spark joins/counts (no Python worker round-trip, which
    # keeps this check fast and stable on a busy PC).
    gt_rows = [(int(datetime.strptime(g["window_start"], "%Y-%m-%dT%H:%M:%SZ")
                    .replace(tzinfo=timezone.utc).timestamp()), g["customer_id"]) for g in ground_truth]
    gt_df = spark.createDataFrame(gt_rows, ["ws_epoch", "customer_id"])
    batch_n = int(alert.count())
    gt_n = int(gt_df.count())
    inter = int(alert.intersect(gt_df).count())
    stream_n, stream_inter = 0, 0
    if alerts_pd is not None and len(alerts_pd):
        import pandas as pd

        ws = pd.to_datetime(alerts_pd["window_start"], utc=True)
        stream_rows = [(int(ts.timestamp()), str(cid)) for ts, cid in zip(ws, alerts_pd["customer_id"])]
        stream_df = spark.createDataFrame(stream_rows, ["ws_epoch", "customer_id"])
        stream_n = int(stream_df.count())
        stream_inter = int(alert.intersect(stream_df).count())
    return {
        "batch_alert_windows": batch_n,
        "stream_alert_windows": stream_n,
        "ground_truth_windows": gt_n,
        "batch_stream_overlap": stream_inter,
        "batch_ground_truth_overlap": inter,
        "batch_matches_stream": (batch_n == stream_n == stream_inter) if stream_n else None,
        "batch_matches_ground_truth": batch_n == inter == gt_n,
    }
