"""Part 4: Real-Time Transaction Analysis (Spark Structured Streaming).

The stream is made from bank.csv, as the question document suggests. It uses only
the 904 test rows, which the delivered model never saw in training. bank.csv has no
timestamps, so each row gets a simulated event time: about five per second for three
minutes, with random gaps (seed 42). Patterns in the transaction counts therefore
come from the simulation. Patterns in balance and duration come from the real rows.
"""
from __future__ import annotations

import json
import shutil
import threading
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from pyspark.ml import PipelineModel
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, StringType, StructField, StructType, TimestampType
from sklearn.metrics import average_precision_score, roc_auc_score

from config import DATA_DIR, MODEL_DIR, RUNTIME_DIR, SEED
from modeling import _metrics, add_features
from plotting import CORAL, NAVY, TEAL, apply_style, plt
from questions import question

AGG, PRED, WIN, LATE = ("1. Stream processing and data aggregation", "2. Real-time model predictions",
                        "3. Window operations and trend analysis", "4. Handling late and out-of-order data")
WORK = RUNTIME_DIR / "questions_stream"
START = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
CHUNK_SECONDS = 20
THRESHOLD = 0.19          # set on validation data when the model was built
SCHEMA = StructType(
    [StructField("row_id", IntegerType()), StructField("event_time", TimestampType())]
    + [StructField(c, IntegerType() if c in {"age", "balance", "day", "duration", "campaign", "pdays", "previous"} else StringType())
       for c in ["age", "job", "marital", "education", "default", "balance", "housing", "loan", "contact", "day", "month",
                 "duration", "campaign", "pdays", "previous", "poutcome", "y"]])


def make_transactions() -> pd.DataFrame:
    """The 904 held-out rows in random order, each with a simulated event time."""
    held_out = pd.read_csv(MODEL_DIR / "test_predictions.csv")["row_id"]
    bank = pd.read_csv(DATA_DIR / "bank.csv", sep=";").rename_axis("row_id").reset_index()
    rows = bank[bank["row_id"].isin(held_out)].sample(frac=1, random_state=SEED).reset_index(drop=True)
    gaps = np.random.RandomState(SEED).exponential(size=len(rows))
    offsets = np.cumsum(gaps) / gaps.sum() * 179.9
    rows.insert(1, "event_time", [START + timedelta(seconds=round(float(s), 3)) for s in offsets])
    return rows


def write_chunk(rows: pd.DataFrame, folder, number: int) -> None:
    """Write one JSON file, then move it into the watched folder in a single step."""
    records = rows.assign(event_time=[t.isoformat() for t in rows["event_time"]]).to_dict("records")
    part = folder.parent / f"{folder.name}_{number:03d}.tmp"
    part.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    part.replace(folder / f"chunk_{number:03d}.json")


def open_stream(ctx, name: str):
    """An empty watched folder and a streaming DataFrame that reads one new file per micro-batch."""
    folder = WORK / name
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    stream = ctx["spark"].readStream.schema(SCHEMA).option("maxFilesPerTrigger", 1).json(folder.as_posix())
    return folder, stream


def feed(folder, chunks, pause: float = 1.0) -> threading.Thread:
    """Drop the chunks into the folder one at a time while the query is running."""
    def work():
        for i, chunk in enumerate(chunks):
            write_chunk(chunk, folder, i)
            time.sleep(pause)
    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    return thread


def run_until_read(query, feeder, expected_rows: int, timeout: float = 120) -> None:
    """Wait for the feeder and for the query to read every row, then stop the query."""
    feeder.join()
    deadline = time.time() + timeout
    while sum(p["numInputRows"] for p in query.recentProgress) < expected_rows and time.time() < deadline:
        time.sleep(0.5)
    query.processAllAvailable()
    query.stop()
    if query.exception():
        raise query.exception()


@question(4, "T1", AGG, "Implement a Spark Streaming application that reads a stream of data simulating real-time bank transactions, with columns such as 'age', 'job', 'balance', 'duration', and 'y', by breaking the bank.csv dataset into smaller chunks.",
          "The rows are cut into nine files of 20 seconds each. A feeder thread drops one file per second into a folder while Spark watches it. "
          "Structured Streaming, the current Spark API, picks up each new file as a micro-batch. bank.csv holds clients, not real "
          "transactions, so this is a simulation.")
def read_stream(ctx):
    ctx["rows"] = make_transactions()
    seconds = (ctx["rows"]["event_time"] - START).dt.total_seconds()
    ctx["chunks"] = [part for _, part in ctx["rows"].groupby((seconds // CHUNK_SECONDS).astype(int))]
    folder, stream = open_stream(ctx, "t1")

    sizes = []

    def show_batch(batch, batch_id):
        batch.persist()
        sizes.append(batch.count())
        if batch_id < 2:
            print(f"micro-batch {batch_id}: {sizes[-1]} transactions")
            batch.select("event_time", "age", "job", "balance", "duration", "y").show(3, truncate=False)
        batch.unpersist()

    print("isStreaming:", stream.isStreaming)
    query = stream.writeStream.foreachBatch(show_batch).trigger(processingTime="500 milliseconds").start()
    run_until_read(query, feed(folder, ctx["chunks"]), len(ctx["rows"]))
    print("rows per micro-batch:", sizes, "total", sum(sizes))


@question(4, "T2", AGG, "Use Spark Streaming to calculate the average account balance and transaction duration, aggregating the data by job category in real-time. Display the aggregated results as they are updated.",
          "A streaming groupBy keeps a running sum and count per job. Complete output mode sends the whole table after every micro-batch. The "
          "output below prints it after the first, the fifth and the last batch, for the five largest jobs. The last line compares the "
          "final table with a normal batch query.")
def running_averages(ctx):
    folder, stream = open_stream(ctx, "t2")
    running = stream.groupBy("job").agg(F.count("*").alias("transactions"), F.round(F.avg("balance"), 1).alias("avg_balance"),
                                        F.round(F.avg("duration"), 1).alias("avg_duration_sec"))
    latest = {}

    def show_update(batch, batch_id):
        table = batch.toPandas().sort_values("transactions", ascending=False)
        latest["table"] = table
        if batch_id in (0, 4, 8):
            print(f"after micro-batch {batch_id + 1} ({table['transactions'].sum()} transactions so far)")
            print(table.head(5).to_string(index=False), "\n")

    query = (running.writeStream.outputMode("complete").foreachBatch(show_update).trigger(processingTime="500 milliseconds").start())
    run_until_read(query, feed(folder, ctx["chunks"]), len(ctx["rows"]))
    batch = ctx["rows"].groupby("job")[["balance", "duration"]].mean()
    final = latest["table"].set_index("job").loc[batch.index]
    gap = max((final["avg_balance"] - batch["balance"]).abs().max(), (final["avg_duration_sec"] - batch["duration"]).abs().max())
    print(f"largest difference between the stream and a batch query: {gap:.3f} (rounding only)")


@question(4, "T3", PRED, "Develop a machine learning model using the historical data from the \"bank.csv\" dataset to predict whether a client will subscribe to a term deposit ('y'). You may choose any classification algorithm.",
          "The project's delivered random forest is loaded from disk. It was trained on 2,713 rows of bank.csv, treated as history. The 904 "
          "rows in the stream were not in that training set, which the code checks.")
def load_model(ctx):
    ctx["model"] = PipelineModel.load(str(MODEL_DIR / "best_model"))
    forest = ctx["model"].stages[-1]
    split = pd.read_csv(MODEL_DIR.parent / "artifacts" / "modeling" / "split_summary.csv").set_index("split")
    print("model:", type(forest).__name__, "| trees:", forest.getNumTrees, "| depth:", forest.getOrDefault("maxDepth"))
    print("training rows:", split.loc["train", "rows"], "| streamed rows:", len(ctx["rows"]))
    ids = pd.read_csv(MODEL_DIR / "test_predictions.csv")["row_id"]
    print("every streamed row belongs to the held-out test split:", set(ctx["rows"]["row_id"]) == set(ids))


@question(4, "T4", PRED, "Integrate the trained model into the Spark Streaming application. Use the model to make real-time predictions as new transaction data is streamed. Ensure that each incoming transaction is accompanied by a prediction of whether the client will subscribe to a term deposit.",
          "A fitted PipelineModel can transform a streaming DataFrame directly. The features come from the same function that was used in training. "
          "Neither y nor duration is used by the model. y is only compared afterwards, to score the predictions.")
def predict_on_stream(ctx):
    from pyspark.ml.functions import vector_to_array

    folder, stream = open_stream(ctx, "t4")
    scored = (ctx["model"].transform(add_features(stream))
              .withColumn("probability_yes", F.round(vector_to_array("probability")[1], 4))
              .withColumn("predicted_y", F.when(vector_to_array("probability")[1] >= THRESHOLD, "yes").otherwise("no"))
              .withColumn("score", vector_to_array("probability")[1])
              .select("row_id", "event_time", "age", "job", "balance", "y", "probability_yes", "predicted_y", "score"))
    parts = []

    def collect(batch, batch_id):
        table = batch.toPandas()
        parts.append(table)
        if batch_id < 2:
            print(f"micro-batch {batch_id}: {len(table)} transactions, {(table['predicted_y'] == 'yes').sum()} predicted yes")
            print(table.drop(columns=["score", "row_id"]).head(5).to_string(index=False), "\n")

    query = scored.writeStream.foreachBatch(collect).trigger(processingTime="500 milliseconds").start()
    run_until_read(query, feed(folder, ctx["chunks"]), len(ctx["rows"]))
    result = pd.concat(parts, ignore_index=True)
    result.drop(columns="score").to_csv(ctx["out_dir"] / "stream_predictions.csv", index=False)
    label = (result["y"] == "yes").astype(int)
    print("transactions scored:", len(result), "| without a prediction:", int(result["predicted_y"].isna().sum()))
    print("stream scores:", {"auc": round(roc_auc_score(label, result["score"]), 4),
                             "pr_auc": round(average_precision_score(label, result["score"]), 4), **_metrics(label, result["score"], THRESHOLD)})
    delivered = json.loads((MODEL_DIR / "model_metadata.json").read_text(encoding="utf-8"))["metrics"]["test"]
    print("saved batch test scores:", {k: delivered[k] for k in ("auc", "pr_auc", "precision", "recall", "f1")})


def windowed(stream, length: str, watermark: str):
    """Count and average balance per event-time window, with late data accepted up to the watermark."""
    return (stream.withWatermark("event_time", watermark).groupBy(F.window("event_time", length))
            .agg(F.count("*").alias("transactions"), F.round(F.avg("balance"), 1).alias("avg_balance"),
                 F.round(F.expr("percentile_approx(balance, 0.5)"), 1).alias("median_balance"), F.max("balance").alias("max_balance"))
            .select(F.date_format("window.start", "HH:mm:ss").alias("start"), F.date_format("window.end", "HH:mm:ss").alias("end"),
                    "transactions", "avg_balance", "median_balance", "max_balance"))


@question(4, "T5", WIN, "Implement window operations in your Spark Streaming application to analyze trends over different time windows (e.g., 10 seconds, 1 minute). Calculate and display the count of transactions and the average balance within these windows.",
          "Two queries read the same stream with tumbling windows of 10 seconds and 1 minute, on event time. The median and maximum are added, "
          "because a single large balance can move the average of a short window.", images=("stream_windows.png",))
def window_trends(ctx):
    tables = {}
    for length in ("10 seconds", "1 minute"):
        name = "win_" + length.replace(" ", "_")
        folder, stream = open_stream(ctx, name)
        query = (windowed(stream, length, "30 seconds").writeStream.outputMode("complete").format("memory").queryName(name)
                 .trigger(processingTime="500 milliseconds").start())
        run_until_read(query, feed(folder, ctx["chunks"], pause=0.6), len(ctx["rows"]))
        tables[length] = ctx["spark"].sql(f"SELECT * FROM {name} ORDER BY start").toPandas()
        tables[length].to_csv(ctx["out_dir"] / f"{name}.csv", index=False)
        print(f"windows of {length}")
        print(tables[length].to_string(index=False), "\n")
    ctx["windows"] = tables
    short = tables["10 seconds"]
    apply_style()
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True)
    top.bar(short["start"], short["transactions"], color=TEAL)
    top.set(title="Transactions per 10-second window", ylabel="Count")
    bottom.plot(short["start"], short["avg_balance"], color=CORAL, marker="o", label="Average")
    bottom.plot(short["start"], short["median_balance"], color=NAVY, marker="o", label="Median")
    bottom.set(title="Balance per 10-second window", ylabel="Euros")
    bottom.legend()
    bottom.tick_params(axis="x", rotation=60)
    fig.tight_layout()
    fig.savefig(ctx["out_dir"] / "stream_windows.png", bbox_inches="tight")
    plt.close(fig)


@question(4, "T6", WIN, "Write a brief analysis of the trends observed in the streaming data. Discuss any interesting patterns or anomalies detected in the transaction count or average balance over the specified windows.",
          "Each 10-second count is compared with what random arrivals would give. The window with the highest average balance is recomputed "
          "without its largest account.")
def analyse_windows(ctx):
    short, long = ctx["windows"]["10 seconds"], ctx["windows"]["1 minute"]
    mean = short["transactions"].mean()
    print(f"10-second windows: count {short['transactions'].min()} to {short['transactions'].max()}, mean {mean:.1f}, "
          f"standard deviation {short['transactions'].std():.1f} (random arrivals would give about {mean ** 0.5:.1f})")
    print(f"average balance: 10-second windows {short['avg_balance'].min():.0f} to {short['avg_balance'].max():.0f}; "
          f"1-minute windows {long['avg_balance'].min():.0f} to {long['avg_balance'].max():.0f}")
    print(f"median balance: 10-second windows {short['median_balance'].min():.0f} to {short['median_balance'].max():.0f}")
    top = short.loc[short["avg_balance"].idxmax()]
    others = (top["avg_balance"] * top["transactions"] - top["max_balance"]) / (top["transactions"] - 1)
    print(f"highest window {top['start']}: average {top['avg_balance']:.0f}, largest single balance {top['max_balance']}, "
          f"average without that client {others:.0f}")


@question(4, "T7", LATE, "Modify your Spark Streaming application to handle late and out-of-order data using watermarking. Explain your approach and how it improves the accuracy of real-time analytics.",
          "Two groups of transactions are held back on purpose: 60 arrive one chunk late, which is up to 40 seconds, and 20 arrive four "
          "chunks late. The query uses 10-second windows on event time and a 40-second watermark. In append mode Spark publishes a window only "
          "once the watermark has passed its end, so a published count is final. The last file holds one heartbeat row, five minutes later, which "
          "moves the watermark past every window. The result is compared with grouping by arrival time, where a late row lands in the "
          "wrong window.", images=("late_data.png",))
def late_data(ctx):
    rows = ctx["rows"].copy()
    rows["chunk"] = ((rows["event_time"] - START).dt.total_seconds() // CHUNK_SECONDS).astype(int)
    order = np.random.RandomState(SEED).permutation(rows.index[rows["chunk"] <= 3])
    late, very_late = order[:60], order[60:80]
    rows["arrival"] = rows["chunk"]
    rows.loc[late, "arrival"] += 1
    rows.loc[very_late, "arrival"] += 4
    chunks = [part.drop(columns=["chunk", "arrival"]) for _, part in rows.groupby("arrival")]
    heartbeat = chunks[-1].tail(1).assign(event_time=START + timedelta(minutes=8))
    chunks.append(heartbeat)

    folder, stream = open_stream(ctx, "t7")
    query = (windowed(stream, "10 seconds", "40 seconds").writeStream.outputMode("append").format("memory").queryName("on_event_time")
             .trigger(processingTime="500 milliseconds").start())
    run_until_read(query, feed(folder, chunks), len(rows) + 1)
    states = [(p["batchId"], p["numInputRows"], p["eventTime"].get("watermark", "")[11:19], p["stateOperators"][0]["numRowsTotal"],
               p["stateOperators"][0]["numRowsDroppedByWatermark"]) for p in query.recentProgress if p["stateOperators"]]
    states = pd.DataFrame(states, columns=["batch", "input_rows", "watermark", "windows_in_state", "windows_rejected_as_late"])
    print(states[(states["input_rows"] > 0) | (states["windows_rejected_as_late"] > 0)].to_string(index=False), "\n")

    def per_window(times):
        return times.dt.floor("10s").dt.strftime("%H:%M:%S").value_counts()

    published = ctx["spark"].sql("SELECT start, transactions FROM on_event_time").toPandas().set_index("start")["transactions"]
    arrival_time = rows["event_time"] + pd.to_timedelta((rows["arrival"] - rows["chunk"]) * CHUNK_SECONDS, unit="s")
    table = pd.DataFrame({"true_count": per_window(rows["event_time"]), "watermarked": published,
                          "by_arrival_time": per_window(arrival_time)}).fillna(0).astype(int).sort_index()
    table.to_csv(ctx["out_dir"] / "late_data_windows.csv")
    print(table.to_string(), "\n")
    print("held back one chunk:", len(late), "| held back four chunks:", len(very_late))
    print("transactions in published windows:", int(table["watermarked"].sum()), "of", len(rows))
    print("sum of absolute count errors: with watermark", int((table["watermarked"] - table["true_count"]).abs().sum()),
          "| by arrival time", int((table["by_arrival_time"] - table["true_count"]).abs().sum()))

    apply_style()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(table.index, table["true_count"], color="#DDE3EA", label="True count")
    ax.plot(table.index, table["watermarked"], color=TEAL, marker="o", label="Event time with watermark")
    ax.plot(table.index, table["by_arrival_time"], color=CORAL, marker="s", label="Grouped by arrival time")
    ax.set(title="Late rows end up in the right window when the watermark covers the delay", ylabel="Transactions")
    ax.set_ylim(0, table.to_numpy().max() * 1.3)
    ax.tick_params(axis="x", rotation=60)
    ax.legend(ncol=3, loc="upper center")
    fig.savefig(ctx["out_dir"] / "late_data.png", bbox_inches="tight")
    plt.close(fig)
    for name in ctx["windows"]:
        ctx["spark"].catalog.dropTempView("win_" + name.replace(" ", "_"))
