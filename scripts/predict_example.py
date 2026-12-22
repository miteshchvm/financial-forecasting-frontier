"""Score new clients with the saved Spark ML pipeline.

Usage
-----
    python scripts/predict_example.py
    python scripts/predict_example.py --csv data/bank.csv --limit 10
    python scripts/predict_example.py --csv new_clients.csv --out new_clients_scored.csv

The input CSV must contain the 16 feature columns from `bank.csv`
(age, job, marital, education, default, balance, housing, loan, contact, day,
month, duration, campaign, pdays, previous, poutcome).  `y` is optional: it is
dropped before scoring.  The saved model is a **pre-call** model: `duration` is
accepted for schema compatibility but is NOT used by the pipeline.

Output: a CSV with `score` (P(subscribe)) and `decision` at the validated
threshold (0.19 by default, read from models/model_metadata.json).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import DATA_DIR, MODEL_DIR, build_spark  # noqa: E402

FEATURES = [
    "age", "job", "marital", "education", "default", "balance", "housing", "loan",
    "contact", "day", "month", "duration", "campaign", "pdays", "previous", "poutcome",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(DATA_DIR / "bank.csv"), help="input CSV (separator ; or , detected)")
    parser.add_argument("--limit", type=int, default=8, help="rows to score (0 = all)")
    parser.add_argument("--out", default=str(ROOT / "models" / "example_predictions.csv"))
    args = parser.parse_args()

    meta = json.loads((MODEL_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    threshold = float(meta["threshold"])

    spark = build_spark("ff-predict-example", master="local[2]", driver_memory="1g")
    try:
        from pyspark.ml import PipelineModel
        from pyspark.ml.functions import vector_to_array
        from modeling import add_features
        import pyspark.sql.functions as F

        raw = spark.read.csv(args.csv, sep=";", header=True, inferSchema=True)
        if "poutcome" not in raw.columns:  # comma-separated fallback
            raw = spark.read.csv(args.csv, sep=",", header=True, inferSchema=True)
        missing = [c for c in FEATURES if c not in raw.columns]
        if missing:
            raise SystemExit(f"Input is missing required columns: {missing}")
        if args.limit and args.limit > 0:
            raw = raw.limit(args.limit)

        # ``y`` is optional for scoring; add_features derives label from it.
        df = raw.withColumn("y", F.lit("unknown")) if "y" not in raw.columns else raw
        df = add_features(df)

        model = PipelineModel.load(str(MODEL_DIR / "best_model"))
        scored = (model.transform(df)
                  .withColumn("score", F.round(vector_to_array("probability")[1], 4))
                  .withColumn("decision", F.when(F.col("score") >= threshold, "prioritise").otherwise("standard"))
                  .select(*[c for c in FEATURES if c in df.columns], "score", "decision"))

        out = scored.toPandas()
        out.to_csv(args.out, index=False)
        print(f"Model: {meta['model']} | threshold: {threshold:.2f}")
        print(f"Scored {len(out)} clients -> {args.out}\n")
        print(out[["age", "job", "month", "poutcome", "score", "decision"]].to_string(index=False))
        print(f"\nPrioritised: {int((out['decision'] == 'prioritise').sum())} / {len(out)} "
              f"({(out['decision'] == 'prioritise').mean():.1%})")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
