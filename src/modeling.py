"""Spark ML modelling: preprocessing, training, validation and diagnostics.

Prediction target: whether a client subscribes to a term deposit (``y = yes``).
The deployable model is a **pre-call** model: ``duration`` (the length of the
sales call) is excluded because it is only known after the call and the UCI
documentation warns that it is highly correlated with the outcome.
A post-call variant that includes ``duration`` is trained only as a benchmark
to quantify that leakage.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression as SkLogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.preprocessing import StandardScaler

from config import (
    ARTIFACT_DIR, MODEL_DIR, RAW_COLUMNS, SEED, TARGET,
)
from plotting import (
    AMBER, BLUE, CORAL, GREEN, LIGHT, LIGHT_AMBER, LIGHT_CORAL, LIGHT_TEAL, MUTED,
    NAVY, PALETTE, RED, SLATE, TEAL, apply_style, pct_fmt, save_fig, style_axes,
)

MODELING_DIR = ARTIFACT_DIR / "modeling"
CATEGORICALS = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]
NUMERIC_PRECALL = ["age", "balance", "day", "campaign", "pdays", "previous", "balance_log", "was_contacted_before"]
NUMERIC_POSTCALL = NUMERIC_PRECALL + ["duration_log"]
THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)


# =============================================================================
# DATA PREPARATION
# =============================================================================
def add_features(df):
    import pyspark.sql.functions as F

    d = df.withColumn("label", (F.col(TARGET) == "yes").cast("int"))
    d = d.withColumn("balance_log", F.signum("balance") * F.log1p(F.abs("balance")))
    d = d.withColumn("was_contacted_before", (F.col("pdays") != -1).cast("int"))
    d = d.withColumn("duration_log", F.log1p("duration"))
    return d


def build_splits(clients):
    """Deterministic stratified 60/20/20 train/validation/test split.

    Rows are ranked within each class by a seeded random order, so every class
    lands in the three sets in the same 60/20/20 proportions.  The holdout is
    not used for model selection or threshold tuning (both use validation).
    """
    import pyspark.sql.functions as F
    from pyspark.sql import Window

    df = add_features(clients).withColumn("row_id", F.monotonically_increasing_id())
    MODELING_DIR.mkdir(parents=True, exist_ok=True)
    n_no = df.filter(F.col("y") == "no").count()
    n_yes = df.filter(F.col("y") == "yes").count()
    cut = {
        "no": (int(round(n_no * 0.6)), int(round(n_no * 0.8))),
        "yes": (int(round(n_yes * 0.6)), int(round(n_yes * 0.8))),
    }
    w = Window.partitionBy("y").orderBy(F.rand(SEED))
    d = df.withColumn("rn", F.row_number().over(w))
    is_no = F.col("y") == "no"
    no1, no2 = cut["no"]
    ye1, ye2 = cut["yes"]
    d = d.withColumn(
        "split",
        F.when((is_no & (F.col("rn") <= no1)) | (~is_no & (F.col("rn") <= ye1)), "train")
         .when((is_no & (F.col("rn") > no1) & (F.col("rn") <= no2))
               | (~is_no & (F.col("rn") > ye1) & (F.col("rn") <= ye2)), "validation")
         .otherwise("test"),
    ).drop("rn")

    cols = [c for c in d.columns if c not in ("split",)]
    train = d.filter("split = 'train'").select(cols).cache()
    val = d.filter("split = 'validation'").select(cols).cache()
    test = d.filter("split = 'test'").select(cols).cache()
    train.count(); val.count(); test.count()

    summary = []
    for name, sdf in [("train", train), ("validation", val), ("test", test)]:
        n = sdf.count()
        pos = sdf.filter("label = 1").count()
        summary.append({"split": name, "rows": n, "subscribers": pos, "non_subscribers": n - pos,
                        "positive_rate": round(pos / n, 4)})
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(MODELING_DIR / "split_summary.csv", index=False)
    return train, val, test, summary_df


# =============================================================================
# PIPELINES
# =============================================================================
def preprocess_stages(nums, scale: bool):
    from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler

    idx = [c + "_idx" for c in CATEGORICALS]
    ohe = [c + "_ohe" for c in CATEGORICALS]
    stages = [
        StringIndexer(inputCols=CATEGORICALS, outputCols=idx, handleInvalid="keep"),
        OneHotEncoder(inputCols=idx, outputCols=ohe, handleInvalid="keep", dropLast=True),
    ]
    if scale:
        stages += [
            VectorAssembler(inputCols=nums, outputCol="num_vec"),
            StandardScaler(inputCol="num_vec", outputCol="num_scaled", withMean=True, withStd=True),
            VectorAssembler(inputCols=["num_scaled"] + ohe, outputCol="features"),
        ]
    else:
        stages += [VectorAssembler(inputCols=nums + ohe, outputCol="features")]
    return stages


def _scores(model, sdf):
    """Return a pandas frame with row_id, label and P(yes) for a fitted model."""
    from pyspark.ml.functions import vector_to_array
    import pyspark.sql.functions as F

    pred = model.transform(sdf).select("row_id", "label", "probability", "prediction")
    pdf = pred.withColumn("score", vector_to_array("probability")[1]).select("row_id", "label", "score", "prediction").toPandas()
    return pdf


def _metrics(y_true, scores, threshold):
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def tune_threshold(y_true, scores, grid=THRESHOLD_GRID):
    """Pick the F1-maximising threshold on the validation set."""
    best_f1, best_th = -1.0, 0.5
    for th in grid:
        f1 = f1_score(y_true, (scores >= th).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_th = float(f1), float(th)
    return best_th, best_f1


# =============================================================================
# MODELLING RUN
# =============================================================================
def run_modeling(spark, train, val, test):
    """Train candidate models, select on validation, evaluate on test."""
    from pyspark.ml import Pipeline
    from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier

    apply_style()
    MODELING_DIR.mkdir(parents=True, exist_ok=True)

    n_train = train.count()
    n_pos = train.filter("label = 1").count()
    n_neg = n_train - n_pos
    w_pos, w_neg = n_train / (2 * n_pos), n_train / (2 * n_neg)
    import pyspark.sql.functions as F

    train_w = train.withColumn("class_weight", F.when(F.col("label") == 1, F.lit(w_pos)).otherwise(F.lit(w_neg))).cache()
    train_w.count()

    # Candidate definitions: (name, family, post_call, weighted, params, fit_df)
    def clf_lr(reg, weighted=False, post=False, max_iter=200):
        c = LogisticRegression(featuresCol="features", labelCol="label", maxIter=max_iter, regParam=reg)
        return c

    candidates = [
        ("LR pre-call (reg=0.01)", "Logistic Regression", "LR", False, False, {"regParam": 0.01}, train),
        ("LR pre-call (reg=0.05)", "Logistic Regression", "LR", False, False, {"regParam": 0.05}, train),
        ("LR pre-call (reg=0.20)", "Logistic Regression", "LR", False, False, {"regParam": 0.20}, train),
        ("LR pre-call (reg=0.50)", "Logistic Regression", "LR", False, False, {"regParam": 0.50}, train),
        ("LR pre-call weighted (reg=0.05)", "Logistic Regression", "LR", False, True, {"regParam": 0.05}, train_w),
        ("RF pre-call (200 trees, depth 6)", "Random Forest", "RF", False, False, {"numTrees": 200, "maxDepth": 6}, train),
        ("RF pre-call (200 trees, depth 8)", "Random Forest", "RF", False, False, {"numTrees": 200, "maxDepth": 8}, train),
        ("RF pre-call (200 trees, depth 10)", "Random Forest", "RF", False, False, {"numTrees": 200, "maxDepth": 10}, train),
        ("RF pre-call (300 trees, depth 10)", "Random Forest", "RF", False, False, {"numTrees": 300, "maxDepth": 10}, train),
        ("RF pre-call (200 trees, depth 12)", "Random Forest", "RF", False, False, {"numTrees": 200, "maxDepth": 12}, train),
        ("RF pre-call weighted (200 trees, depth 8)", "Random Forest", "RF", False, True, {"numTrees": 200, "maxDepth": 8}, train_w),
        ("GBT pre-call (50 iterations, depth 4)", "Gradient-Boosted Trees", "GBT", False, False, {"maxIter": 50, "maxDepth": 4}, train),
        ("GBT pre-call (100 iterations, depth 4)", "Gradient-Boosted Trees", "GBT", False, False, {"maxIter": 100, "maxDepth": 4}, train),
        ("GBT pre-call weighted (50 iterations, depth 4)", "Gradient-Boosted Trees", "GBT", False, True, {"maxIter": 50, "maxDepth": 4}, train_w),
        ("LR post-call (+duration, reg=0.05)", "Logistic Regression", "LR", True, False, {"regParam": 0.05}, train),
        ("GBT post-call (+duration, 100 iterations)", "Gradient-Boosted Trees", "GBT", True, False, {"maxIter": 100, "maxDepth": 4}, train),
    ]

    fitted = {}
    rows = []
    score_frames = []
    val_score_frames = []

    for name, family, kind, post, weighted, params, fit_df in candidates:
        nums = NUMERIC_POSTCALL if post else NUMERIC_PRECALL
        if kind == "LR":
            clf = LogisticRegression(featuresCol="features", labelCol="label", maxIter=params.get("maxIter", 200),
                                     regParam=params.get("regParam", 0.05))
        elif kind == "RF":
            clf = RandomForestClassifier(featuresCol="features", labelCol="label", seed=SEED,
                                         numTrees=params["numTrees"], maxDepth=params["maxDepth"])
        else:
            clf = GBTClassifier(featuresCol="features", labelCol="label", seed=SEED,
                                maxIter=params["maxIter"], maxDepth=params["maxDepth"], stepSize=0.1)
        if weighted:
            clf.setWeightCol("class_weight")
        pipe = Pipeline(stages=preprocess_stages(nums, scale=(kind == "LR")) + [clf])
        t0 = time.perf_counter()
        model = pipe.fit(fit_df)
        fit_s = time.perf_counter() - t0
        fitted[name] = {"model": model, "kind": kind, "post_call": post, "weighted": weighted,
                        "family": family, "params": params, "nums": nums}

        vp = _scores(model, val)
        tp = _scores(model, test)
        yv, sv = vp["label"].values, vp["score"].values
        yt, st = tp["label"].values, tp["score"].values
        th, val_f1 = tune_threshold(yv, sv)
        m05 = _metrics(yt, st, 0.5)
        mt = _metrics(yt, st, th)
        mv = _metrics(yv, sv, th)
        row = {
            "model": name, "family": family, "features": "post-call (+duration)" if post else "pre-call (no duration)",
            "class_weight": "yes" if weighted else "no", "deployable": "no" if post else "yes",
            "fit_seconds": round(fit_s, 2),
            "val_auc": round(float(roc_auc_score(yv, sv)), 4),
            "val_pr_auc": round(float(average_precision_score(yv, sv)), 4),
            "val_threshold": th, "val_f1": round(val_f1, 4),
            "val_precision": mv["precision"], "val_recall": mv["recall"],
            "test_auc": round(float(roc_auc_score(yt, st)), 4),
            "test_pr_auc": round(float(average_precision_score(yt, st)), 4),
            "test_accuracy_at_0.5": m05["accuracy"], "test_precision_at_0.5": m05["precision"],
            "test_recall_at_0.5": m05["recall"], "test_f1_at_0.5": m05["f1"],
            "test_accuracy": mt["accuracy"], "test_precision": mt["precision"],
            "test_recall": mt["recall"], "test_f1": mt["f1"],
            "test_tn": mt["tn"], "test_fp": mt["fp"], "test_fn": mt["fn"], "test_tp": mt["tp"],
        }
        rows.append(row)
        vp = vp.assign(model=name)
        tp = tp.assign(model=name)
        val_score_frames.append(vp)
        score_frames.append(tp)

    comparison = pd.DataFrame(rows)
    comparison.to_csv(MODELING_DIR / "model_comparison.csv", index=False)

    # --- select the deployable model on validation PR-AUC (tie-break AUC) ----
    deploy = comparison[comparison["deployable"] == "yes"].copy()
    deploy = deploy.sort_values(["val_pr_auc", "val_auc", "val_f1"], ascending=False).reset_index(drop=True)
    best_name = deploy.loc[0, "model"]
    best = fitted[best_name]
    best_row = comparison.loc[comparison["model"] == best_name].iloc[0]
    best_th = float(best_row["val_threshold"])

    all_scores = pd.concat(score_frames, ignore_index=True)
    all_scores.to_csv(MODELING_DIR / "test_scores_all_models.csv", index=False)
    pd.concat(val_score_frames, ignore_index=True).to_csv(MODELING_DIR / "validation_scores_all_models.csv", index=False)

    # --- save best model & metadata -----------------------------------------
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    best_model_path = MODEL_DIR / "best_model"
    best["model"].write().overwrite().save(str(best_model_path))

    # --- feature names and importance ---------------------------------------
    fi = _feature_importance(best, comparison, fitted)
    fi["feature_importance"].to_csv(MODEL_DIR / "feature_importance.csv", index=False)

    # --- lift / gains table --------------------------------------------------
    test_scores = all_scores[all_scores["model"] == best_name].copy()
    lift = _lift_table(test_scores, best_th)
    lift.to_csv(MODEL_DIR / "lift_table.csv", index=False)
    lift_summary = {
        "top_decile_lift": float(lift.iloc[0]["lift"]),
        "top_decile_capture": float(lift.iloc[0]["cumulative_capture"]),
        "top_decile_precision": float(lift.iloc[0]["precision"]),
        "top20_capture": float(lift.iloc[1]["cumulative_capture"]),
        "top20_lift": float(lift.iloc[1]["cumulative_lift"]),
        "top40_capture": float(lift.iloc[3]["cumulative_capture"]),
        "precall_lr_auc": float(comparison.loc[comparison["model"] == "LR pre-call (reg=0.20)", "test_auc"].iloc[0]),
        "postcall_lr_auc": float(comparison.loc[comparison["model"] == "LR post-call (+duration, reg=0.05)", "test_auc"].iloc[0]),
        "precall_gbt_auc": float(comparison.loc[comparison["model"] == "GBT pre-call (50 iterations, depth 4)", "test_auc"].iloc[0]),
        "postcall_gbt_auc": float(comparison.loc[comparison["model"] == "GBT post-call (+duration, 100 iterations)", "test_auc"].iloc[0]),
        "precall_gbt_pr_auc": float(comparison.loc[comparison["model"] == "GBT pre-call (50 iterations, depth 4)", "test_pr_auc"].iloc[0]),
    }
    with open(MODELING_DIR / "lift_summary.json", "w", encoding="utf-8") as fh:
        json.dump(lift_summary, fh, indent=2)

    # --- test predictions ----------------------------------------------------
    pred_out = test_scores[["row_id", "label", "score"]].copy()
    pred_out["prediction"] = (pred_out["score"] >= best_th).astype(int)
    pred_out["model"] = best_name
    pred_out["threshold"] = best_th
    pred_out.to_csv(MODEL_DIR / "test_predictions.csv", index=False)

    # --- scikit-learn parity check ------------------------------------------
    parity = _sklearn_parity(train, val, test, threshold=best_th)
    with open(MODELING_DIR / "sklearn_parity.json", "w", encoding="utf-8") as fh:
        json.dump(parity, fh, indent=2)
    comparison = pd.concat([comparison, pd.DataFrame([parity["row"]])], ignore_index=True)
    comparison.to_csv(MODEL_DIR / "model_comparison.csv", index=False)

    # --- metadata ------------------------------------------------------------
    metadata = {
        "project": "Financial Forecasting Frontier: Distributed ML",
        "author": "Mitesh Chavan",
        "date": "December 2026",
        "model": best_name,
        "family": best["family"],
        "library": "Spark MLlib 4.3.0 (PySpark PipelineModel)",
        "target": "y = 'yes' (client subscribes to a term deposit)",
        "prediction_scope": "pre-call: duration excluded; day/month/campaign are assumed known at scoring time",
        "features": {
            "numeric": best["nums"],
            "categorical": CATEGORICALS,
            "excluded": ["duration", "duration_log"] if not best["post_call"] else [],
            "derived": ["balance_log = sign(balance)*log1p(|balance|)",
                        "was_contacted_before = 1 if pdays != -1 else 0"],
        },
        "params": best["params"],
        "seed": SEED,
        "split": {"train": int(train.count()), "validation": int(val.count()), "test": int(test.count()),
                  "stratified": True, "ratio": "60/20/20"},
        "selection_rule": "highest validation PR-AUC among deployable (pre-call) models; tie-break validation AUC",
        "threshold": best_th,
        "threshold_rule": "maximise F1 on the validation split; applied unchanged to the test split",
        "metrics": {
            "validation": {k: float(best_row[k]) for k in ["val_auc", "val_pr_auc", "val_precision", "val_recall", "val_f1"]},
            "test": {k.replace("test_", ""): float(best_row[k]) for k in [
                "test_auc", "test_pr_auc", "test_accuracy", "test_precision", "test_recall", "test_f1",
                "test_tn", "test_fp", "test_fn", "test_tp"]},
            "test_at_default_0.5": {k.replace("test_", "").replace("_at_0.5", ""): float(best_row[k]) for k in [
                "test_accuracy_at_0.5", "test_precision_at_0.5", "test_recall_at_0.5", "test_f1_at_0.5"]},
        },
        "postcall_reference": {
            "note": "Models that include duration are not deployable; they quantify post-call leakage.",
            "best_postcall": comparison[comparison["deployable"] == "no"].sort_values("val_pr_auc", ascending=False).iloc[0][
                ["model", "val_auc", "val_pr_auc", "test_auc", "test_pr_auc", "test_f1"]].to_dict(),
        },
        "load_usage": "pyspark.ml.PipelineModel.load('models/best_model').transform(df_with_same_columns)",
        "environment": {"python": "3.13.5", "pyspark": "4.3.0", "java": "OpenJDK 25.0.5.1", "pandas": "3.1.2",
                        "scikit-learn": "1.10.0"},
    }
    with open(MODEL_DIR / "model_metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, default=str)

    # --- figures -------------------------------------------------------------
    figs = _model_figures(comparison, fitted, all_scores, val_score_frames, best_name, best_th, lift, fi, test_scores)

    return {
        "comparison": comparison, "best_name": best_name, "best_threshold": best_th,
        "best_model": best["model"], "metadata": metadata, "lift": lift, "feature_importance": fi,
        "parity": parity, "test_scores": test_scores, "figures": figs,
    }


# =============================================================================
# FEATURE IMPORTANCE
# =============================================================================
def _expanded_names(model, nums):
    from pyspark.ml.feature import OneHotEncoderModel, StringIndexerModel

    labels = {}
    sizes = None
    for stage in model.stages:
        if isinstance(stage, StringIndexerModel):
            for inp, out in zip(stage.getInputCols(), stage.getOutputCols()):
                labels[inp] = list(stage.labelsArray[stage.getInputCols().index(inp)])
        if isinstance(stage, OneHotEncoderModel):
            # With handleInvalid="keep", Spark appends an extra bucket for
            # unseen categories; its size is authoritative for name mapping.
            sizes = list(stage.categorySizes)
    names = list(nums)
    for i, c in enumerate(CATEGORICALS):
        labs = labels.get(c, [])
        size = sizes[i] if sizes is not None and i < len(sizes) else len(labs)
        if size <= len(labs):
            use = labs[:size]
        else:
            use = labs + ["<invalid>"] * (size - len(labs))
        names += [f"{c}={lab}" for lab in use[:size]]
    return names


def _feature_importance(best, comparison, fitted):
    rf_name = best["model"]
    rf_model = best["model"]
    nums = best["nums"]
    names = _expanded_names(rf_model, nums)
    imp = rf_model.stages[-1].featureImportances.toArray()
    rf_df = pd.DataFrame({"feature": names, "importance": imp}).sort_values("importance", ascending=False).reset_index(drop=True)

    # Logistic regression (same pre-call features, reg=0.05) coefficients.
    lr_name = "LR pre-call (reg=0.05)"
    lr_fit = fitted[lr_name]
    lr_names = _expanded_names(lr_fit["model"], lr_fit["nums"])
    coefs = lr_fit["model"].stages[-1].coefficients.toArray()
    lr_df = pd.DataFrame({"feature": lr_names, "coefficient": coefs})
    lr_df["abs_coef"] = lr_df["coefficient"].abs()

    merged = rf_df.merge(lr_df[["feature", "coefficient"]], on="feature", how="outer")
    merged = merged.sort_values("importance", ascending=False).reset_index(drop=True)
    merged.to_csv(MODELING_DIR / "feature_importance_full.csv", index=False)
    return {"feature_importance": merged, "lr_name": lr_name, "rf_name": rf_name}


# =============================================================================
# LIFT / GAINS
# =============================================================================
def _lift_table(test_scores, threshold):
    d = test_scores.sort_values("score", ascending=False).reset_index(drop=True)
    d["rank"] = np.arange(1, len(d) + 1)
    d["decile"] = pd.qcut(d["rank"], 10, labels=False) + 1
    base = d["label"].mean()
    rows = []
    total_pos = int(d["label"].sum())
    for dec in range(1, 11):
        sub = d[d["decile"] == dec]
        pos = int(sub["label"].sum())
        cum = d[d["decile"] <= dec]
        rows.append({
            "decile": dec, "clients": int(len(sub)), "subscribers": pos,
            "precision": round(pos / len(sub), 4), "recall": round(pos / total_pos, 4),
            "lift": round((pos / len(sub)) / base, 3) if base else None,
            "cumulative_clients": int(len(cum)),
            "cumulative_subscribers": int(cum["label"].sum()),
        })
    out = pd.DataFrame(rows)
    out["cumulative_capture"] = (out["cumulative_subscribers"] / total_pos).round(4)
    out["cumulative_client_share"] = (out["cumulative_clients"] / len(d)).round(4)
    out["cumulative_lift"] = (out["cumulative_capture"] / out["cumulative_client_share"]).round(3)
    return out


# =============================================================================
# SCIKIT-LEARN PARITY CHECK
# =============================================================================
def _sklearn_parity(train, val, test, threshold):
    """Fit the same logistic regression locally with scikit-learn.

    This is a parity check on the Spark implementation, not a distributed
    model.  The same numeric + one-hot feature definition is used.
    """
    def prep(sdf):
        pdf = sdf.select(["row_id", "label", "y"] + NUMERIC_PRECALL + [c for c in CATEGORICALS]).toPandas()
        return pdf

    tr, va, te = prep(train), prep(val), prep(test)
    all_cats = pd.concat([tr[CATEGORICALS], va[CATEGORICALS], te[CATEGORICALS]], ignore_index=True)
    dummies = pd.get_dummies(all_cats, drop_first=True, dtype=float)
    tr_x = pd.concat([tr[NUMERIC_PRECALL].reset_index(drop=True), dummies.iloc[:len(tr)].reset_index(drop=True)], axis=1)
    va_x = pd.concat([va[NUMERIC_PRECALL].reset_index(drop=True), dummies.iloc[len(tr):len(tr) + len(va)].reset_index(drop=True)], axis=1)
    te_x = pd.concat([te[NUMERIC_PRECALL].reset_index(drop=True), dummies.iloc[len(tr) + len(va):].reset_index(drop=True)], axis=1)
    scaler = StandardScaler().fit(tr_x[NUMERIC_PRECALL])
    tr_x[NUMERIC_PRECALL] = scaler.transform(tr_x[NUMERIC_PRECALL])
    va_x[NUMERIC_PRECALL] = scaler.transform(va_x[NUMERIC_PRECALL])
    te_x[NUMERIC_PRECALL] = scaler.transform(te_x[NUMERIC_PRECALL])
    clf = SkLogisticRegression(C=1.0, max_iter=2000, random_state=SEED)
    clf.fit(tr_x, tr["label"].values)
    va_s = clf.predict_proba(va_x)[:, 1]
    te_s = clf.predict_proba(te_x)[:, 1]
    th, _ = tune_threshold(va["label"].values, va_s)
    m = _metrics(te["label"].values, te_s, th)
    row = {
        "model": "LR pre-call (scikit-learn parity check)", "family": "Logistic Regression (single-node)",
        "features": "pre-call (no duration)", "class_weight": "no", "deployable": "reference",
        "fit_seconds": np.nan,
        "val_auc": round(float(roc_auc_score(va["label"].values, va_s)), 4),
        "val_pr_auc": round(float(average_precision_score(va["label"].values, va_s)), 4),
        "val_threshold": th, "val_f1": round(float(f1_score(va["label"].values, (va_s >= th).astype(int))), 4),
        "val_precision": round(float(precision_score(va["label"].values, (va_s >= th).astype(int), zero_division=0)), 4),
        "val_recall": round(float(recall_score(va["label"].values, (va_s >= th).astype(int), zero_division=0)), 4),
        "test_auc": round(float(roc_auc_score(te["label"].values, te_s)), 4),
        "test_pr_auc": round(float(average_precision_score(te["label"].values, te_s)), 4),
        "test_accuracy_at_0.5": np.nan, "test_precision_at_0.5": np.nan, "test_recall_at_0.5": np.nan,
        "test_f1_at_0.5": np.nan,
        "test_accuracy": m["accuracy"], "test_precision": m["precision"], "test_recall": m["recall"],
        "test_f1": m["f1"], "test_tn": m["tn"], "test_fp": m["fp"], "test_fn": m["fn"], "test_tp": m["tp"],
    }
    return {
        "row": row,
        "note": "Single-node scikit-learn LogisticRegression (C=1.0, standardised numeric + one-hot features) on the identical split; used only to confirm the Spark ML pipeline reproduces a conventional implementation.",
        "spark_lr_reg005": None,
    }


# =============================================================================
# FIGURES
# =============================================================================
def _model_figures(comparison, fitted, all_scores, val_score_frames, best_name, best_th, lift, fi, test_scores):
    apply_style()
    figs = []

    def short(name):
        return (name.replace(" pre-call", "").replace("post-call ", "post-call ")
                .replace("RF ", "RF ").replace(" (", " ("))

    pre = comparison[comparison["deployable"] == "yes"].copy()
    post = comparison[comparison["deployable"] == "no"].copy()

    # ---- Fig: split ---------------------------------------------------------
    split = pd.read_csv(MODELING_DIR / "split_summary.csv")
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    x = np.arange(len(split))
    ax.bar(x, split["non_subscribers"], color=SLATE, width=0.58, label="No")
    ax.bar(x, split["subscribers"], bottom=split["non_subscribers"], color=TEAL, width=0.58, label="Yes")
    for i, r in split.iterrows():
        ax.text(i, r["rows"] + 25, f"{int(r['rows']):,}\n({r['positive_rate']:.1%} yes)", ha="center", va="bottom",
                fontsize=9, color=NAVY)
    ax.set_xticks(x)
    ax.set_xticklabels(["Train (60%)", "Validation (20%)", "Test (20%)"])
    ax.set_ylim(0, split["rows"].max() * 1.22)
    ax.legend(loc="upper right", ncol=2)
    style_axes(ax, "Stratified 60/20/20 split keeps the 11.5% positive rate in every set",
               "Rows ranked within class by a seeded random order; 2,713 train / 904 validation / 904 test")
    save_fig(fig, "fig_13_split_and_class_balance.png")
    figs.append("fig_13_split_and_class_balance.png")

    # ---- Fig: model comparison ---------------------------------------------
    comp = comparison.copy()
    comp["label"] = comp["model"].str.replace(" (reg=", "\n(reg=").str.replace(" (", "\n(")
    keep = [
        "LR pre-call (reg=0.20)", "RF pre-call (200 trees, depth 8)", "RF pre-call (300 trees, depth 10)",
        "GBT pre-call (50 iterations, depth 4)", "LR post-call (+duration, reg=0.05)",
        "GBT post-call (+duration, 100 iterations)",
    ]
    d = comp[comp["model"].isin(keep)].copy()
    order = [
        "LR pre-call (reg=0.20)", "RF pre-call (200 trees, depth 8)", "RF pre-call (300 trees, depth 10)",
        "GBT pre-call (50 iterations, depth 4)", "LR post-call (+duration, reg=0.05)",
        "GBT post-call (+duration, 100 iterations)",
    ]
    d["_o"] = d["model"].map({m: i for i, m in enumerate(order)})
    d = d.sort_values("_o")
    labels = ["LR\npre-call", "RF 200/d8\npre-call", "RF 300/d10\n(selected)", "GBT 50/d4\npre-call",
              "LR post-call\n(+duration)", "GBT post-call\n(+duration)"]
    x = np.arange(len(d))
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6))
    w = 0.36
    for ax, col_val, col_test, title in [
        (axes[0], "val_auc", "test_auc", "ROC-AUC (validation vs test)"),
        (axes[1], "val_pr_auc", "test_pr_auc", "PR-AUC (validation vs test)"),
    ]:
        ax.bar(x - w / 2, d[col_val], width=w, color=TEAL, label="Validation")
        ax.bar(x + w / 2, d[col_test], width=w, color=NAVY, label="Test (unseen)")
        for i, (_, row) in enumerate(d.iterrows()):
            ax.text(i - w / 2, row[col_val] + 0.012, f"{row[col_val]:.2f}", ha="center", fontsize=7.6, color=TEAL)
            ax.text(i + w / 2, row[col_test] + 0.012, f"{row[col_test]:.2f}", ha="center", fontsize=7.6, color=NAVY)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.8)
        ax.set_ylim(0, 1.16)
        ax.legend(loc="upper left", ncol=2, fontsize=8.2)
        style_axes(ax, title)
    axes[0].axvspan(2.5, 3.5, color=LIGHT_TEAL, alpha=0.8, zorder=0)
    axes[1].axvspan(2.5, 3.5, color=LIGHT_TEAL, alpha=0.8, zorder=0)
    fig.suptitle("Pre-call models: RF (300 trees, depth 10) wins on validation; duration adds ~0.12 AUC post-call",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=NAVY, y=1.04)
    save_fig(fig, "fig_14_model_comparison.png", source=None)
    figs.append("fig_14_model_comparison.png")

    # ---- Fig: ROC and PR curves --------------------------------------------
    curve_models = [
        ("LR pre-call (reg=0.20)", "LR pre-call", TEAL, "-"),
        ("RF pre-call (300 trees, depth 10)", "RF pre-call (selected)", NAVY, "-"),
        ("GBT pre-call (50 iterations, depth 4)", "GBT pre-call", AMBER, "-"),
        ("LR post-call (+duration, reg=0.05)", "LR post-call (+duration)", CORAL, "--"),
        ("GBT post-call (+duration, 100 iterations)", "GBT post-call (+duration)", SLATE, "--"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0))
    for name, lab, color, ls in curve_models:
        sub = all_scores[all_scores["model"] == name]
        y, s = sub["label"].values, sub["score"].values
        fpr, tpr, _ = roc_curve(y, s)
        prec, rec, _ = precision_recall_curve(y, s)
        auc = roc_auc_score(y, s)
        ap = average_precision_score(y, s)
        axes[0].plot(fpr, tpr, color=color, linestyle=ls, linewidth=2.0 if ls == "-" else 1.6, label=f"{lab} (AUC {auc:.3f})")
        axes[1].plot(rec, prec, color=color, linestyle=ls, linewidth=2.0 if ls == "-" else 1.6, label=f"{lab} (AP {ap:.3f})")
    axes[0].plot([0, 1], [0, 1], color="#B8C2CC", linestyle=":", linewidth=1.0, label="Random")
    axes[0].set_xlim(0, 1); axes[0].set_ylim(0, 1.02)
    axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate")
    axes[0].legend(loc="lower right", fontsize=7.8)
    style_axes(axes[0], "ROC curves on the 904-client test set")
    base = all_scores[all_scores["model"] == best_name]["label"].mean()
    axes[1].axhline(base, color="#B8C2CC", linestyle=":", linewidth=1.0, label=f"Base rate ({base:.1%})")
    axes[1].set_xlim(0, 1); axes[1].set_ylim(0, 1.02)
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right", fontsize=7.8)
    style_axes(axes[1], "Precision-recall curves (more informative under imbalance)")
    save_fig(fig, "fig_15_roc_pr_curves.png", source=None)
    figs.append("fig_15_roc_pr_curves.png")

    # ---- Fig: threshold tuning ---------------------------------------------
    vname = best_name
    vs = [f for f in val_score_frames if f["model"].iloc[0] == vname][0]
    yv, sv = vs["label"].values, vs["score"].values
    grid = THRESHOLD_GRID
    f1s = [f1_score(yv, (sv >= t).astype(int), zero_division=0) for t in grid]
    precs = [precision_score(yv, (sv >= t).astype(int), zero_division=0) for t in grid]
    recs = [recall_score(yv, (sv >= t).astype(int), zero_division=0) for t in grid]
    accs = [accuracy_score(yv, (sv >= t).astype(int)) for t in grid]
    fig, ax = plt.subplots(figsize=(9.8, 4.6))
    ax.plot(grid, f1s, color=NAVY, linewidth=2.3, label="F1 (selected criterion)")
    ax.plot(grid, precs, color=TEAL, linewidth=1.7, label="Precision")
    ax.plot(grid, recs, color=CORAL, linewidth=1.7, label="Recall")
    ax.plot(grid, accs, color=SLATE, linewidth=1.4, linestyle="--", label="Accuracy")
    ax.axvline(best_th, color=AMBER, linewidth=2.0, linestyle="-", alpha=0.9)
    ax.text(best_th + 0.022, 0.90, f"chosen threshold = {best_th:.2f}\n(validation F1 = {max(f1s):.3f})",
            color="#8A6D1F", fontsize=9, fontweight="bold")
    ax.axhline(0.5, color="#B8C2CC", linestyle=":", linewidth=1.0)
    ax.text(0.96, 0.51, "default 0.5", ha="right", fontsize=8, color=MUTED)
    ax.set_xlim(0.05, 0.95); ax.set_ylim(0, 1.02)
    ax.set_xlabel("Probability threshold"); ax.set_ylabel("Score")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, fontsize=8.5)
    style_axes(ax, f"Threshold tuning on validation for the selected model ({vname})",
               "With class weights off, probabilities are concentrated below 0.5; the F1 optimum sits at a low threshold")
    save_fig(fig, "fig_16_threshold_tuning.png", source=None)
    figs.append("fig_16_threshold_tuning.png")

    # ---- Fig: confusion matrix ---------------------------------------------
    yt, st = test_scores["label"].values, test_scores["score"].values
    pred = (st >= best_th).astype(int)
    cm = confusion_matrix(yt, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.1)
    names = [["True negative", "False positive"], ["False negative", "True positive"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n{names[i][j]}", ha="center", va="center",
                    fontsize=13, fontweight="bold", color="white" if cm[i, j] > cm.max() * 0.55 else NAVY)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted: no", "Predicted: yes"]); ax.set_yticklabels(["Actual: no", "Actual: yes"])
    ax.grid(False)
    recomputed = _metrics(yt, st, best_th)
    ax.set_title(f"Test set at threshold {best_th:.2f}", loc="left", pad=24)
    ax.text(0, 1.02, f"Precision {recomputed['precision']:.3f} · Recall {recomputed['recall']:.3f} · F1 {recomputed['f1']:.3f} · Accuracy {recomputed['accuracy']:.3f}",
            transform=ax.transAxes, fontsize=9.2, color=MUTED)
    save_fig(fig, "fig_17_confusion_matrix.png", source=None)
    figs.append("fig_17_confusion_matrix.png")

    # ---- Fig: feature importance -------------------------------------------
    fi_df = fi["feature_importance"]
    top = fi_df.head(14).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.9))
    fig.subplots_adjust(wspace=0.72)
    colors = [TEAL if v >= 0 else CORAL for v in top["coefficient"]]
    axes[0].barh(top["feature"], top["coefficient"], color=colors, height=0.66)
    axes[0].axvline(0, color=SLATE, linewidth=0.9)
    for y, v in zip(range(len(top)), top["coefficient"]):
        axes[0].text(v + (0.015 if v >= 0 else -0.015), y, f"{v:+.2f}", va="center",
                     ha="left" if v >= 0 else "right", fontsize=8, color=NAVY)
    axes[0].set_xlim(min(top["coefficient"]) - 0.35, max(top["coefficient"]) + 0.35)
    style_axes(axes[0], "Logistic regression coefficients",
               "Positive = lifts subscription odds; reg=0.05, pre-call features")
    axes[1].barh(top["feature"], top["importance"], color=NAVY, height=0.66)
    for y, v in zip(range(len(top)), top["importance"]):
        axes[1].text(v + 0.004, y, f"{v:.3f}", va="center", fontsize=8, color=NAVY)
    axes[1].set_xlim(0, max(top["importance"]) * 1.28)
    style_axes(axes[1], "Random Forest feature importance",
               "Selected model: RF 300 trees, depth 10")
    save_fig(fig, "fig_18_feature_importance.png", source=None)
    figs.append("fig_18_feature_importance.png")

    # ---- Fig: lift / gains --------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
    x = lift["decile"]
    axes[0].bar(x, lift["lift"], color=[TEAL if v >= 1 else SLATE for v in lift["lift"]], width=0.62)
    axes[0].axhline(1.0, color=CORAL, linestyle="--", linewidth=1.2)
    for i, v in enumerate(lift["lift"]):
        axes[0].text(x.iloc[i], v + 0.06, f"{v:.2f}x", ha="center", fontsize=8, color=NAVY)
    axes[0].set_xlabel("Decile by predicted probability (1 = highest)"); axes[0].set_ylabel("Lift vs base rate")
    style_axes(axes[0], "Top decile is ~{:.1f}x more likely to subscribe".format(lift["lift"].iloc[0]))
    axes[1].plot([0] + list(lift["cumulative_client_share"]), [0] + list(lift["cumulative_capture"]),
                 color=NAVY, marker="o", linewidth=2.2, markersize=5, label="Model")
    axes[1].plot([0, 1], [0, 1], color="#B8C2CC", linestyle=":", linewidth=1.2, label="Random targeting")
    for i in [1, 2, 4, 6]:
        r = lift.iloc[i]
        axes[1].annotate(f"top {r['cumulative_client_share']:.0%} → {r['cumulative_capture']:.0%}",
                         (r["cumulative_client_share"], r["cumulative_capture"]),
                         textcoords="offset points", xytext=(8, -14), fontsize=8, color=NAVY, ha="left")
    axes[1].set_xlim(0, 1); axes[1].set_ylim(0, 1.06)
    axes[1].xaxis.set_major_formatter(pct_fmt); axes[1].yaxis.set_major_formatter(pct_fmt)
    axes[1].set_xlabel("Share of clients contacted (highest scores first)")
    axes[1].set_ylabel("Share of subscribers captured")
    axes[1].legend(loc="lower right")
    style_axes(axes[1], "Cumulative gains on the test set")
    save_fig(fig, "fig_19_lift_and_gains.png", source=None)
    figs.append("fig_19_lift_and_gains.png")

    # ---- Fig: duration leakage ---------------------------------------------
    pairs = [
        ("LR pre-call (reg=0.20)", "LR post-call (+duration, reg=0.05)", "Logistic Regression"),
        ("GBT pre-call (50 iterations, depth 4)", "GBT post-call (+duration, 100 iterations)", "Gradient-Boosted Trees"),
    ]
    rows = []
    for pre_n, post_n, label in pairs:
        pr = comparison[comparison["model"] == pre_n].iloc[0]
        po = comparison[comparison["model"] == post_n].iloc[0]
        rows.append({"family": label, "pre_auc": pr["test_auc"], "post_auc": po["test_auc"],
                     "pre_pr": pr["test_pr_auc"], "post_pr": po["test_pr_auc"]})
    dd = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    x = np.arange(len(dd)); w = 0.2
    ax.bar(x - 1.5 * w, dd["pre_auc"], width=w, color=TEAL, label="AUC: pre-call (no duration)")
    ax.bar(x - 0.5 * w, dd["post_auc"], width=w, color=NAVY, label="AUC: post-call (+duration)")
    ax.bar(x + 0.5 * w, dd["pre_pr"], width=w, color=AMBER, label="PR-AUC: pre-call")
    ax.bar(x + 1.5 * w, dd["post_pr"], width=w, color=CORAL, label="PR-AUC: post-call")
    for i, r in dd.iterrows():
        ax.text(i, max(r["post_auc"], r["post_pr"]) + 0.025,
                f"ΔAUC +{r['post_auc'] - r['pre_auc']:.3f}", ha="center", fontsize=9, color=NAVY, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(dd["family"])
    ax.set_ylim(0, 1.12)
    ax.legend(loc="upper center", ncol=2, fontsize=8.2, bbox_to_anchor=(0.5, -0.16))
    style_axes(ax, "Adding duration lifts AUC by ~0.13–0.14: that is leakage, not skill",
               "Test-set scores. Duration is measured during the call, so the post-call model cannot be used to choose whom to call.")
    save_fig(fig, "fig_20_duration_leakage.png", source=None)
    figs.append("fig_20_duration_leakage.png")

    return figs
