"""Part 3: Predictive Modeling for Banking Trends (Spark ML).

The split, the features and the random forest settings are the ones used for the
delivered model, so the test scores here must match models/model_metadata.json.
The CrossValidator run is an extra check. It does not replace the delivered model.
"""
from __future__ import annotations

import json
import time

import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import functions as F

from config import DATA_DIR, MODEL_DIR, SEED
from modeling import CATEGORICALS, NUMERIC_PRECALL, _metrics, _scores, build_splits, preprocess_stages
from plotting import TEAL, apply_style, plt
from questions import question
from sklearn.metrics import average_precision_score, roc_auc_score

PREP, MODEL = "Data preparation", "Modelling"


@question(3, "M1", PREP, "Load the bank.csv dataset into a Spark DataFrame. Perform basic exploratory data analysis (EDA) to understand the dataset. Display the schema and the first few rows.",
          "The class balance matters most at this stage, because it decides which metrics are useful.")
def load_and_explore(ctx):
    df = ctx["spark"].read.csv(str(DATA_DIR / "bank.csv"), sep=";", header=True, inferSchema=True).cache()
    ctx["df"] = df
    df.printSchema()
    df.show(5)
    total = df.count()
    df.groupBy("y").count().withColumn("share_pct", F.round(100 * F.col("count") / total, 2)).show()


@question(3, "M2", PREP, "Handle missing values in the dataset.",
          "Three checks: real nulls, the text 'unknown', and pdays of minus 1, which means never contacted before. Nothing is null. "
          "'unknown' stays as its own category, because it carries signal and deleting it would lose most rows. The pdays code "
          "becomes a separate flag, was_contacted_before, so the model does not read minus 1 as a number of days.")
def missing_values(ctx):
    df = ctx["df"]
    nulls = df.select([F.sum(F.col(f"`{c}`").isNull().cast("int")).alias(c) for c in df.columns]).first().asDict()
    print("null values in all columns:", sum(nulls.values()), "| duplicate rows:", df.count() - df.dropDuplicates().count())
    rows = []
    for c in CATEGORICALS:
        unknown = df.filter(F.col(f"`{c}`") == "unknown")
        if unknown.count():
            rate = unknown.agg(F.avg((F.col("y") == "yes").cast("int"))).first()[0]
            rows.append((c, unknown.count(), round(100 * unknown.count() / df.count(), 1), round(100 * rate, 1)))
    print(pd.DataFrame(rows, columns=["column", "unknown_rows", "share_pct", "subscribed_pct"]).to_string(index=False))
    print("pdays = -1 (never contacted):", df.filter("pdays = -1").count())


@question(3, "M3", PREP, "Handle Outliers in the dataset",
          "Values outside 1.5 interquartile ranges are counted. They are real customers, not typing errors, so no row is deleted. "
          "Balance gets a signed logarithm, which pulls in the long tail and still allows negative balances. The delivered model is "
          "a forest of trees, and trees split on order, so extreme values have little effect on it.")
def outliers(ctx):
    df = ctx["df"]
    rows = []
    for c in ["age", "balance", "campaign", "previous"]:
        q1, q3 = df.approxQuantile(c, [0.25, 0.75], 0.0)
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        n = df.filter((F.col(c) < low) | (F.col(c) > high)).count()
        rows.append((c, low, high, n, round(100 * n / df.count(), 1)))
    print(pd.DataFrame(rows, columns=["column", "lower_fence", "upper_fence", "outside", "share_pct"]).to_string(index=False))
    logged = df.withColumn("balance_log", F.signum("balance") * F.log1p(F.abs("balance")))
    logged.select(F.round(F.skewness("balance"), 2).alias("skew_balance"),
                  F.round(F.skewness("balance_log"), 2).alias("skew_balance_log")).show()


@question(3, "M4", PREP, "Convert categorical variables to numerical format using StringIndexer or OneHotEncoder.",
          "Both are used, one after the other. StringIndexer gives each category a number. OneHotEncoder then turns that number into "
          "separate 0/1 columns, so the model does not assume an order between jobs. Both are fitted on training rows only.")
def encode_categoricals(ctx):
    ctx["train"], ctx["val"], ctx["test"], ctx["split"] = build_splits(ctx["df"])
    indexers = StringIndexer(inputCols=CATEGORICALS, outputCols=[c + "_idx" for c in CATEGORICALS], handleInvalid="keep")
    encoder = OneHotEncoder(inputCols=[c + "_idx" for c in CATEGORICALS], outputCols=[c + "_ohe" for c in CATEGORICALS],
                            handleInvalid="keep")
    fitted = Pipeline(stages=[indexers, encoder]).fit(ctx["train"])
    print("job labels in index order:", fitted.stages[0].labelsArray[0])
    fitted.transform(ctx["train"]).select("job", "job_idx", "job_ohe", "marital", "marital_idx", "marital_ohe").show(4, truncate=False)


@question(3, "M5", PREP, "Create a feature vector using VectorAssembler by combining all feature columns.",
          "Eight numeric columns and nine encoded categories. Duration is left out on purpose. The call length is only known when the call is "
          "over, so a model used before the call cannot have it.")
def assemble_features(ctx):
    pipeline = Pipeline(stages=preprocess_stages(NUMERIC_PRECALL, scale=False))
    print("last stage:", type(pipeline.getStages()[-1]).__name__, "| inputs:", VectorAssembler.getInputCols(pipeline.getStages()[-1]))
    row = pipeline.fit(ctx["train"]).transform(ctx["train"]).select("features", "label").first()
    print("vector length:", row.features.size, "| non-zero entries in the first row:", len(row.features.indices))


@question(3, "M6", MODEL, "Choose a classification model (e.g., Logistic Regression, Decision Tree Classifier) for predicting the subscription to a term deposit.",
          "Random forest. It handles mixed numeric and category columns, finds interactions, and its trees can be trained in parallel. It was "
          "chosen by validation PR-AUC among fourteen pre-call candidates from three families. The table is the project's saved comparison.")
def choose_model(ctx):
    table = pd.read_csv(MODEL_DIR / "model_comparison.csv")
    table = table[(table["deployable"] == "yes") & table["family"].isin(["Logistic Regression", "Random Forest", "Gradient-Boosted Trees"])]
    best = table.sort_values("val_pr_auc", ascending=False).groupby("family").head(1)
    print(best[["model", "val_pr_auc", "val_auc", "test_pr_auc", "test_auc"]].to_string(index=False))


@question(3, "M7", MODEL, "Split the data into training and test sets.",
          "60 percent training, 20 percent validation, 20 percent test, with the same share of subscribers in each. The validation part sets "
          "the decision threshold, so the test part is not used for any choice.")
def split_data(ctx):
    print(ctx["split"].to_string(index=False))


@question(3, "M8", MODEL, "Train the model on the training dataset.",
          "One Pipeline holds the encoders, the assembler and the forest, so test rows pass through exactly the same steps.")
def train_model(ctx):
    forest = RandomForestClassifier(featuresCol="features", labelCol="label", numTrees=300, maxDepth=10, seed=SEED)
    start = time.perf_counter()
    ctx["model"] = Pipeline(stages=preprocess_stages(NUMERIC_PRECALL, scale=False) + [forest]).fit(ctx["train"])
    print(f"trained {ctx['model'].stages[-1].getNumTrees} trees on {ctx['train'].count()} rows in {time.perf_counter() - start:.1f} seconds")


@question(3, "M9", MODEL, "Evaluate the model on the test dataset using appropriate metrics.",
          "ROC-AUC and PR-AUC measure ranking. Precision, recall and F1 use the 0.19 threshold that was set on validation data. The "
          "last line compares these scores with the saved metadata of the delivered model.")
def evaluate_model(ctx):
    scores = _scores(ctx["model"], ctx["test"])
    y, p = scores["label"], scores["score"]
    result = {"auc": round(roc_auc_score(y, p), 4), "pr_auc": round(average_precision_score(y, p), 4), **_metrics(y, p, 0.19)}
    for name, value in result.items():
        print(f"{name:<10} {value}")
    print(f"baselines: always 'no' gives accuracy {1 - y.mean():.4f}; random ranking gives PR-AUC {y.mean():.4f}")
    delivered = json.loads((MODEL_DIR / "model_metadata.json").read_text(encoding="utf-8"))["metrics"]["test"]
    print("matches the delivered model:", all(abs(result[k] - delivered[k]) < 1e-9 for k in result))


@question(3, "M10", MODEL, "Perform hyperparameter tuning (using ParamGridBuilder and CrossValidator.)",
          "Three-fold cross-validation on the training and validation rows together, scored by PR-AUC. Two models are tuned: the forest over tree "
          "count and depth, and logistic regression over its penalty. parallelism=4 fits four models at a time. This was run after the "
          "delivered model was fixed, as a check on it. The delivered model was not changed.")
def cross_validate(ctx):
    history = ctx["train"].unionByName(ctx["val"]).cache()
    metric = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderPR")
    forest = RandomForestClassifier(featuresCol="features", labelCol="label", seed=SEED)
    logistic = LogisticRegression(featuresCol="features", labelCol="label", maxIter=200)
    searches = {
        "random forest": (forest, False, ParamGridBuilder().addGrid(forest.numTrees, [100, 300]).addGrid(forest.maxDepth, [6, 10, 12]).build()),
        "logistic regression": (logistic, True, ParamGridBuilder().addGrid(logistic.regParam, [0.01, 0.05, 0.2])
                                .addGrid(logistic.elasticNetParam, [0.0, 0.5]).build()),
    }
    rows, best = [], {}
    for name, (classifier, scale, grid) in searches.items():
        cv = CrossValidator(estimator=Pipeline(stages=preprocess_stages(NUMERIC_PRECALL, scale) + [classifier]),
                            estimatorParamMaps=grid, evaluator=metric, numFolds=3, seed=SEED, parallelism=4)
        fitted = cv.fit(history)
        for params, mean, sd in zip(grid, fitted.avgMetrics, fitted.stdMetrics):
            settings = ", ".join(f"{k.name}={v}" for k, v in params.items())
            rows.append((name, settings, round(mean, 4), round(sd, 4)))
        best[name] = fitted.bestModel
    table = pd.DataFrame(rows, columns=["model", "settings", "cv_pr_auc", "sd_over_folds"]).sort_values("cv_pr_auc", ascending=False)
    table.to_csv(ctx["out_dir"] / "cross_validation.csv", index=False)
    print(table.to_string(index=False))
    for name, model in best.items():
        s = _scores(model, ctx["test"])
        print(f"best {name}, refitted on all {history.count()} rows: test AUC {roc_auc_score(s['label'], s['score']):.4f}, "
              f"test PR-AUC {average_precision_score(s['label'], s['score']):.4f}")


@question(3, "M11", MODEL, "Analyze the feature importances (if applicable) or coefficients of the model to gain insights into which features are most influential in predicting the outcome.",
          "Impurity importance from the forest, with the encoded columns of one variable added together. It shows what the model uses, not what "
          "causes a subscription. It also tends to favour numeric columns, which offer more split points.", images=("feature_importance.png",))
def feature_importance(ctx):
    attrs = ctx["model"].transform(ctx["train"]).schema["features"].metadata["ml_attr"]["attrs"]
    names = {a["idx"]: a["name"] for group in attrs.values() for a in group}
    values = ctx["model"].stages[-1].featureImportances
    totals = {}
    for i, name in names.items():
        parent = name.split("_ohe_")[0]
        totals[parent] = totals.get(parent, 0.0) + float(values[i])
    table = pd.Series(totals).sort_values(ascending=False)
    print(table.round(4).to_string())
    apply_style()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(table.index[::-1], table.values[::-1], color=TEAL)
    ax.set(title="Contact month and previous outcome carry the most weight", xlabel="Share of total importance")
    ax.grid(axis="y", visible=False)
    fig.savefig(ctx["out_dir"] / "feature_importance.png", bbox_inches="tight")
    plt.close(fig)
