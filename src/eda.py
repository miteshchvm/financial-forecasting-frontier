"""Spark EDA, hypothesis tests and the exploratory figures.

All aggregations that feed the numbers and charts are computed with Spark
DataFrames/SQL.  SciPy is used only for the chi-square test and Cramér's V on
the contingency tables that Spark produces (Spark has no built-in chi-square
test for two categorical columns).
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from config import ARTIFACT_DIR, TARGET
from plotting import (
    AMBER, BLUE, CORAL, GREEN, LIGHT, LIGHT_AMBER, LIGHT_CORAL, LIGHT_TEAL, MUTED,
    NAVY, PALETTE, RED, SLATE, TEAL, add_source, apply_style, pct_fmt, save_fig,
    style_axes,
)

EDA_DIR = ARTIFACT_DIR / "eda"
MONTH_ORDER = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
CATEGORICALS = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]
NUMERICS = ["age", "balance", "day", "duration", "campaign", "pdays", "previous"]
CORR_COLS = ["age", "balance", "day", "duration", "campaign", "previous", "was_contacted_before", "label"]


def _spark_aggregates(spark, clients):
    import pyspark.sql.functions as F

    df = clients.withColumn("label", (F.col(TARGET) == "yes").cast("int"))
    df = df.withColumn("was_contacted_before", (F.col("pdays") != -1).cast("int"))

    # --- data quality --------------------------------------------------------
    n = df.count()
    missing = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]).collect()[0].asDict()
    n_dupes = n - df.dropDuplicates([c for c in clients.columns]).count()
    target_counts = {r["y"]: r["count"] for r in df.groupBy("y").count().collect()}

    # --- categorical rates ---------------------------------------------------
    def rate_by(col):
        return (df.groupBy(col)
                  .agg(F.count("*").alias("clients"), F.sum("label").alias("subscribers"))
                  .withColumn("subscribe_rate", F.round(F.col("subscribers") / F.col("clients"), 4))
                  .toPandas())

    rates = {
        "job": rate_by("job"),
        "marital": rate_by("marital"),
        "education": rate_by("education"),
        "housing": rate_by("housing"),
        "loan": rate_by("loan"),
        "contact": rate_by("contact"),
        "month": rate_by("month"),
        "poutcome": rate_by("poutcome"),
        "default": rate_by("default"),
    }
    for key in ("job", "poutcome", "contact", "education", "marital", "housing", "loan", "default"):
        rates[key] = rates[key].sort_values("subscribe_rate", ascending=False).reset_index(drop=True)
    rates["month"]["_ord"] = rates["month"]["month"].map({m: i for i, m in enumerate(MONTH_ORDER)})
    rates["month"] = rates["month"].sort_values("_ord").drop(columns="_ord").reset_index(drop=True)

    # --- campaign / previous buckets -----------------------------------------
    camp = (df.withColumn("campaign_bucket",
                          F.when(F.col("campaign") == 1, "1")
                           .when(F.col("campaign") == 2, "2")
                           .when(F.col("campaign") == 3, "3")
                           .when(F.col("campaign") <= 5, "4-5")
                           .otherwise("6+"))
              .groupBy("campaign_bucket")
              .agg(F.count("*").alias("clients"), F.sum("label").alias("subscribers"))
              .withColumn("subscribe_rate", F.round(F.col("subscribers") / F.col("clients"), 4))
              .toPandas())
    camp["_ord"] = camp["campaign_bucket"].map({"1": 1, "2": 2, "3": 3, "4-5": 4, "6+": 5})
    camp = camp.sort_values("_ord").drop(columns="_ord").reset_index(drop=True)

    prev = (df.withColumn("previous_bucket",
                          F.when(F.col("previous") == 0, "0")
                           .when(F.col("previous") == 1, "1")
                           .when(F.col("previous") == 2, "2")
                           .otherwise("3+"))
              .groupBy("previous_bucket")
              .agg(F.count("*").alias("clients"), F.sum("label").alias("subscribers"))
              .withColumn("subscribe_rate", F.round(F.col("subscribers") / F.col("clients"), 4))
              .toPandas())
    prev["_ord"] = prev["previous_bucket"].map({"0": 1, "1": 2, "2": 3, "3+": 4})
    prev = prev.sort_values("_ord").drop(columns="_ord").reset_index(drop=True)

    contacted = (df.groupBy("was_contacted_before")
                   .agg(F.count("*").alias("clients"), F.sum("label").alias("subscribers"))
                   .withColumn("subscribe_rate", F.round(F.col("subscribers") / F.col("clients"), 4))
                   .toPandas().sort_values("was_contacted_before").reset_index(drop=True))

    # --- numeric summaries by target -----------------------------------------
    def numeric_by_target(col):
        q = [0.1, 0.25, 0.5, 0.75, 0.9]
        out = (df.groupBy("y")
                 .agg(F.count("*").alias("n"), F.round(F.avg(col), 1).alias("mean"),
                      F.round(F.stddev(col), 1).alias("std"), F.min(col).alias("min"), F.max(col).alias("max"),
                      *[F.round(F.percentile_approx(col, p), 1).alias(f"p{int(p * 100)}") for p in q])
                 .toPandas())
        return out.set_index("y").loc[["no", "yes"]].reset_index()

    num_by_target = {c: numeric_by_target(c) for c in ["age", "balance", "duration", "campaign", "previous"]}

    # --- correlations & associations -----------------------------------------
    corr = pd.DataFrame(index=CORR_COLS, columns=CORR_COLS, dtype=float)
    for a in CORR_COLS:
        for b in CORR_COLS:
            corr.loc[a, b] = 1.0 if a == b else df.stat.corr(a, b)

    chi_rows = []
    for c in CATEGORICALS:
        ct = (df.groupBy(c, "y").count().toPandas()
              .pivot(index=c, columns="y", values="count").fillna(0))
        ct = ct[[col for col in ["no", "yes"] if col in ct.columns]]
        chi2, p, dof, exp = chi2_contingency(ct.values)
        v = float(np.sqrt(chi2 / (n * (min(ct.shape) - 1))))
        chi_rows.append({
            "feature": c, "chi2": round(float(chi2), 2), "dof": int(dof), "p_value": float(p),
            "cramers_v": round(v, 4), "min_expected": round(float(exp.min()), 2),
            "categories": int(ct.shape[0]), "warning_small_expected": bool(exp.min() < 5),
        })
    chi = pd.DataFrame(chi_rows).sort_values("cramers_v", ascending=False).reset_index(drop=True)

    # --- balance / pdays / data-quality facts --------------------------------
    facts = {
        "rows": int(n),
        "columns": int(len(clients.columns)),
        "missing_total": int(sum(missing.values())),
        "missing_by_column": {k: int(v) for k, v in missing.items()},
        "duplicate_rows": int(n_dupes),
        "target_counts": {k: int(v) for k, v in target_counts.items()},
        "base_rate": round(target_counts["yes"] / n, 4),
        "negative_balance_rows": int(df.filter(F.col("balance") < 0).count()),
        "zero_balance_rows": int(df.filter(F.col("balance") == 0).count()),
        "pdays_not_contacted_share": round(float(df.filter(F.col("pdays") == -1).count() / n), 4),
        "was_contacted_before_share": round(float(df.filter(F.col("was_contacted_before") == 1).count() / n), 4),
        "duration_corr_label": round(float(df.stat.corr("duration", "label")), 4),
        "poutcome_success_rate": round(float(rates["poutcome"].loc[rates["poutcome"]["poutcome"] == "success", "subscribe_rate"].iloc[0]), 4),
        "duration_median_yes": float(num_by_target["duration"].loc[num_by_target["duration"]["y"] == "yes", "p50"].iloc[0]),
        "duration_median_no": float(num_by_target["duration"].loc[num_by_target["duration"]["y"] == "no", "p50"].iloc[0]),
    }
    return {
        "rates": rates, "campaign": camp, "previous": prev, "contacted": contacted,
        "num_by_target": num_by_target, "corr": corr, "chi": chi, "facts": facts,
    }


def run_eda(spark, clients, hive_results=None):
    """Compute all EDA outputs, save CSV/JSON artefacts and build the figures."""
    apply_style()
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    agg = _spark_aggregates(spark, clients)

    # ---- persist tables -----------------------------------------------------
    for key, pdf in agg["rates"].items():
        pdf.to_csv(EDA_DIR / f"rate_by_{key}.csv", index=False)
    agg["campaign"].to_csv(EDA_DIR / "rate_by_campaign_bucket.csv", index=False)
    agg["previous"].to_csv(EDA_DIR / "rate_by_previous_bucket.csv", index=False)
    agg["contacted"].to_csv(EDA_DIR / "rate_by_contacted_before.csv", index=False)
    for k, pdf in agg["num_by_target"].items():
        pdf.to_csv(EDA_DIR / f"numeric_by_target_{k}.csv", index=False)
    agg["corr"].round(3).to_csv(EDA_DIR / "correlation_matrix.csv")
    agg["chi"].to_csv(EDA_DIR / "chi_square_tests.csv", index=False)
    with open(EDA_DIR / "data_quality.json", "w", encoding="utf-8") as fh:
        json.dump(agg["facts"], fh, indent=2)

    rates, facts = agg["rates"], agg["facts"]
    base = facts["base_rate"]
    # Figure numbering follows report order: architecture (01), Hive (02),
    # EDA (03-12), modelling (13-20), benchmark (21), streaming (22-24).
    fig_no = 3

    # ---- Fig 01: target distribution ---------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    counts = [facts["target_counts"]["no"], facts["target_counts"]["yes"]]
    bars = ax.bar(["No (not subscribed)", "Yes (subscribed)"], counts, color=[SLATE, TEAL], width=0.55)
    for b, c in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, c + 60, f"{c:,}\n({c / sum(counts):.1%})",
                ha="center", va="bottom", fontsize=10, color=NAVY, fontweight="bold")
    ax.set_ylim(0, max(counts) * 1.22)
    style_axes(ax, "Class balance: 1 subscriber for every 7.7 non-subscribers",
               "bank.csv, 4,521 clients; the positive class is 11.5% of the data", ylabel="Clients")
    ax = axes[1]
    wedges, _ = ax.pie(counts, colors=[SLATE, TEAL], startangle=90, counterclock=False,
                       wedgeprops={"width": 0.36, "edgecolor": "white", "linewidth": 2})
    ax.text(0, 0.08, "11.5%", ha="center", va="center", fontsize=24, fontweight="bold", color=TEAL)
    ax.text(0, -0.18, "subscribed", ha="center", va="center", fontsize=10, color=MUTED)
    ax.set_title("Positive rate", loc="center", fontsize=11, color=NAVY)
    save_fig(fig, f"fig_{fig_no:02d}_target_distribution.png")
    fig_no += 1

    # ---- Fig 02: subscription rate by job ----------------------------------
    job = rates["job"].sort_values("subscribe_rate")
    fig, ax = plt.subplots(figsize=(10, 5.6))
    colors = [TEAL if r >= base else SLATE for r in job["subscribe_rate"]]
    bars = ax.barh(job["job"], job["subscribe_rate"], color=colors, height=0.68)
    ax.axvline(base, color=CORAL, linestyle="--", linewidth=1.4)
    ax.text(base + 0.004, len(job) - 0.35, f"overall {base:.1%}", color=CORAL, fontsize=9.5, fontweight="bold")
    for b, (_, row) in zip(bars, job.iterrows()):
        ax.text(row["subscribe_rate"] + 0.004, b.get_y() + b.get_height() / 2,
                f"{row['subscribe_rate']:.1%}  (n={int(row['clients']):,})", va="center", fontsize=9, color=NAVY)
    ax.set_xlim(0, 0.30)
    ax.xaxis.set_major_formatter(pct_fmt)
    style_axes(ax, "Retired and student clients subscribe most; blue-collar least",
               "Share of clients who subscribed to a term deposit, by job (n = 4,521)", xlabel="Subscription rate")
    save_fig(fig, f"fig_{fig_no:02d}_subscription_by_job.png")
    fig_no += 1

    # ---- Fig 03: education and marital -------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, key, title in [(axes[0], "education", "Education"), (axes[1], "marital", "Marital status")]:
        d = rates[key].sort_values("subscribe_rate")
        cols = [TEAL if r >= base else SLATE for r in d["subscribe_rate"]]
        bars = ax.barh(d[key], d["subscribe_rate"], color=cols, height=0.62)
        ax.axvline(base, color=CORAL, linestyle="--", linewidth=1.2)
        for b, (_, row) in zip(bars, d.iterrows()):
            ax.text(row["subscribe_rate"] + 0.003, b.get_y() + b.get_height() / 2,
                    f"{row['subscribe_rate']:.1%}", va="center", fontsize=8.5, color=NAVY)
        ax.set_xlim(0, 0.20)
        ax.xaxis.set_major_formatter(pct_fmt)
        style_axes(ax, f"{title}", xlabel="Subscription rate")
    axes[0].text(base + 0.003, -0.9, "overall", color=CORAL, fontsize=8.5)
    fig.suptitle("Tertiary-educated, divorced and single clients convert slightly above average",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", color=NAVY, y=1.03)
    save_fig(fig, f"fig_{fig_no:02d}_subscription_education_marital.png")
    fig_no += 1

    # ---- Fig 04: monthly volume and rate -----------------------------------
    month = rates["month"]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    bars = ax.bar(month["month"], month["clients"], color=LIGHT_TEAL, edgecolor=TEAL, linewidth=1.0,
                  label="Clients contacted (left)", width=0.66)
    ax.set_ylabel("Clients contacted")
    ax.set_ylim(0, month["clients"].max() * 1.28)
    ax2 = ax.twinx()
    ax2.plot(month["month"], month["subscribe_rate"], color=CORAL, marker="o", linewidth=2.2, markersize=6,
             label="Subscription rate (right)")
    ax2.axhline(base, color=CORAL, linestyle=":", linewidth=1.1, alpha=0.7)
    ax2.set_ylim(0, 0.55)
    ax2.yaxis.set_major_formatter(pct_fmt)
    ax2.set_ylabel("Subscription rate")
    ax2.grid(False)
    for x, r, n in zip(month["month"], month["subscribe_rate"], month["clients"]):
        ax2.annotate(f"{r:.0%}", (x, r), textcoords="offset points", xytext=(0, 8), ha="center",
                     fontsize=8, color=CORAL, fontweight="bold")
    ax.annotate("May: 1,398 clients (31% of the file)\nbut only 6.7% subscribe",
                xy=(4, 1398), xytext=(5.1, 1320), fontsize=8.5, color=NAVY,
                arrowprops=dict(arrowstyle="->", color=SLATE, lw=1.0))
    style_axes(ax, "Contact volume and conversion are concentrated in different months",
               "Bars: clients contacted; line: subscription rate. High-rate months have tiny samples (Oct n=80, Dec n=20, Mar n=49)",
               xlabel="Last contact month")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2)
    save_fig(fig, f"fig_{fig_no:02d}_monthly_volume_and_rate.png")
    fig_no += 1

    # ---- Fig 05: contact and poutcome --------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, key, title in [(axes[0], "contact", "Contact channel"), (axes[1], "poutcome", "Previous campaign outcome")]:
        d = rates[key].sort_values("subscribe_rate")
        cols = [TEAL if r >= base else SLATE for r in d["subscribe_rate"]]
        bars = ax.barh(d[key], d["subscribe_rate"], color=cols, height=0.6)
        ax.axvline(base, color=CORAL, linestyle="--", linewidth=1.2)
        for b, (_, row) in zip(bars, d.iterrows()):
            ax.text(row["subscribe_rate"] + 0.004, b.get_y() + b.get_height() / 2,
                    f"{row['subscribe_rate']:.1%}  (n={int(row['clients']):,})", va="center", fontsize=8.5, color=NAVY)
        ax.set_xlim(0, 0.78 if key == "poutcome" else 0.20)
        ax.xaxis.set_major_formatter(pct_fmt)
        style_axes(ax, title, xlabel="Subscription rate")
    fig.suptitle("Prior success and a known contact channel are the strongest behavioural signals",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", color=NAVY, y=1.03)
    save_fig(fig, f"fig_{fig_no:02d}_subscription_contact_poutcome.png")
    fig_no += 1

    # ---- Fig 06: duration distribution by target ----------------------------
    dur_no = clients.filter("y = 'no'").select("duration").toPandas()["duration"].clip(upper=1500)
    dur_yes = clients.filter("y = 'yes'").select("duration").toPandas()["duration"].clip(upper=1500)
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    bins = np.linspace(0, 1500, 38)
    ax.hist(dur_no, bins=bins, color=SLATE, alpha=0.55, label=f"No (median {facts['duration_median_no']:.0f}s)", density=True)
    ax.hist(dur_yes, bins=bins, color=TEAL, alpha=0.65, label=f"Yes (median {facts['duration_median_yes']:.0f}s)", density=True)
    ax.axvline(facts["duration_median_no"], color=SLATE, linestyle="--", linewidth=1.3)
    ax.axvline(facts["duration_median_yes"], color=TEAL, linestyle="--", linewidth=1.3)
    ax.set_xlabel("Last contact duration (seconds, clipped at 1,500 for display)")
    ax.set_ylabel("Density")
    ax.legend(loc="upper right")
    style_axes(ax, "Yes-calls last 2.6x longer, but duration is only known after the call",
               "Mean 553s vs 226s; point-biserial correlation with the target r = 0.40. Excluded from the deployable pre-call model.")
    save_fig(fig, f"fig_{fig_no:02d}_duration_by_target.png")
    fig_no += 1

    # ---- Fig 07: balance and age by target ---------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    bal = clients.select("y", "balance").toPandas()
    for label, color, name in [("no", SLATE, "No"), ("yes", TEAL, "Yes")]:
        vals = bal.loc[bal["y"] == label, "balance"].clip(lower=-1000, upper=8000)
        axes[0].hist(vals, bins=45, density=True, alpha=0.55, color=color, label=name)
    axes[0].set_xlabel("Average yearly balance (€, clipped to [-1,000, 8,000])")
    axes[0].set_ylabel("Density")
    axes[0].legend(title="Subscribed")
    style_axes(axes[0], "Balance: subscribers skew higher", "Median €710 vs €419; 366 clients have a negative balance")
    age = clients.select("y", "age").toPandas()
    for label, color, name in [("no", SLATE, "No"), ("yes", TEAL, "Yes")]:
        vals = age.loc[age["y"] == label, "age"]
        axes[1].hist(vals, bins=range(17, 92, 3), density=True, alpha=0.55, color=color, label=name)
    axes[1].set_xlabel("Age (years)")
    axes[1].set_ylabel("Density")
    axes[1].legend(title="Subscribed")
    style_axes(axes[1], "Age: subscribers are slightly older", "Mean 42.5 vs 41.0 years; retirees and students stand out")
    save_fig(fig, f"fig_{fig_no:02d}_balance_age_by_target.png")
    fig_no += 1

    # ---- Fig 08: correlation heatmap ---------------------------------------
    corr = agg["corr"].astype(float)
    fig, ax = plt.subplots(figsize=(8.6, 6.8))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.index)))
    ax.set_xticklabels(corr.columns, rotation=35, ha="right")
    ax.set_yticklabels(corr.index)
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                    color="white" if abs(v) > 0.55 else "#1F2937")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson correlation")
    ax.set_title("Duration dominates the linear correlation with subscription", loc="left", pad=14)
    ax.text(0, 1.015, "Pairwise Pearson correlations computed with Spark; pdays (-1 sentinel) replaced by was_contacted_before",
            transform=ax.transAxes, fontsize=9.2, color=MUTED)
    save_fig(fig, f"fig_{fig_no:02d}_correlation_heatmap.png")
    fig_no += 1

    # ---- Fig 09: association strength --------------------------------------
    chi = agg["chi"].sort_values("cramers_v")
    fig, ax = plt.subplots(figsize=(10, 4.8))
    cols = [TEAL if p < 0.001 else (AMBER if p < 0.05 else SLATE) for p in chi["p_value"]]
    bars = ax.barh(chi["feature"], chi["cramers_v"], color=cols, height=0.64)
    for b, (_, row) in zip(bars, chi.iterrows()):
        p = row["p_value"]
        ptxt = "p < 1e-12" if p < 1e-12 else f"p = {p:.3g}"
        flag = "  ⚠ small expected counts" if row["warning_small_expected"] else ""
        ax.text(row["cramers_v"] + 0.004, b.get_y() + b.get_height() / 2,
                f"V = {row['cramers_v']:.3f}  ({ptxt}){flag}", va="center", fontsize=8.5, color=NAVY)
    ax.set_xlim(0, 0.42)
    style_axes(ax, "Prior outcome, month and contact channel carry the strongest association with y",
               "Cramér's V from chi-square tests of independence on Spark contingency tables (n = 4,521); teal = p < 0.001, amber = p < 0.05, grey = not significant")
    save_fig(fig, f"fig_{fig_no:02d}_association_strength.png")
    fig_no += 1

    # ---- Fig 10: campaign and previous contacts ----------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for ax, d, key, title, xlabel in [
        (axes[0], agg["campaign"], "campaign_bucket", "Contacts in the current campaign", "Contacts during this campaign"),
        (axes[1], agg["previous"], "previous_bucket", "Contacts before this campaign", "Contacts in previous campaigns"),
    ]:
        cols = [TEAL if r >= base else SLATE for r in d["subscribe_rate"]]
        bars = ax.bar(d[key], d["subscribe_rate"], color=cols, width=0.6)
        ax.axhline(base, color=CORAL, linestyle="--", linewidth=1.2)
        for b, (_, row) in zip(bars, d.iterrows()):
            ax.text(b.get_x() + b.get_width() / 2, row["subscribe_rate"] + 0.005,
                    f"{row['subscribe_rate']:.1%}\nn={int(row['clients']):,}", ha="center", va="bottom",
                    fontsize=8.2, color=NAVY)
        ax.set_ylim(0, 0.32)
        ax.yaxis.set_major_formatter(pct_fmt)
        style_axes(ax, title, xlabel=xlabel, ylabel="Subscription rate")
    fig.suptitle("Success falls with repeated calls; prior relationship lifts conversion",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", color=NAVY, y=1.03)
    save_fig(fig, f"fig_{fig_no:02d}_campaign_previous.png")
    fig_no += 1

    # ---- Fig 01: architecture diagram --------------------------------------
    _architecture_figure(1)

    # ---- Fig 02: Hive partitions -------------------------------------------
    if hive_results and "hive_q3_rate_by_month" in hive_results:
        hm = hive_results["hive_q3_rate_by_month"]
        fig, ax = plt.subplots(figsize=(10.5, 4.3))
        bars = ax.bar(hm["month"], hm["clients"], color=LIGHT_TEAL, edgecolor=TEAL, linewidth=1.0, width=0.66)
        ax.set_ylabel("Rows in Hive partition")
        ax2 = ax.twinx()
        ax2.plot(hm["month"], hm["subscribe_rate_pct"], color=CORAL, marker="o", linewidth=2.0, markersize=5.5)
        ax2.set_ylabel("Subscription rate (%)")
        ax2.grid(False)
        ax2.set_ylim(0, 55)
        style_axes(ax, "Hive warehouse: one Parquet partition per contact month",
                   "Rows and subscription rate read back from bankdb.bank_clients (12 partitions, 4,521 rows); month='may' alone holds 1,398 rows",
                   xlabel="month partition")
        save_fig(fig, "fig_02_hive_partitions.png")

    return agg, 12


def _architecture_figure(fig_no: int):
    """Draw the layered architecture used in the report and slides."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(12.8, 7.0))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 7.0)
    ax.axis("off")

    def box(x, y, w, h, title, body, fill, edge, title_color=NAVY):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    linewidth=1.2, edgecolor=edge, facecolor=fill))
        ax.text(x + 0.14, y + h - 0.28, title, fontsize=10.8, fontweight="bold", color=title_color, va="top")
        ax.text(x + 0.14, y + h - 0.62, body, fontsize=8.3, color="#374151", va="top", linespacing=1.38)

    def arrow(x1, y1, x2, y2, color=SLATE, style="-|>", lw=1.5, rad=0.0):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12,
                                     color=color, linewidth=lw, connectionstyle=f"arc3,rad={rad}"))

    # Row 1: sources
    box(0.3, 4.72, 2.95, 1.38, "1 · Data sources", "bank.csv (4,521 × 17 brief schema)\nbank-full.csv (45,211) for scale test\nUCI Bank Marketing · CC BY 4.0",
        LIGHT, TEAL)
    box(3.55, 4.72, 3.05, 1.38, "2 · HDFS / local storage", "local disk here, HDFS on a cluster\nhive_warehouse/bankdb.db/\nbank_clients/month=<m>/",
        LIGHT, TEAL)
    box(6.9, 4.72, 2.7, 1.38, "3 · Hive catalog", "embedded Derby metastore\nHiveQL · SHOW PARTITIONS\npartition pruning on month",
        LIGHT, TEAL)
    box(9.9, 4.72, 2.4, 1.38, "4 · Spark batch", "PySpark 4.3 · local[4]\nSpark SQL · DataFrames\nEDA + hypothesis tests",
        LIGHT, TEAL)

    # Row 2: ML, streaming, benchmark
    box(0.3, 2.55, 3.6, 1.7, "5 · Spark ML", "StringIndexer → OneHotEncoder\n→ VectorAssembler → LR / RF / GBT\nTrain / validation / test; threshold tuning\nSaved PipelineModel (models/best_model)",
        LIGHT_AMBER, AMBER)
    box(4.25, 2.55, 3.95, 1.7, "6 · Spark Structured Streaming", "simulated transaction feed (JSON, 15 files)\nfile source → watermark 10 min → 5-min windows\nrule scoring → memory sink + alert table\nmicro-batch metrics · checkpointing",
        LIGHT_CORAL, CORAL)
    box(8.55, 2.55, 3.75, 1.7, "7 · Data parallelism", "repartition 1 / 2 / 4 / 8 / 16\ngroupBy-shuffle benchmark on 1.81M rows\nlocal[4] vs local[1] · 7 repeats\nthroughput & speedup table",
        LIGHT_TEAL, TEAL)

    # Row 3: outputs
    box(0.3, 0.35, 5.4, 1.5, "8 · Results", "executed notebook · report · five question documents\nsaved model + metadata · streaming alerts · benchmark CSV\nslides · reflective summary",
        "#F7F9FB", "#C9D2DC")
    box(6.05, 0.35, 6.25, 1.5, "9 · Business outputs", "targeting score + top-decile lift for campaign planning\nreal-time alert queue (high value / velocity / takeover / geo)\ncapacity & cost trade-offs · limitations and production path",
        "#F7F9FB", "#C9D2DC")

    # arrows between top-row boxes
    for x1, x2 in [(3.2, 3.55), (6.55, 6.9), (9.6, 9.95)]:
        arrow(x1 + 0.10, 5.41, x2 - 0.02, 5.41)
    # down to row 2
    arrow(10.8, 4.72, 10.4, 4.28, rad=0.0)
    arrow(8.2, 4.72, 6.4, 4.28)
    arrow(2.2, 4.72, 2.2, 4.28)
    # row2 across
    arrow(3.9, 3.40, 4.25, 3.40)
    arrow(8.2, 3.40, 8.55, 3.40)
    # down to outputs
    arrow(2.2, 2.55, 2.2, 1.88)
    arrow(10.4, 2.55, 10.4, 1.88)

    ax.text(0.3, 6.86, "Layers: Hive storage → Spark batch and ML → Structured Streaming → parallelism benchmark",
            fontsize=12, fontweight="bold", color=NAVY)
    ax.text(0.3, 6.54, "Local run: file:// storage + embedded Hive metastore; cluster mapping in hadoop/ uses hdfs:// and a remote metastore.",
            fontsize=9.2, color=MUTED)
    fig.savefig(__import__("config").FIG_DIR / f"fig_{fig_no:02d}_architecture.png", bbox_inches="tight", pad_inches=0.18)
    plt.show()
    plt.close(fig)
