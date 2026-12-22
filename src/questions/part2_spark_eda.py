"""Part 2: Exploratory Data Analysis with Spark."""
from __future__ import annotations

from pyspark.sql import functions as F
from pyspark.sql.types import StringType

from config import DATA_DIR
from plotting import CORAL, NAVY, TEAL, apply_style, plt
from questions import question

PROC, VIZ = "Spark data processing", "Data visualization and insights"


def _yes_rate(column="y"):
    """Percentage of rows where a yes/no column is yes."""
    return F.round(100 * F.avg((F.col(column) == "yes").cast("int")), 2)


@question(2, "S1", PROC, "Load the bank.csv dataset into a Spark DataFrame.",
          "The separator is a semicolon and the file has a header. The schema is inferred.")
def load_data(ctx):
    df = ctx["spark"].read.csv(str(DATA_DIR / "bank.csv"), sep=";", header=True, inferSchema=True).cache()
    ctx["df"] = df
    print("rows:", df.count(), " columns:", len(df.columns), " partitions:", df.rdd.getNumPartitions())


@question(2, "S2", PROC, "Perform basic data inspection tasks such as showing the first few rows, printing the schema, and displaying a summary of numerical columns.",
          "show, printSchema and summary.")
def inspect_data(ctx):
    df = ctx["df"]
    df.show(5)
    df.printSchema()
    df.select("age", "balance", "day", "duration", "campaign", "pdays", "previous").summary().show()


@question(2, "S3", PROC, "Filter the dataset to include only clients with a balance greater than a certain threshold (e.g., 1000).",
          "A narrow transformation, so no shuffle is needed.")
def filter_balance(ctx):
    rich = ctx["df"].filter(F.col("balance") > 1000)
    print(f"clients with balance above 1000: {rich.count()} of {ctx['df'].count()}")
    rich.select("age", "job", "marital", "balance", "y").show(5)


@question(2, "S4", PROC, "Extract the month from the 'month' column and create a new column for the quarter of the year.",
          "The month is text such as 'oct'. to_date with the pattern MMM turns it into a month number, and the quarter follows. "
          "initcap is needed because the parser expects 'Oct'.")
def add_quarter(ctx):
    month_no = F.month(F.to_date(F.concat(F.lit("2010-"), F.initcap("month"), F.lit("-01")), "yyyy-MMM-dd"))
    df = ctx["df"].withColumn("month_no", month_no).withColumn("quarter", F.concat(F.lit("Q"), F.ceil(F.col("month_no") / 3)))
    df.select("month", "month_no", "quarter").distinct().orderBy("month_no").show(12)
    df.groupBy("quarter").agg(F.count("*").alias("clients"), _yes_rate().alias("subscribed_pct")).orderBy("quarter").show()


@question(2, "S5", PROC, "Group the data by job type and calculate the average balance and median age for each job category.",
          "percentile_approx with a high accuracy setting gives the exact median on data this small.")
def group_by_job(ctx):
    (ctx["df"].groupBy("job")
     .agg(F.count("*").alias("clients"), F.round(F.avg("balance"), 2).alias("average_balance"),
          F.percentile_approx("age", 0.5, 10000).alias("median_age"))
     .orderBy(F.desc("average_balance")).show())


@question(2, "S6", PROC, "Find the total number of clients for each marital status who have subscribed to a term deposit.",
          "The rate is added because the groups differ in size.")
def subscribers_by_marital(ctx):
    (ctx["df"].groupBy("marital")
     .agg(F.sum((F.col("y") == "yes").cast("int")).alias("subscribed"), F.count("*").alias("clients"),
          _yes_rate().alias("subscribed_pct"))
     .orderBy(F.desc("subscribed")).show())


@question(2, "S7", PROC, "Write a UDF that categorizes clients into age groups ('<30', '30-60', '>60') and apply it to create a new column age_group.",
          "A Python UDF, as asked. It moves every row between the JVM and Python, so in production the same rule written with when "
          "and otherwise would be faster. The code checks that both give the same groups.")
def age_group_udf(ctx):
    @F.udf(returnType=StringType())
    def to_age_group(age):
        return "<30" if age < 30 else "30-60" if age <= 60 else ">60"

    df = ctx["df"].withColumn("age_group", to_age_group("age"))
    native = F.when(F.col("age") < 30, "<30").when(F.col("age") <= 60, "30-60").otherwise(">60")
    print("rows where the UDF and the native rule disagree:", df.filter(F.col("age_group") != native).count())
    df.select("age", "age_group").show(5)
    df.groupBy("age_group").agg(F.count("*").alias("clients"), _yes_rate().alias("subscribed_pct")).show()
    ctx["df"] = df


@question(2, "S8", PROC, "Calculate the subscription rate (percentage of clients who subscribed to a term deposit) for each education level.", "Group and average a yes flag.")
def rate_by_education(ctx):
    (ctx["df"].groupBy("education").agg(F.count("*").alias("clients"), _yes_rate().alias("subscribed_pct"))
     .orderBy(F.desc("subscribed_pct")).show())


@question(2, "S9", PROC, "Identify the top 3 professions that have the highest loan default rate.",
          "The default column records credit in default. The number of defaulted clients is shown, because every group is small.")
def top_default_jobs(ctx):
    (ctx["df"].groupBy("job")
     .agg(F.count("*").alias("clients"), F.sum((F.col("default") == "yes").cast("int")).alias("defaulted"),
          _yes_rate("default").alias("default_pct"))
     .orderBy(F.desc("default_pct")).show(3))


@question(2, "S10", PROC, "Concatenate the 'job' and 'marital' columns into a new column 'job_marital'.", "concat_ws with an underscore.")
def concat_job_marital(ctx):
    ctx["df"] = ctx["df"].withColumn("job_marital", F.concat_ws("_", "job", "marital"))
    ctx["df"].groupBy("job_marital").count().orderBy(F.desc("count")).show(5, truncate=False)


@question(2, "S11", PROC, "Use string functions to convert the 'contact' column to uppercase.", "The upper function writes each value in capitals. The original column is kept, so the two can be compared.")
def uppercase_contact(ctx):
    ctx["df"].withColumn("contact_upper", F.upper("contact")).groupBy("contact", "contact_upper").count().show()


@question(2, "S12", VIZ, "Convert the Spark DataFrame to a Pandas DataFrame.",
          "toPandas brings every row to the driver. That is safe for 4,521 rows. For a large table, aggregate in Spark first.")
def to_pandas(ctx):
    pdf = ctx["df"].toPandas()
    ctx["pdf"] = pdf
    print(type(pdf).__module__, type(pdf).__name__, pdf.shape)
    print(pdf[["age", "job", "marital", "balance", "y", "age_group", "job_marital"]].head().to_string(index=False))


@question(2, "S13", VIZ, "Create a bar plot showing the count of clients by job type.", "Counted in pandas, sorted so the order is easy to read.",
          images=("clients_by_job.png",))
def plot_jobs(ctx):
    counts = ctx["pdf"]["job"].value_counts().sort_values()
    apply_style()
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.barh(counts.index, counts.values, color=TEAL)
    ax.bar_label(ax.containers[0], padding=3)
    ax.set(title="Management and blue-collar are the largest groups", xlabel="Clients")
    ax.grid(axis="y", visible=False)
    fig.savefig(ctx["out_dir"] / "clients_by_job.png", bbox_inches="tight")
    plt.close(fig)
    print(counts.sort_values(ascending=False).to_string())


@question(2, "S14", VIZ, "Analyze which month of the year has the highest number of clients contacted, and determine the success rate of the campaign in that month.", "Group by month of last contact.")
def busiest_month(ctx):
    (ctx["df"].groupBy("month").agg(F.count("*").alias("clients"), _yes_rate().alias("subscribed_pct"))
     .orderBy(F.desc("clients")).show(12))


@question(2, "S15", VIZ, "Find the average duration of contact for clients who subscribed versus those who did not.", "Group by outcome.")
def duration_by_outcome(ctx):
    (ctx["df"].groupBy("y").agg(F.round(F.avg("duration"), 1).alias("mean_seconds"),
                                F.percentile_approx("duration", 0.5, 10000).alias("median_seconds")).show())


@question(2, "S16", VIZ, "Calculate the correlation coefficient between 'age' and 'balance' to see if there's any linear relationship between these two variables.",
          "Pearson measures a straight-line relationship. Spearman, on ranks, is added because balance has extreme values.")
def age_balance_correlation(ctx):
    print("Pearson  r =", round(ctx["df"].stat.corr("age", "balance"), 4))
    print("Spearman r =", round(ctx["pdf"]["age"].corr(ctx["pdf"]["balance"], method="spearman"), 4))


@question(2, "S17", VIZ, "Analyze the proportion of clients with and without a credit default and visualize the count of defaulters and non-defaulters.",
          "Counts and shares, then a bar chart.", images=("credit_default_counts.png",))
def credit_default(ctx):
    counts = ctx["df"].groupBy("default").count().withColumn("share_pct", F.round(100 * F.col("count") / ctx["df"].count(), 2))
    counts.show()
    pdf = counts.toPandas().sort_values("count", ascending=False)
    apply_style()
    fig, ax = plt.subplots(figsize=(6, 3.8))
    bars = ax.bar(["No default", "In default"], pdf["count"], color=[NAVY, CORAL], width=0.55)
    ax.bar_label(bars, labels=[f"{n:,} ({s:.2f}%)" for n, s in zip(pdf["count"], pdf["share_pct"])], padding=3)
    ax.set(title="Very few clients have credit in default", ylabel="Clients", ylim=(0, 5000))
    ax.grid(axis="x", visible=False)
    fig.savefig(ctx["out_dir"] / "credit_default_counts.png", bbox_inches="tight")
    plt.close(fig)


@question(2, "S18", VIZ, "Investigate which contact method ('cellular', 'telephone', etc.) has the highest success rate for term deposit subscriptions.",
          "A 95 percent Wilson interval is added, because telephone is a much smaller group than cellular.")
def contact_success(ctx):
    pdf = (ctx["df"].groupBy("contact").agg(F.count("*").alias("clients"), F.sum((F.col("y") == "yes").cast("int")).alias("subscribed"))
           .toPandas())
    n, p, z = pdf["clients"], pdf["subscribed"] / pdf["clients"], 1.96
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    pdf["subscribed_pct"] = (100 * p).round(2)
    pdf["low_95"], pdf["high_95"] = (100 * (centre - half)).round(2), (100 * (centre + half)).round(2)
    print(pdf.sort_values("subscribed_pct", ascending=False).to_string(index=False))


@question(2, "S19", VIZ, "Calculate the average account balance for different age groups or the most common job types. (Use CREATE TEMPORARY VIEW in Spark SQL to query data using SQL syntax.)",
          "Both versions are answered. The view is created with SQL directly over the CSV file.")
def spark_sql_view(ctx):
    spark = ctx["spark"]
    spark.sql(f"""
        CREATE OR REPLACE TEMPORARY VIEW bank_view USING csv
        OPTIONS (path '{(DATA_DIR / "bank.csv").as_posix()}', header 'true', inferSchema 'true', sep ';')""")
    spark.sql("""
        SELECT CASE WHEN age < 30 THEN '<30' WHEN age <= 60 THEN '30-60' ELSE '>60' END AS age_group,
               COUNT(*) AS clients, ROUND(AVG(balance), 2) AS average_balance
        FROM bank_view GROUP BY 1 ORDER BY average_balance""").show()
    spark.sql("""
        SELECT job, COUNT(*) AS clients, ROUND(AVG(balance), 2) AS average_balance
        FROM bank_view GROUP BY job ORDER BY clients DESC LIMIT 5""").show()
