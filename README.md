# Financial Forecasting Frontier: Distributed ML

This project uses Hadoop MapReduce, Hive and Apache Spark on the marketing data of a Portuguese bank. It answers two questions. Which clients should the bank call first to sell a term deposit? And how can it notice unusual card payments while they arrive? The first question is answered with a Spark ML model, the second with a Spark Structured Streaming job on simulated transactions. A benchmark then measures how much parallel work speeds up Spark.

Everything ran on one Windows PC with four Spark cores. No Hadoop cluster was used. The scripts for HDFS and YARN are in the repository but have not been executed.

## Main results

| Part | Result |
|---|---|
| Hive | Tables with one partition per month. A query for May reads 1,398 of 4,521 rows |
| Analysis | 11.52% of clients subscribed. After a success in the previous campaign it was 64.3% |
| Model | Random Forest (300 trees, depth 10): test AUC 0.774, PR-AUC 0.379, F1 0.443 at a threshold of 0.19 |
| Calling order | The top 10% of the list contains 38.5% of the subscribers, a lift of 3.82 |
| Streaming | 1,985 transactions, 35 alerts: all 30 planted anomalies and 5 false alarms (precision 0.857, F1 0.923) |
| Partitions | 1.81 million rows: 4 partitions took 0.65 s, 2.02 times faster than 1. With 16 the job was 1.64 times slower than with 4 |

The accuracy of the model is 87.0%, lower than the 88.5% of always answering "no". Its use is the ranking of clients. Gradient boosting had a better PR-AUC on the test set (0.429) but a lower one on the validation set, which I had chosen as the rule. With 104 subscribers in the test set, the data cannot show which one is better.

![Lift by decile and cumulative gains on the test set](reports/figures/fig_19_lift_and_gains.png)

![Run time and speed-up for different numbers of partitions](reports/figures/fig_21_parallelism_benchmark.png)

## Data

The data is the Bank Marketing dataset by S. Moro, R. Laureano and P. Cortez from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing) (DOI [10.24432/C5K306](https://doi.org/10.24432/C5K306), licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). It is included in `data/`:

- `bank.csv` with 4,521 clients and 17 columns, used for the analysis and the models
- `bank-full.csv` with 45,211 clients, used for the comparison between years and the benchmark

The columns are described in [data/README.md](data/README.md). The transactions in `streaming/input/` are simulated and are not part of the UCI data.

## Approach

1. **Storage:** five MapReduce jobs in Python, run as local processes, and Hive tables stored as Parquet.
2. **Analysis:** Spark SQL and DataFrames, with chi-square tests. The file has no year, but `bank-full.csv` is sorted by date. Reconstructing the year showed that the subscription rate in May was 3.2% in 2008 and 57.3% in 2010, so the month partly stands in for the year.
3. **Model:** 16 candidates from logistic regression, random forests and gradient boosting, with a 60/20/20 split. The model and the threshold were chosen on the validation set. This is a pre-call model: the call duration is left out, because nobody knows it before the call. With it, the AUC would rise by 0.13 to 0.14.
4. **Streaming:** 5-minute windows per customer, a watermark and five rules. The same rules in batch mode give the same 35 alerts.
5. **Parallelism:** the same query with 1 to 16 partitions on four cores and on one core, seven timed runs each.

The course also set 67 questions in five documents. They are answered with code, output and interpretation in `reports/parts/`.

## Repository structure

```text
├── data/            UCI files and their description
├── src/             Hive, analysis, models, streaming, benchmark, answers to the questions
├── scripts/         set-up, pipeline, benchmark, prediction, notebook
├── notebooks/       executed notebook
├── hadoop/          MapReduce jobs (run locally) and cluster scripts (not executed)
├── hive_warehouse/  Hive tables as Parquet
├── models/          saved Spark pipeline, model comparison, predictions
├── streaming/       input files and alerts
├── benchmarks/      timings
├── artifacts/       result tables and the output of every question
├── reports/         report, five part documents, figures
├── slides/          presentation
└── docs/            reflective summary
```

## How to run

Spark 4.3 needs Java 17 or later and Python 3.11 or later. I tested with OpenJDK 25 and Python 3.13 on Windows 11. `JAVA_HOME` must be set.

```bash
git clone https://github.com/miteshchvm/financial-forecasting-frontier.git
cd financial-forecasting-frontier
python -m venv .venv
.venv\Scripts\activate          # Linux or macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/setup_env.py
```

`setup_env.py` checks Java, Spark and the data. On Windows it also downloads `winutils.exe` and `hadoop.dll`, which Hive support needs there.

Score eight clients with the saved model (about 15 seconds):

```bash
python scripts/predict_example.py
```

Run a MapReduce job, the full pipeline, or only the benchmark:

```bash
python hadoop/mapreduce/run_local.py
python scripts/run_pipeline.py
python scripts/run_benchmark.py
```

The pipeline and the benchmark overwrite the saved results, and their timings depend on the machine.

## Read more

- [Notebook](notebooks/Financial_Forecasting_Frontier_Distributed_ML.ipynb)
- Report: [PDF](reports/Financial_Forecasting_Frontier_Report.pdf), [Word](reports/Financial_Forecasting_Frontier_Report.docx), [Markdown](reports/Financial_Forecasting_Frontier_Report.md)
- Answers to the five question documents: [Part 1](reports/parts/Part_1_Hadoop_and_Hive.docx), [Part 2](reports/parts/Part_2_Spark_EDA.docx), [Part 3](reports/parts/Part_3_Predictive_Modelling.docx), [Part 4](reports/parts/Part_4_Real_Time_Transactions.docx), [Part 5](reports/parts/Part_5_Data_Parallelism.docx)
- Slides: [PDF](slides/Financial_Forecasting_Frontier_Slides.pdf), [PowerPoint](slides/Financial_Forecasting_Frontier_Slides.pptx)
- [Reflective summary](docs/REFLECTIVE_SUMMARY.md)

Presentation video: link to be added.

## Limitations

- HDFS, YARN and HiveServer2 were not used. Hive ran inside Spark with a local metastore.
- The test set has only 104 subscribers. The 95% interval of the AUC is 0.721 to 0.823.
- The random split mixes the years 2008 to 2010, so the model would probably do worse on a later campaign.
- The transactions and anomalies are simulated, and I knew the anomalies when I wrote the rules. The alert results check the pipeline and say nothing about real fraud.
- There is no cost model, no control group and no fairness check. The project is not meant for real banking decisions.

## Author

Mitesh Chavan, MS in Computer Science: Machine Learning & AI Engineering, AlmaBetter. December 2026.
