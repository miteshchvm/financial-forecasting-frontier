# Financial Forecasting Frontier: Distributed ML

**Hive storage, Spark analysis, a term-deposit model, streaming alerts and a parallelism benchmark on the UCI Bank Marketing data**

**Module 7: Distributed Machine Learning · Project ID 96**  
**Author:** Mitesh Chavan · **Date:** December 2026  
**GitHub:** https://github.com/miteshchvm/financial-forecasting-frontier  
**Presentation video:** `link to be added`

---


---


# Contents

- Executive summary
- 1. Business context and problem statement
- 2. Dataset, provenance and data quality
- 3. Architecture: what ran locally and what a cluster would use
- 4. Data management with Hadoop MapReduce and Hive
- 5. Exploratory analysis with Spark
- 6. Predictive modelling with Spark ML
- 7. Real-time transaction analysis with Structured Streaming
- 8. Data parallelism and efficiency
- 9. Challenges and lessons: a reflective summary
- 10. Limitations and responsible use
- 11. Future work
- 12. Conclusion
- Appendix A. How to repeat the project
- Appendix B. Metrics, formulas and thresholds
- Appendix C. Links and files
- Appendix D. Where each official question is answered
- References

This report summarises the Module 7 project. The numbers, tables and charts come from the executed notebook (`notebooks/Financial_Forecasting_Frontier_Distributed_ML.ipynb`) and the scripts in `scripts/`. The notebook also shows the code and the intermediate outputs. The figures are in `reports/figures/`, and the supporting tables are in `artifacts/`, `models/`, `streaming/output/` and `benchmarks/`.


# Executive summary

The brief for this project asks for five things: storage and queries with Hadoop and Hive, exploratory analysis with Spark, predictive modelling with Spark ML, real-time transactions with Spark Streaming, and faster processing through data parallelism. I built all five on the UCI Bank Marketing dataset. It holds 4,521 records from the phone campaigns of a Portuguese bank between May 2008 and November 2010. The target is whether a client subscribed to a term deposit.

The main result is a Spark ML model that puts a call list in a better order and uses only information available before the call. The selected model is a random forest with 300 trees and depth 10, chosen by validation PR-AUC. On the test set it reaches a ROC-AUC of 0.774, a PR-AUC of 0.379, an accuracy of 87.0%, a precision of 43.5%, a recall of 45.2% and an F1 of 0.443, at a threshold of 0.19 that was tuned on the validation set. The 10% of test clients with the highest scores contain 40 of the 104 subscribers. **Calling only these clients would reach 38.5% of all subscribers, a lift of 3.82** over the average rate of 11.5%. The top 20% contain 54.8%.

I left the call duration out of the model. It is the numeric column with the strongest link to the target (r = 0.40, with a median of 442 seconds for subscribers and 167 for the others), but it is only known after the call. With duration, the test AUC of the same model types rises from about 0.76 to about 0.90. That gain comes from leakage, so I report those models only for comparison. The selected model can order the calls within a running campaign. It does not forecast a campaign before it starts, and it says nothing about causes.

For the streaming part, a Spark Structured Streaming job reads a simulated 30-minute feed of 1,985 card transactions, built from 300 real client profiles and split into 15 JSON files. It uses 5-minute windows, a 10-minute watermark and five rules. The job raised 35 alerts. It found all 30 planted anomalies and gave 5 false alarms (precision 0.857, recall 1.000, F1 0.923). The false alarms are foreign-travel cases that I had planted as difficult examples. The anomalies are synthetic, and I knew them when I set the rules. The result therefore checks the pipeline and does not measure real fraud detection. The same rules in batch mode give the same 35 alerts.

Hive stores the data as Parquet tables with one partition per contact month. A query for May opens only that partition and reads 1,398 of 4,521 rows. For the parallelism test I copied `bank-full.csv` 40 times, which gives 1.81 million rows. On four cores, going from one to four input partitions cut the median run time from 1.30 s to 0.65 s, which is 2.02 times faster. Eight partitions were slower than four, and sixteen were 1.64 times slower than four, because the extra tasks add overhead without adding cores. On a single core, more partitions did not help.

The course also supplied five question documents with 67 questions. I answer each question with code, output and interpretation in five Word files in `reports/parts/`. This report covers the main results, the design and the limits. Appendix D lists where every question is answered.

> **Scope**: Everything ran on one Windows PC. The Hive catalog, HiveQL, Spark, Spark ML and Structured Streaming were executed. The MapReduce programs ran as local mapper and reducer processes. No HDFS, YARN or HiveServer2 daemon ran, and the cluster scripts in `hadoop/` have not been executed.


## At a glance


| Dimension | Result |
| :--- | :--- |
| Dataset | UCI Bank Marketing `bank.csv`: 4,521 clients × 17 columns; 0 missing, 0 duplicates; 521 subscribers (11.52%) |
| Hadoop MapReduce | Five Hadoop Streaming jobs in Python (`hadoop/mapreduce/`), run locally with four mapper processes, a combiner and a reducer |
| Hive warehouse | `bankdb.bank_clients` and `bankdb.bank_full`, Parquet, partitioned by `month` (12 partitions each); HiveQL + partition pruning verified |
| Spark EDA | 12 figures from the EDA module (10 EDA + architecture + Hive partitions); chi-square association tests; strongest: `poutcome` (V = 0.293), `month` (0.235), `contact` (0.139), `job` (0.124) |
| Model | Spark ML Random Forest (300 trees, depth 10), pre-call features; stratified 60/20/20 split; threshold 0.19 tuned on validation |
| Test performance | AUC 0.774 · PR-AUC 0.379 · accuracy 87.0% · precision 43.5% · recall 45.2% · F1 0.443 |
| Business impact | Top decile: 38.5% of subscribers at 3.82× lift; top 20%: 54.8% of subscribers |
| Streaming | 1,985 simulated transactions, 15 files, 9 micro-batches, 35 alerts, precision 0.857, recall 1.000; batch parity exact |
| Parallelism | 1.81M rows; local[4] 1→4 partitions: 1.30s → 0.65s (2.02×); 16 partitions: 1.06s (1.64× slower than 4) |
| Stack | PySpark 4.3.0 · Hive catalog (embedded Derby) · OpenJDK 25 · Python 3.13.5 · local[4] on one Windows PC |


# 1. Business context and problem statement

Retail banks run direct-marketing campaigns to sell term deposits. Every call costs the time of an agent, and most calls do not lead to a sale. In this dataset 11.52% of the contacted clients subscribed. The bank would like to know which clients to call first, and how many of the subscribers it can reach with a limited number of calls. Card transactions need a faster answer. Unusual activity should be noticed while it happens and not in a report on the next day.

The brief lists five objectives. The table shows what I built for each one and where to find it.


| Objective (from the brief) | What was implemented | Where to look |
| :--- | :--- | :--- |
| 1. Data analysis and management with Hadoop & Hive | Five MapReduce jobs; Hive tables, HiveQL queries and `EXPLAIN` partition pruning; HDFS/Hive/YARN scripts for a cluster (not executed) | Section 4; `hadoop/`; `src/hive_layer.py`; `reports/parts/Part_1…` |
| 2. EDA with Spark | Spark SQL/DataFrame aggregations, chi-square/Cramér's V association tests, 12 figures | Section 5; `src/eda.py`; `reports/parts/Part_2…` |
| 3. Predictive modelling with Spark ML | Spark ML pipelines: LR, RF, GBT; stratified 60/20/20; validation-based selection and threshold; cross-validation; save/load; parity check | Section 6; `src/modeling.py`; `reports/parts/Part_3…` |
| 4. Real-time transaction analysis | Structured Streaming: file source, watermark, 5-minute windows, 5 rules, batch parity; model predictions in a stream; late data | Section 7; `src/streaming.py`; `reports/parts/Part_4…` |
| 5. Data parallelism | Repartition/shuffle benchmark on 1.81M rows, `local[4]` vs `local[1]`, 7 interleaved repeats; parallel training; resource monitoring; job scheduling | Section 8; `src/benchmark.py`; `reports/parts/Part_5…` |

**Why distributed tools?** A bank handles millions of transactions per day, and its campaign history grows with every campaign. At that size, one script on one machine becomes too slow or runs out of memory. Distributed systems split the storage, the computation and the state of a stream across machines. Hive and Spark give all parts of the work a shared table definition and one programming interface, and Structured Streaming applies the same DataFrame operations to continuous input. The sample used here has only 4,521 rows and would not need any of this. I therefore also use a table with 45,211 rows and a copy with 1.81 million rows to measure the effect of partitions. The price of a distributed system is more complexity, which Sections 8 and 9 discuss.

**Why term deposits and not loan default?** The brief mentions 'customer behavior, loan default probabilities, or other trends'. The `default` column has only 76 positive rows (1.7%), too few for a credible model. It also records an existing credit status and not a later default. The subscription column `y` is the documented target of the dataset and fits the question of whom to call. The rest of the report is therefore about `y`.


# 2. Dataset, provenance and data quality


## 2.1 Source, license and citation

The `bank.csv` described in the brief is the Bank Marketing dataset from the UCI Machine Learning Repository (Moro, Laureano & Cortez, 2011; updated 2014), DOI [10.24432/C5K306](https://doi.org/10.24432/C5K306). The project page links a copy on Google Drive. I used the original from UCI, downloaded on 21 December 2026, which has the same 17 columns. I did not compare the two files byte by byte. The data is included in `data/` with the original `bank-names.txt`. Its licence is CC BY 4.0, and the sources are cited here, in the README and in `data/README.md`.

According to UCI, `bank.csv` is a 10% random sample (4,521 rows) of `bank-full.csv` (45,211 rows). I use `bank.csv` for the exploratory analysis, the Hive queries and the models. `bank-full.csv` serves for the comparison between years (Section 4.4) and as the workload for the parallelism, monitoring and scheduling measurements (Section 8). I never evaluate a model on it, because it contains the rows of `bank.csv` and would leak training data.


## 2.2 Schema and quality


*Table 1. Schema of `bank.csv` as confirmed by Spark. The brief describes exactly these 17 columns.*

| Column | Type | Description / notes |
| :--- | :--- | :--- |
| age | int | Client age (19–87) |
| job | string | Job type (12 levels: admin., blue-collar, …, unknown) |
| marital | string | divorced / married / single (divorced includes widowed) |
| education | string | primary / secondary / tertiary / unknown |
| default | string | Credit in default? no / yes (76 yes: no signal for y) |
| balance | int | Average yearly balance in € (−3,313 to 71,188; can be negative) |
| housing | string | Housing loan? no / yes |
| loan | string | Personal loan? no / yes |
| contact | string | cellular / telephone / unknown |
| day | int | Last contact day of the month (1–31) |
| month | string | Last contact month (jan … dec); the Hive partition key |
| duration | int | Last call duration in seconds (4–3,025): known only after the call |
| campaign | int | Contacts during this campaign for this client (1–50) |
| pdays | int | Days since previous-campaign contact; −1 = never contacted (81.95%) |
| previous | int | Contacts before this campaign (0–25) |
| poutcome | string | Prior campaign outcome: failure / other / success / unknown |
| y | string | TARGET: subscribed to term deposit? no 4,000 (88.48%) / yes 521 (11.52%) |

Spark finds no missing values and no duplicate rows in 4,521 rows and 17 columns (`artifacts/eda/data_quality.json`). The ranges are plausible. Two columns need care. `pdays = -1` appears for 3,705 clients (81.95%) and means that the client was never contacted before, so it is not a number of days. `duration` is measured during the call. There are also 366 negative and 357 zero balances, so I added a signed log transform of the balance to the numeric features.

> **Ethics and responsible use**: The records are anonymised campaign histories without names, account numbers, addresses or transactions. They come from one Portuguese bank between May 2008 and November 2010, so the patterns belong to that market and time. This is a student project and no production system for credit, marketing or fraud decisions. The transaction stream in Section 7 is synthetic and not part of the UCI data.


# 3. Architecture: what ran locally and what a cluster would use

The project has one layer for each task: partitioned storage, a shared catalogue with SQL, batch analysis and modelling, stream processing, and a measurement of how partitions affect the run time. Figure 1 shows the data flow. Table 2 lists what ran locally and what a cluster would use in its place.

![Figure 1](figures/fig_01_architecture.png)

*Figure 1. Architecture of the project. Hive-managed storage feeds the Spark batch and ML work, the streaming job and the benchmark. The local run uses `file://` storage and an embedded Hive metastore. The scripts in `hadoop/` map the same layers to HDFS and a remote metastore.*


*Table 2. What ran locally and the cluster equivalent. Both use the same HiveQL and Spark code. Only the master, the warehouse URI and the metastore URI change.*

| Layer | Local implementation (executed) | Cluster mapping (`hadoop/`, not executed here) |
| :--- | :--- | :--- |
| Storage | `file://` + Hive-managed Parquet in `hive_warehouse/bankdb.db/` | HDFS: `/data/bank/` raw CSVs, `/warehouse/bankdb.db/` managed tables |
| Catalog / metastore | Embedded Apache Derby Hive metastore under `.runtime/hive_metastore/` | Hive Metastore service (`thrift://hive-metastore:9083`), PostgreSQL/MySQL backed |
| Query | HiveQL via Spark's Hive catalog (`spark.sql.catalogImplementation=hive`) | HiveServer2 / Beeline or Spark SQL against the same metastore |
| Batch + ML | PySpark 4.3, `local[4]`, Spark SQL + Spark MLlib | YARN or Kubernetes, same `src/` code via `FF_MASTER`, `FF_WAREHOUSE`, `FF_HIVE_METASTORE_URI` |
| Streaming | File source, watermark, 5-minute windows, memory sink | Kafka source (`readStream.format("kafka")`), Kafka/Delta/JDBC sink |

**What did not run.** No HDFS NameNode or DataNode, YARN ResourceManager or HiveServer2 daemon ran on this PC, and Docker was not available. Hive catalog, HiveQL, partitioned tables, Spark ML and Structured Streaming ran against local storage. For a real cluster, `hadoop/` contains scripts for the upload to HDFS (`01`), the external Hive tables (`02`), the HiveQL queries (`03`), `spark-submit` on YARN (`04`) and Hadoop Streaming on YARN (`05`). I checked that they match the code in `src/`, but they have not been executed. Section 10 lists this again as a limitation.

**Why Spark?** Spark has one interface for batch work, machine learning and streaming, so the same rules can be tested in batch and used in a stream. It also keeps intermediate data in memory. The costs are the start-up time of the JVM and the data exchange between tasks. For 4,521 rows, pandas would be the simpler and faster tool. The advantage of the Spark code is that it also handles the 1.81 million rows of Section 8 and could move to a cluster without a rewrite.


# 4. Data management with Hadoop MapReduce and Hive


## 4.1 MapReduce with Hadoop Streaming

Part 1 of the question documents asks for MapReduce programs in Python. The mappers and reducers in `hadoop/mapreduce/` read lines from standard input and write key-value pairs to standard output, as Hadoop Streaming expects. `run_local.py` splits `bank.csv` into four parts, runs one mapper process per part, applies a combiner, sorts by key and runs the reducer. The data flow is the same as on a cluster, but it runs on one machine and without HDFS or YARN.


*Table 3. MapReduce results (`artifacts/questions/part1/`). In the first job the combiner reduced the records sent to the reducer from 4,521 to 48.*

| Job | Result |
| :--- | :--- |
| Average balance by job | Highest: retired €2,319, housemaid €2,084, management €1,767. Blue-collar has €1,085. The same averages come from Hive (V10) and Spark (S5). |
| Housing loan by education | Secondary 1,430 with and 876 without; primary 383 / 295; tertiary 663 / 687; unknown 83 / 104 |
| Clients contacted per month, by subscription | May has the most: 1,305 without and 93 with a subscription |
| Average call duration by previous outcome | Success 339 s, other 274 s, unknown 262 s, failure 254 s |
| Age and balance | Average balance rises from €1,064 (ages 20–29) to €3,003 (70 and over), but the correlation is only 0.084 |


## 4.2 The Hive warehouse

`src/hive_layer.py` creates the database `bankdb` and loads both datasets as Hive-managed Parquet tables, `bank_clients` and `bank_full`. Each has 12 partitions, one per contact month. `SHOW PARTITIONS` and `DESCRIBE FORMATTED` confirm the partitions and the schema. The files can be seen in the repository under `hive_warehouse/bankdb.db/bank_clients/month=<m>/`.

The queries in `hadoop/03_hiveql_queries.sql` produce the tables below. In the local run they go through Spark's Hive catalog.


## 4.3 HiveQL results


*Table 4. HiveQL query 1: summary by target. Subscribers are slightly older (42.5 against 41.0 years) and have higher balances (€1,572 against €1,403). Their calls are 2.4 times longer (553 s against 226 s).*

| Outcome | Clients | Avg balance (€) | Avg duration (s) | Avg age |
| :--- | ---: | ---: | ---: | ---: |
| no | 4,000 | 1403 | 226 | 41.0 |
| yes | 521 | 1572 | 553 | 42.5 |


*Table 5. HiveQL query 2: subscription rate by job. Retired clients and students subscribe about three times as often as blue-collar clients.*

| Job | Clients | Subscribers | Rate |
| :--- | ---: | ---: | ---: |
| retired | 230 | 54 | 23.5% |
| student | 84 | 19 | 22.6% |
| unknown | 38 | 7 | 18.4% |
| management | 969 | 131 | 13.5% |
| housemaid | 112 | 14 | 12.5% |
| admin. | 478 | 58 | 12.1% |
| self-employed | 183 | 20 | 10.9% |
| technician | 768 | 83 | 10.8% |
| unemployed | 128 | 13 | 10.2% |
| services | 417 | 38 | 9.1% |
| entrepreneur | 168 | 15 | 8.9% |
| blue-collar | 946 | 69 | 7.3% |


*Table 6. HiveQL query 3: contacts and subscription rate per month. May holds 31% of all rows. The months with the highest rates have very few contacts.*

| Month partition | Clients | Subscribers | Rate |
| :--- | ---: | ---: | ---: |
| jan | 148 | 16 | 10.8% |
| feb | 222 | 38 | 17.1% |
| mar | 49 | 21 | 42.9% |
| apr | 293 | 56 | 19.1% |
| may | 1,398 | 93 | 6.7% |
| jun | 531 | 55 | 10.4% |
| jul | 706 | 61 | 8.6% |
| aug | 633 | 79 | 12.5% |
| sep | 52 | 17 | 32.7% |
| oct | 80 | 37 | 46.2% |
| nov | 389 | 39 | 10.0% |
| dec | 20 | 9 | 45.0% |


*Table 7. HiveQL query 5: combinations of job and education with the highest rates, for groups of at least 50 clients. The groups have between 51 and 787 clients, so the rates of the small ones are uncertain.*

| Job | Education | Clients | Rate |
| :--- | :--- | ---: | ---: |
| retired | secondary | 105 | 20.9% |
| retired | primary | 80 | 20.0% |
| self-employed | tertiary | 88 | 17.1% |
| management | tertiary | 787 | 14.4% |
| housemaid | primary | 57 | 14.0% |
| admin. | tertiary | 51 | 13.7% |
| admin. | secondary | 393 | 12.2% |
| entrepreneur | secondary | 58 | 12.1% |


## 4.4 The Hive questions, and a warning about the months

The question document asks for a separate database, `banking_data`, with a table `client_info` and a set of queries. All answers are in `reports/parts/Part_1_Hadoop_and_Hive.docx`. One of them changes how the rest of this report should be read. The dataset has no year column, but UCI documents that `bank-full.csv` is ordered by date from May 2008 to November 2010. The month steps backwards exactly twice in that file, so the year of every row can be derived.


*Table 8. Clients contacted per year in `bank-full.csv`. The year is inferred from the row order. May to November are the months all three years share.*

| Year | Clients, May to November | Change | Subscribed (all months) |
| :--- | ---: | ---: | ---: |
| 2008 | 27,716 |  | 5.1% |
| 2009 | 8,213 | −70.4% | 17.1% |
| 2010 | 1,607 | −80.4% | 51.6% |

The bank contacted far fewer clients each year, and a much larger share of them subscribed. This matters for the monthly figures. In May the subscription rate was 3.2% in 2008, 9.6% in 2009 and 57.3% in 2010. Most May calls were made in 2008, so the low rate for May is largely an effect of that year. The column `month` partly stands in for the year, which the model cannot see.


## 4.5 Partition pruning

Partition pruning means that a query opens only the partitions it needs. `EXPLAIN SELECT COUNT(*) FROM bank_clients WHERE month = 'may'` contains a `PartitionFilters` entry, and the query reads 1,398 rows from the May partition, 30.9% of the 4,521 rows in the table. On a very large warehouse, skipping eleven of twelve partitions can save more time than adding cores.

![Figure 2](figures/fig_02_hive_partitions.png)

*Figure 2. Rows and subscription rate per month partition, read back from `bankdb.bank_clients`. The May partition holds 1,398 rows and has a rate of 6.7%.*

> **Hive and Hadoop in this run**: The Hive catalog, HiveQL, partitions and pruning were executed. HDFS and HiveServer2 were not. The storage is local and the metastore is embedded Derby. The scripts for a real cluster are in `hadoop/`.


# 5. Exploratory analysis with Spark

All aggregations in this section run in Spark. I used SciPy only for the chi-square statistic and Cramér's V, calculated from contingency tables that Spark builds.


## 5.1 Class balance, job and demographics

![Figure 3](figures/fig_03_target_distribution.png)

*Figure 3. Class balance: 521 subscribers (11.5%) and 4,000 non-subscribers. Accuracy alone would mislead, so I also use AUC, PR-AUC, precision and recall.*

The positive rate is 11.52%, or one subscriber for every 7.7 other clients. A rule that always says 'no' has an accuracy of 88.5% and finds nobody. I therefore select the model by PR-AUC and tune the decision threshold, because the default of 0.5 would miss most subscribers.

![Figure 4](figures/fig_04_subscription_by_job.png)

*Figure 4. Subscription rate by job. Retired clients (23.5%) and students (22.6%) are far above the average of 11.5%. Blue-collar clients have the lowest rate (7.3%). With 946 clients they are the second-largest group after management (969).*

![Figure 5](figures/fig_05_subscription_education_marital.png)

*Figure 5. Education and marital status. The differences are small (Cramér's V ≈ 0.06 for both).*

Job and education say something about who subscribes, but the effects are too small to select clients by them alone. The outcome of the previous campaign, the contact channel and the month have stronger links with the target. The next two figures show them.


## 5.2 Timing, contact channel and prior outcomes

![Figure 6](figures/fig_06_monthly_volume_and_rate.png)

*Figure 6. Contacts per month (bars) and subscription rate (line). May has 1,398 clients (31% of the file) and a rate of only 6.7%. The months with the highest rates (October 46%, December 45%, March 43%) have very few contacts.*

![Figure 7](figures/fig_07_subscription_contact_poutcome.png)

*Figure 7. Contact channel and outcome of the previous campaign. After a previous success the rate is 64.3%. With an unknown contact channel it is 4.6%.*

The outcome of the previous campaign is the strongest categorical signal. Of the 129 clients with `poutcome = success`, 64.3% subscribed again, compared with 9.1% of the 3,705 clients with `unknown`. A call centre can use this directly and call the earlier subscribers first. The contact channel needs more care. Cellular and telephone have rates of about 14%, and `unknown` has 4.6%. But `unknown` appears almost only in the early calls of 2008, so its low rate also reflects the period.


## 5.3 Call duration and leakage

![Figure 8](figures/fig_08_duration_by_target.png)

*Figure 8. Call duration by outcome. The median is 442 s for subscribers and 167 s for the others (r = 0.40). The duration is only known after the call, so the selected model does not use it.*

![Figure 9](figures/fig_09_balance_age_by_target.png)

*Figure 9. Balance and age by outcome. Subscribers have higher balances (median €710 against €419) and are slightly older (mean 42.5 against 41.0).*

The correlation between call duration and the target is 0.40, stronger than for any other numeric column. A model with duration scores well but is useless for planning calls, because nobody knows the duration in advance. Section 6.7 shows how much it inflates the result (0.13 to 0.14 in AUC for the same type of model). The balance is strongly skewed and has 366 negative values, which is the reason for the signed log transform.


## 5.4 Correlations and association tests

![Figure 10](figures/fig_10_correlation_heatmap.png)

*Figure 10. Pearson correlations computed with Spark. Duration has the strongest linear correlation with the target. `was_contacted_before` replaces `pdays`, whose value −1 is not a number of days.*

![Figure 11](figures/fig_11_association_strength.png)

*Figure 11. Cramér's V from chi-square tests on Spark contingency tables. `poutcome` (0.293), `month` (0.235), `contact` (0.139) and `job` (0.124) have the strongest associations. `default` has none (p = 1.0).*


*Table 9. Chi-square tests of independence against `y` (n = 4,521). Cramér's V measures the strength of the association. With so many rows, even a tiny association can be significant, so V matters more than the p-value.*

| Feature | χ² | df | p-value | Cramér's V | Min expected | Note |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| poutcome | 386.9 | 3 | 1.54e-83 | 0.293 | 14.9 |  |
| month | 250.5 | 11 | 2.20e-47 | 0.235 | 2.3 | small expected counts |
| contact | 87.9 | 2 | 8.30e-20 | 0.139 | 34.7 |  |
| job | 69.0 | 11 | 1.90e-10 | 0.124 | 4.4 | small expected counts |
| housing | 48.9 | 1 | 2.71e-12 | 0.104 | 226.1 |  |
| loan | 21.9 | 1 | 2.91e-06 | 0.070 | 79.6 |  |
| marital | 19.0 | 2 | 7.37e-05 | 0.065 | 60.9 |  |
| education | 15.2 | 3 | 0.002 | 0.058 | 21.6 |  |
| default | 0.0 | 1 | 1.000 | 0.000 | 8.8 |  |

Two points need care. With 4,521 rows it is easy to get a significant p-value, so I look at Cramér's V and at the rates themselves. And `month` and `day` show when the bank chose to call. That choice depends on the call lists and the campaign plan, and Section 4.4 shows that `month` also stands in for the year. These columns help to predict the past outcome, but moving a call to another month would not change the result in the same way.


## 5.5 Number of calls and earlier contact

![Figure 12](figures/fig_12_campaign_previous.png)

*Figure 12. The rate falls with repeated calls in the current campaign (13.8% with one contact, 7.2% with six or more). It is higher for clients with earlier contacts (17.8% with one, about 25% with two or more).*

Clients who were called many times in the same campaign subscribed less often: 13.8% with one contact and 7.2% with six or more. Contact in an earlier campaign goes with a higher rate: 17.8% with one previous contact, 25.9% with two and 24.6% with three or more. The model therefore gets `campaign`, `previous`, `pdays` and `poutcome` as features. These are observations and do not prove that fewer calls would raise the rate.


## 5.6 The EDA question document

The 19 questions of Part 2 are answered one by one in `reports/parts/Part_2_Spark_EDA.docx`. These results add to the charts above:

- A balance above €1,000: 1,481 clients, about a third of the file.
- Quarters: the second quarter has 2,222 contacts and the lowest success rate, 9.2%. The first quarter has 419 contacts and 17.9%.
- Marital status: married clients give the most subscribers (277) because they are the largest group. Their rate is the lowest, 9.9%, against 14.0% for single and 14.6% for divorced clients.
- Age groups: clients over 60 subscribe at 37.8% (127 clients), those under 30 at 15.4% and those from 30 to 60 at 10.2%.
- Credit default: entrepreneurs (4.2%), unemployed (2.3%) and self-employed (2.2%) have the highest shares, but these are only 7, 3 and 4 people.
- Contact method: telephone (14.6%) and cellular (14.4%) are tied, because their 95% intervals overlap almost completely.
- Age and balance: Pearson 0.084 and Spearman 0.076, so there is no useful relationship.


## 5.7 What the EDA changed in the model

- Only 11.5% of the clients subscribed. I judge the models by PR-AUC and ROC-AUC, tune the threshold on the validation set and report precision and recall at that threshold.
- The categorical columns carry the strongest signals, so all nine are one-hot encoded in the pipeline.
- `default` has no link with the target. I kept it for completeness and expect it to have almost no importance.
- `duration` leaks the outcome. The selected model does not use it, and I measure its effect separately.
- `pdays = −1` is a code and not a number of days. I added the column `was_contacted_before` and kept the raw `pdays`.
- The balance is skewed and can be negative, so I added `balance_log = sign(balance) × log1p(|balance|)`.
- `day` and `month` describe the timing of the campaign. I use them as features but draw no conclusions about causes.


# 6. Predictive modelling with Spark ML


## 6.1 Problem, target and features

The task is a binary classification: did the client subscribe (`y = yes`) or not? The model may use the client's attributes, the history of earlier campaigns, the planned contact channel and the timing of the call. It may not use `duration`. The columns `day`, `month` and `campaign` are known when a call is planned or the campaign is already running, so the model fits the ordering of calls within a campaign. A forecast before the campaign starts would have to drop them as well (see Section 10). I call this the pre-call model.

The numeric features are `age`, `balance`, `day`, `campaign`, `pdays`, `previous`, `balance_log` and `was_contacted_before`. The categorical features are `job`, `marital`, `education`, `default`, `housing`, `loan`, `contact`, `month` and `poutcome`, one-hot encoded with `dropLast=True` and `handleInvalid="keep"`. The models for the leakage check also get `duration_log = log1p(duration)`.


## 6.2 Validation design

Within each class, the rows get a random order with a fixed seed and are split 60/20/20 into training (2,713), validation (904) and test (904). Each part has the same 11.52% of subscribers. I chose the model and the threshold on the validation set only. Table 10 also shows the test scores of every candidate, but they played no part in the choice. As a check, the best threshold on the test set is also 0.19, so choosing it on the validation set cost nothing here.

![Figure 13](figures/fig_13_split_and_class_balance.png)

*Figure 13. The stratified 60/20/20 split: 2,713 clients for training, 904 for validation and 904 for testing, each with 11.5% subscribers. The test set has 104 subscribers.*


## 6.3 Candidate models and selection

I trained sixteen candidates with Spark MLlib: logistic regression with four strengths of L2 regularisation, random forests with depths from 6 to 12 and 200 or 300 trees, gradient-boosted trees with 50 and 100 iterations, a version of each family with class weights, and two post-call models that include the duration. All use the same split and the same preprocessing, with scaling only for logistic regression. The rule was to select the pre-call model with the highest validation PR-AUC. Validation AUC and then validation F1 would have broken a tie.


*Table 10. All models on the validation and test sets. The highlighted row is the selected model. 'no' marks post-call models that cannot be used before a call, and 'reference' is the scikit-learn check. More decimals are in `models/model_comparison.csv`.*

| Model | Deployable | Val AUC | Val PR-AUC | Val F1 | Test AUC | Test PR-AUC | Test F1 | Test Acc. |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LR pre-call (reg=0.01) | yes | 0.718 | 0.355 | 0.393 | 0.749 | 0.367 | 0.427 | 86.6% |
| LR pre-call (reg=0.05) | yes | 0.716 | 0.354 | 0.385 | 0.753 | 0.367 | 0.416 | 85.4% |
| LR pre-call (reg=0.20) | yes | 0.713 | 0.358 | 0.407 | 0.761 | 0.368 | 0.409 | 85.3% |
| LR pre-call (reg=0.50) | yes | 0.710 | 0.354 | 0.377 | 0.762 | 0.370 | 0.416 | 85.1% |
| LR pre-call weighted (reg=0.05) | yes | 0.716 | 0.352 | 0.379 | 0.750 | 0.358 | 0.406 | 87.1% |
| RF pre-call (200 trees, depth 6) | yes | 0.741 | 0.374 | 0.417 | 0.768 | 0.373 | 0.438 | 86.4% |
| RF pre-call (200 trees, depth 8) | yes | 0.751 | 0.384 | 0.453 | 0.771 | 0.375 | 0.444 | 86.7% |
| RF pre-call (200 trees, depth 10) | yes | 0.761 | 0.384 | 0.426 | 0.776 | 0.375 | 0.437 | 87.2% |
| RF pre-call (300 trees, depth 10) | yes | 0.759 | 0.403 | 0.441 | 0.774 | 0.379 | 0.443 | 87.0% |
| RF pre-call (200 trees, depth 12) | yes | 0.764 | 0.384 | 0.425 | 0.775 | 0.367 | 0.431 | 86.8% |
| RF pre-call weighted (200 trees, depth 8) | yes | 0.688 | 0.333 | 0.327 | 0.737 | 0.325 | 0.363 | 81.8% |
| GBT pre-call (50 iterations, depth 4) | yes | 0.736 | 0.361 | 0.411 | 0.766 | 0.429 | 0.422 | 85.7% |
| GBT pre-call (100 iterations, depth 4) | yes | 0.733 | 0.364 | 0.381 | 0.770 | 0.421 | 0.410 | 81.5% |
| GBT pre-call weighted (50 iterations, depth 4) | yes | 0.662 | 0.285 | 0.333 | 0.726 | 0.304 | 0.307 | 85.5% |
| LR post-call (+duration, reg=0.05) | no | 0.884 | 0.493 | 0.529 | 0.897 | 0.534 | 0.549 | 86.4% |
| GBT post-call (+duration, 100 iterations) | no | 0.896 | 0.440 | 0.556 | 0.896 | 0.539 | 0.542 | 88.0% |
| LR pre-call (scikit-learn parity check) | reference | 0.716 | 0.363 | 0.391 | 0.752 | 0.372 | 0.420 | 86.0% |

![Figure 14](figures/fig_14_model_comparison.png)

*Figure 14. AUC and PR-AUC on the validation and test sets for selected models. The pre-call models have a test AUC between 0.76 and 0.78. With duration it rises to about 0.90 (dashed).*

**Why the random forest was selected.** `RF pre-call (300 trees, depth 10)` has the highest validation PR-AUC (0.403). On the other validation measures it is close to the other forests but not first. The forest with 200 trees and depth 12 has a slightly higher AUC (0.764 against 0.759), and the one with 200 trees and depth 8 a slightly higher F1 (0.453 against 0.441). On the test set, gradient boosting has the better PR-AUC (0.429 against 0.379), but its validation PR-AUC was only 0.361. A bootstrap of the test set (2,000 samples) puts its advantage between −0.003 and +0.096. Gradient boosting may well be the better model. With 104 subscribers in the test set, the data cannot settle it. The rule was fixed before the comparison, so I kept its choice.

**Class weights made the tree models worse.** Weights of 4.33 for subscribers and 0.565 for the others lowered the validation PR-AUC from 0.384 to 0.333 for the random forest and from 0.361 to 0.285 for gradient boosting. The training set has only 313 subscribers. Class weights are a common remedy for imbalance, but here an unweighted model with a tuned threshold worked better.


## 6.4 Selected model on the test set


*Table 11. The selected model on the test set, at the threshold from the validation set. The same values are in `models/model_metadata.json`.*

| Metric | Value | What it means |
| :--- | ---: | :--- |
| ROC-AUC | 0.774 | Quality of the ranking, 0.5 is random. A moderate value: many other clients get scores similar to subscribers. |
| PR-AUC | 0.379 | Average precision. A random order would give 11.5%, so this is about 3.3 times better. |
| Accuracy | 87.0% | At threshold 0.19. Lower than the 88.5% of always answering 'no', which finds no subscriber at all. |
| Precision | 43.5% | 43.5% of the clients marked 'prioritise' subscribed. |
| Recall | 45.2% | 45.2% of the 104 test subscribers are found. |
| F1 | 0.443 | Harmonic mean of precision and recall at the chosen threshold. |
| Confusion matrix | TN 739 · FP 61 · FN 57 · TP 47 | Test set = 904 clients (104 subscribers, 800 non-subscribers). |
| At default 0.5 | accuracy 89.3% · precision 65.2% · recall 14.4% · F1 0.236 | The default threshold gives high accuracy but misses most subscribers. |
| Threshold | 0.19 | Highest F1 on the validation set, applied unchanged to the test set. |

![Figure 15](figures/fig_15_roc_pr_curves.png)

*Figure 15. ROC and precision-recall curves on the 904 test clients. Solid lines are pre-call models. Dashed lines are models with duration, shown for comparison.*

![Figure 16](figures/fig_16_threshold_tuning.png)

*Figure 16. Threshold tuning on the validation set. At 0.5 the accuracy is high but few subscribers are found. F1 is highest at 0.19.*

![Figure 17](figures/fig_17_confusion_matrix.png)

*Figure 17. Confusion matrix of the selected model on the test set at the threshold 0.19: 47 true positives, 61 false positives, 57 false negatives and 739 true negatives.*

Where to set the threshold is a business decision. At 0.19 the model marks 108 clients, and 47 of them are among the 104 subscribers (precision 43.5%). At 0.5 it would mark far fewer clients and be right more often (precision 65.2%), but it would find only 15 of the 104 subscribers (recall 14.4%). Section 6.6 shows what this means for a team with a limited number of calls.


## 6.5 Which features drive the score?

![Figure 18](figures/fig_18_feature_importance.png)

*Figure 18. Left: coefficients of the logistic regression (pre-call, reg=0.05, standardised numeric features). Right: impurity-based importance in the selected random forest. Previous success comes first in both. The forest also relies on age, day and balance, while the logistic regression gives more weight to March and October.*

In the logistic regression, a previous success (+1.80), March (+1.22), October (+1.09), a cellular contact (+0.32) and no housing loan (+0.09) raise the log-odds. An unknown contact channel (−0.38), a previous failure (−0.32), more calls in the campaign (−0.09) and a housing loan (−0.09) lower them. The random forest spreads its importance over previous success (0.104), age (0.097), day (0.078), balance (0.077) and the log balance (0.061).


*Table 12. The 14 features with the highest random forest importance and their logistic regression coefficients. The full table is `models/feature_importance.csv`.*

| Feature | RF importance | LR coefficient | Direction / reading |
| :--- | ---: | ---: | :--- |
| poutcome=success | 0.104 | +1.80 | Previous success raises the odds strongly |
| age | 0.097 | +0.02 | Almost no linear effect |
| day | 0.078 | -0.00 | Timing of the call, no causal meaning |
| balance | 0.077 | -0.04 | Raw and log balance have opposite signs, so read them together |
| balance_log | 0.061 | +0.11 | Raw and log balance have opposite signs, so read them together |
| pdays | 0.040 | +0.01 | Earlier contact, almost no linear effect |
| month=oct | 0.037 | +1.09 | Timing of the call, no causal meaning |
| campaign | 0.035 | -0.09 | More calls in the campaign lower the odds |
| previous | 0.032 | +0.01 | Earlier contact, almost no linear effect |
| month=mar | 0.023 | +1.22 | Timing of the call, no causal meaning |
| poutcome=failure | 0.021 | -0.32 | See Section 5 |
| contact=unknown | 0.019 | -0.38 | See Section 5 |
| contact=cellular | 0.017 | +0.32 | See Section 5 |
| housing=no | 0.017 | +0.09 | See Section 5 |

`day` is surprisingly important in the forest. It shows when in the month the bank called, which depends on how the bank worked through its lists. It helps to predict the past outcome, but the bank should not choose a day because of it. Its importance could also change when the campaign calendar changes.

Adding up the one-hot parts gives one value per original column: month 0.157, previous outcome 0.146, age 0.098, job 0.087, day 0.078 and balance 0.077. Month comes first. Section 4.4 explains why that is a weakness: part of what the model learns from the month is the year of the campaign.


## 6.6 Lift and number of calls

![Figure 19](figures/fig_19_lift_and_gains.png)

*Figure 19. Lift by decile and cumulative gains on the test set. The top decile subscribes at 3.82 times the average rate. The top 40% of the list contain 76% of the subscribers.*


*Table 13. Lift by decile on the test set (decile 1 has the highest scores). Cumulative capture is the share of all 104 subscribers reached so far. Cumulative lift is that share divided by the share of clients called.*

| Decile | Clients | Subscribers | Precision | Cumulative capture | Cumulative lift |
| :---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 91 | 40 | 44.0% | 38.5% | 3.82× |
| 2 | 90 | 17 | 18.9% | 54.8% | 2.74× |
| 3 | 90 | 11 | 12.2% | 65.4% | 2.18× |
| 4 | 91 | 11 | 12.1% | 76.0% | 1.90× |
| 5 | 90 | 9 | 10.0% | 84.6% | 1.69× |
| 6 | 90 | 2 | 2.2% | 86.5% | 1.44× |
| 7 | 91 | 6 | 6.6% | 92.3% | 1.32× |
| 8 | 90 | 3 | 3.3% | 95.2% | 1.19× |
| 9 | 90 | 2 | 2.2% | 97.1% | 1.08× |
| 10 | 91 | 3 | 3.3% | 100.0% | 1.00× |

Calling the top 10% (91 clients) reaches 38.5% of the subscribers, a lift of 3.82. The top 20% (181 clients) contain 54.8% (lift 2.74) and the top 40% (362 clients) 76.0%. A team that can call only 20% of the list would reach more than half of the subscribers on this test set. Even in the top decile, only about 44% subscribe, so the score is useful for ordering the calls and not for predicting a single client. With 91 clients in the top decile, the lift itself is uncertain, and its bootstrap interval is 3.1 to 4.7. Before using the score to allocate a budget, the bank should compare it with a small random control group and include the cost of a call and the margin of a deposit.


## 6.7 Comparison with scikit-learn and the leakage check

To check the Spark pipeline, I trained a logistic regression with the same features in scikit-learn (standardised numeric features, one-hot encoding, C = 1.0). Its test AUC is 0.752, and the Spark model with reg=0.05 has 0.753. The difference of 0.001 is small, so the Spark preprocessing and training behave as expected.

![Figure 20](figures/fig_20_duration_leakage.png)

*Figure 20. The leakage check. With duration, the test AUC rises by 0.13 to 0.14 for logistic regression and gradient boosting. These models cannot be used before a call.*


*Table 14. Models without and with duration. Duration adds 0.13 to 0.14 to the AUC and 0.11 to 0.17 to the PR-AUC.*

| Model | Features | Test AUC | Test PR-AUC | Test F1 | Deployable? |
| :--- | :--- | ---: | ---: | ---: | :--- |
| LR pre-call (reg=0.20) | no duration | 0.761 | 0.368 | 0.409 | Yes |
| LR post-call (reg=0.05) | + duration | 0.897 | 0.534 | 0.549 | No: leakage |
| GBT pre-call (50 it.) | no duration | 0.766 | 0.429 | 0.422 | Yes |
| GBT post-call (100 it.) | + duration | 0.896 | 0.539 | 0.542 | No: leakage |

> **What the model should not be used for**: The score should not be used to promise a sale, to approve credit or to draw conclusions about the effect of job, age or month. A real campaign would need a random control group and a cost model first. The test is one split of 904 clients, and the 95% bootstrap intervals are wide: 0.721 to 0.823 for AUC and 0.295 to 0.486 for PR-AUC.


## 6.8 Hyperparameter tuning with cross-validation

Part 3 asks for tuning with cross-validation. `CrossValidator` with three folds searched six logistic regressions and six random forests on the training and validation rows together (3,617 clients), scored by PR-AUC.


*Table 15. Cross-validation (`artifacts/questions/part3/cross_validation.csv`). The two test columns are for the refitted best models and for the delivered model, which was trained on the 2,713 training rows.*

| Model | Settings | CV PR-AUC | SD over folds | Test AUC | Test PR-AUC |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Random forest | 300 trees, depth 6 (best) | 0.353 | 0.038 | 0.766 | 0.373 |
| Random forest | 300 trees, depth 10 (delivered) | 0.346 | 0.032 | 0.774 | 0.379 |
| Logistic regression | reg 0.05, elastic net 0.5 (best) | 0.332 | 0.059 | 0.664 | 0.259 |

The forests come first again, so the choice of model family is stable. The difference between the two forests is 0.007, much less than the spread between folds, and the shallower one is no better on the test set. I kept the delivered model. More tuning is unlikely to change much. More data, or a year column, might.


# 7. Real-time transaction analysis with Structured Streaming


## 7.1 The simulation

`bank.csv` contains campaign records and no transactions. I therefore simulated a 30-minute stream for 300 real client profiles (age, job, marital status, education, balance band and loans), sampled with a fixed seed. It contains 1,985 transactions on 30 November 2026 between 09:00 and 09:30 UTC, written as 15 JSON files of two minutes each. Every transaction has an ID, a time, a customer, a channel, a merchant category, an amount in euros, a country, a device-risk score and a flag for a new device.


*Table 16. The planted patterns. 30 of the 1,800 customer windows (1.7%) are anomalies. Another 18 normal windows are difficult examples that look suspicious.*

| Injected pattern | How it looks in the feed | Windows |
| :--- | :--- | :--- |
| High value | One €2,800–6,500 online/electronics purchase plus a small companion transaction | 10 |
| Velocity | Four payments of €520–880 within roughly three minutes, mobile app / online | 10 |
| Account takeover | Three foreign, new-device payments (risk 0.80–0.98), one of €1,600–2,900 | 10 |
| Difficult normal cases | Normal foreign-travel purchases of €900–1,400 next to domestic spending, and small bursts of four transactions | 18 planted |

The list of planted anomalies is in `streaming/output/ground_truth_windows.csv`, and the raw JSON files are in `streaming/input/`. The simulator uses the seed 42 and gives the same data every time.


## 7.2 Streaming implementation

Two streaming queries start before any file is visible. The 15 files then arrive in `streaming/input/` one at a time, every 0.8 seconds. Both queries read the JSON files with `readStream` (`maxFilesPerTrigger = 2`), parse the event time, set a watermark of 10 minutes and group the transactions into 5-minute windows. The results go to a memory sink in complete output mode, with a trigger every second and a checkpoint under `.runtime/checkpoints/`.

In complete output mode Spark keeps every window. The 10-minute watermark therefore never removes anything here, and this feed contains no late events. Section 7.5 tests late data separately.

Structured Streaming does not allow `countDistinct` on a stream, so the rule for mixed locations cannot count the countries of a customer directly. It counts the domestic transactions (`country = 'PT'`) and the foreign ones separately, which gives an exact answer to the question I need.


*Table 17. The alert rules, with thresholds from `src/streaming.py`. One matching rule is enough for an alert. `alert_reasons` lists all matching rules, and `risk_score` orders the alerts.*

| Rule | Condition (5-minute window, per customer) | Why |
| :--- | :--- | :--- |
| High value | max amount ≥ €1,500 | Single large card-not-present purchase |
| Velocity | ≥ 4 transactions AND window amount ≥ €1,500 | Fast repeated spending. The minimum amount avoids alerts for small bursts |
| Rapid drain | window amount ≥ €2,500 | Total exposure in a short window |
| Takeover risk | max device-risk ≥ 0.80 AND window amount ≥ €300 | New or foreign device with a noticeable amount |
| Geo anomaly | ≥ 1 foreign AND ≥ 1 domestic transaction AND window amount ≥ €800 | Spending in two places. Also reacts to real travel, which causes the false alarms |


## 7.3 Streaming results


*Table 18. Summary of the streaming run (`streaming/output/streaming_summary.json`). The five false positives are planted travel cases. All planted anomalies were found.*

| Measure | Value |
| :--- | :--- |
| Transactions consumed | 1,985 in 9 micro-batches (15 files) |
| Alert windows | 35 (from 1,800 customer-windows) |
| Injected anomalies detected | 30 / 30 (10/10 high value, 10/10 velocity, 10/10 takeover) |
| False positives / false negatives | 5 / 0 |
| Window-level precision / recall / F1 | 0.857 / 1.000 / 0.923 |
| Micro-batch processing time | 13.54 s in total over 9 batches. The first batch with data was the slowest |
| Batch parity check | The same 35 alert windows in batch mode (35 of 35 agree) |

![Figure 22](figures/fig_22_streaming_alerts.png)

*Figure 22. Alerts by total amount and type, with the number of times each rule was triggered. A larger marker means more matching rules. The false positives lie just above the threshold of the location rule.*

![Figure 23](figures/fig_23_streaming_channels.png)

*Figure 23. Activity per channel in the six 5-minute windows. The mobile app and online payments carry most of the value and most of the planted anomalies.*

![Figure 24](figures/fig_24_streaming_detection.png)

*Figure 24. Detection per window: 30 true positives, 5 false positives and no false negatives. All ten windows of each planted pattern were found. The patterns are synthetic and were known when the rules were set.*

One alert can match several rules. The planted account takeovers, for example, also match the rules for high value and rapid drain. `risk_score` combines amount, number of transactions, device risk and cross-border activity into a value between 0 and 1, so that the most urgent cases come first. In this run the takeover cases have the highest score (0.96), followed by the high-value purchases and the velocity bursts. The five false alarms, normal purchases abroad, are at the end of the list.

The first of the 9 batches was empty. The others had 130 to 288 rows and took 1.4 to 2.7 seconds each (`streaming/output/micro_batch_stats.csv`). I also ran the same rules over the same files in batch mode. The result was the same 35 windows, so the streaming query computes what it should.

> **These are not fraud-detection results**: The 30 anomalies are synthetic, they were written together with the rules, and they cover a single 30-minute window. Precision 0.857 and recall 1.000 are therefore the best case. Real fraud detection needs labelled past cases, a test on a later period and a cost for each kind of error.


## 7.4 The model inside the stream, and trends over windows

Part 4 asks for a second kind of stream, in which `bank.csv` arrives in chunks and a model scores each transaction. I sent the 904 test clients, which the model has never seen, as nine files. Each micro-batch updated the average balance and the number of transactions per job, and the saved model gave each transaction a probability and a yes or no. After the last file, the running averages matched the batch result, and all 904 scores equalled the batch scores. The test metrics in the stream are therefore the same as in Section 6.

![Figure 25](figures/fig_25_stream_windows.png)

*Figure 25. Transaction count and average and median balance per 10-second window. Event times are simulated.*

The 1-minute windows are steady, between €1,324 and €1,589. The 10-second windows jump between €712 and €2,161, because each holds only about 50 transactions. The peak at 09:02:00 comes largely from one client with €27,069; without that client the average is €1,745. Transaction counts vary as random arrivals should. For a live alert I would use the median or the count, and the longer window for trends.


## 7.5 Late and out-of-order data

For this test 60 transactions were held back by one chunk and 20 by four chunks. The query uses a 40-second watermark, 10-second windows and append mode, so a window is published only when the watermark has passed it.


*Table 19. Late data (`artifacts/questions/part4/late_data_windows.csv`).*

| Measure | Event time with watermark | Arrival time |
| :--- | :--- | :--- |
| Transactions counted | 894 of 904 | 904 of 904 |
| Sum of count errors over all windows | 10 | 86 |
| Rows one chunk late | all 60 in the right window | in the wrong window |
| Rows four chunks late | 10 of 20 rejected | in the wrong window |

![Figure 26](figures/fig_26_late_data.png)

*Figure 26. Transactions per window: true count, event time with a watermark, and arrival time.*

Ten of the very late rows were still accepted, because the watermark moves only between micro-batches and their windows were not closed yet. The guarantee goes one way: rows within the limit are always counted, later rows may or may not be. A longer watermark catches more, but results come later and more windows stay in memory.


# 8. Data parallelism and efficiency


## 8.1 Benchmark design

The main dataset has only 4,521 rows. For the benchmark I copied `bank-full.csv` (45,211 rows) 40 times into a Parquet table with 1,808,440 rows. This table is used only for the benchmark and never for modelling. The timed query is always the same. It groups by job, education, marital status, month, previous outcome and contact channel, calculates counts, averages, standard deviations and distinct counts, keeps groups with more than 100 rows, sorts them by balance and collects the result.

I vary the number of input partitions with `repartition(n)`, using 1, 2, 4, 8 and 16 partitions on four cores (`local[4]`) and 1 to 8 on one core (`local[1]`). Each setting gets a warm-up run and seven timed runs, interleaved with the other settings, and I report the median. Spark's adaptive query execution (AQE) is switched off, because it could merge partitions without notice. The PC is a desktop with a 16-core AMD Ryzen 9 9950X. Spark was limited to four cores, and other programs were running. I repeated the benchmark on 23 December 2026 as a check: four partitions were 1.94 times faster than one (1.35 s to 0.70 s), close to the recorded result. The exact seconds depend on the machine, so the shape of the curve matters more.


*Table 20. Benchmark on 1.81 million rows (median of seven interleaved runs after a warm-up, AQE off). The speed-up compares with one partition on the same number of cores.*

| Master | Cores | Partitions | Median (s) | Min (s) | Max (s) | Speed-up vs 1 | Rows/s |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| local[4] | 4 | 1 | 1.30 | 1.20 | 1.59 | 1.00× | 1,389,106 |
| local[4] | 4 | 2 | 0.96 | 0.94 | 1.57 | 1.35× | 1,877,332 |
| local[4] | 4 | 4 | 0.65 | 0.57 | 0.79 | 2.02× | 2,797,785 |
| local[4] | 4 | 8 | 0.78 | 0.70 | 1.37 | 1.67× | 2,321,867 |
| local[4] | 4 | 16 | 1.06 | 0.88 | 1.79 | 1.23× | 1,709,466 |
| local[1] | 1 | 1 | 1.58 | 1.32 | 1.77 | 1.00× | 1,140,711 |
| local[1] | 1 | 2 | 1.52 | 1.46 | 2.17 | 1.04× | 1,191,830 |
| local[1] | 1 | 4 | 1.97 | 1.54 | 3.04 | 0.81× | 920,125 |
| local[1] | 1 | 8 | 2.47 | 2.03 | 2.97 | 0.64× | 730,921 |

![Figure 21](figures/fig_21_parallelism_benchmark.png)

*Figure 21. Median run time and speed-up for different numbers of partitions on four cores and on one core. On four cores the best value is four partitions.*


## 8.2 Results

- On four cores, going from one to four partitions cut the median run time from 1.30 s to 0.65 s, **2.02 times faster**. Two partitions gave a speed-up of 1.35 and eight gave 1.67.
- Sixteen partitions on four cores took 1.06 s, 1.64 times slower than four. The extra tasks have to be scheduled and exchange data, but there are no extra cores to run them.
- On one core, partitions do not help. One partition took 1.58 s, two took 1.52 s, four took 1.97 s and eight took 2.47 s. With the same number of partitions, four cores were 3.04 times faster than one core at four partitions and 3.18 times faster at eight.
- Spark's tuning guide suggests two to three tasks per core. In this test one partition per core was fastest, so it is better to measure than to rely on a rule. To reduce the number of partitions without a shuffle, `coalesce` is the better choice than `repartition`.

Partition pruning (Section 4.5) saves time in another way, because the query reads less data. Both methods can be combined. The table is partitioned by the column that most queries filter on, and the number of compute partitions follows the number of cores.

For 4,521 rows I would use pandas and scikit-learn, since starting Spark takes longer than the calculation itself. Spark becomes useful when the data no longer fits on one machine, or when batch work, machine learning and streaming should share the same code and tables. I did not measure pandas against Spark in this project.


## 8.3 Partitioning and parallel training

The Part 5 questions look at the same ideas on `bank.csv`. An even split into four partitions gives about 1,130 rows each. Splitting by job instead puts 2,576 rows into one partition, 2.3 times the mean, so three cores would wait for the fourth. For the average balance per job, each partition first builds its own totals, so only 48 small summaries are shuffled instead of 4,521 rows.


*Table 21. Training the random forest (300 trees, depth 10) with different partition counts on four cores (`artifacts/questions/part5/training_partitions.csv`).*

| Partitions | Median training time (s) | Speed-up | Test AUC |
| ---: | ---: | ---: | ---: |
| 1 | 11.47 | 1.00× | 0.778 |
| 2 | 9.37 | 1.22× | 0.769 |
| 4 | 9.05 | 1.27× | 0.775 |
| 8 | 7.37 | 1.56× | 0.778 |
| 16 | 8.06 | 1.42× | 0.772 |

Training gains less from partitions than the aggregation in Section 8.2. The data is small, the workers must send their statistics back after every tree level, and the driver alone chooses the splits. The scores also move slightly with the number of partitions, because each partition draws its own random sample. To reproduce a model, the number of partitions has to be fixed as well as the seed.


## 8.4 Resource monitoring

![Figure 27](figures/fig_27_resource_usage.png)

*Figure 27. CPU cores and memory used by Spark while it is idle, aggregates 1.8 million rows and trains the forest.*

A small monitor (`psutil`, one sample every 0.25 s) recorded the Spark process and its Python workers. Spark used 2.9 cores on average for the aggregation and 3.3 for training, out of four task slots. JVM memory stayed near 1.6 GB and peaked at 2.0 GB. On average one of the four slots was free, because stages wait for each other. The Java heap was limited to 2 GB, so more data would need more memory as well as more cores.


## 8.5 Scheduling several jobs at once

Four preprocessing jobs (missing values, category counts, outlier limits, scaling statistics) ran on 904,220 rows, first one after the other and then together from four threads with Spark's FAIR scheduler. The total time fell from 0.68 s to 0.31 s. Each single job took longer when it had to share the cores, but no core stood idle between jobs.


# 9. Challenges and lessons: a reflective summary

Table 22 lists the main problems, how I solved them and what I learned from each.


*Table 22. Challenges, resolutions and lessons.*

| Challenge | What happened | Resolution / workaround | Lesson |
| :--- | :--- | :--- | :--- |
| Spark on Windows + Hive | The Hive metastore could not be created: `HADOOP_HOME and hadoop.home.dir are unset`. Spark's launcher also could not write its command file to the temporary folder of the user | `scripts/setup_env.py` downloads `winutils.exe` and `hadoop.dll` into `.tools/hadoop`. The temporary folder is now `.runtime/spark_tmp`, and `PYSPARK_PYTHON` points to the project environment | Write the set-up as a script, so that the next person does not have to search again. |
| No Hadoop/YARN/Docker daemon | No cluster was available, and no Docker daemon was running | Ran Hive catalog, HiveQL and partitioned tables in embedded mode. Wrote the scripts in `hadoop/` for a cluster and marked them as not executed | Say which parts ran locally and which would need a cluster. |
| Streaming semantics | Structured Streaming rejects `countDistinct`. Windows, watermarks and output modes are easy to set wrongly, and the memory sink must be read before the query stops | Counted domestic and foreign payments separately, used complete output mode, read the memory tables before `stop()` and added a comparison with batch mode | Running the same rules in batch mode is a cheap way to find mistakes in a stream. |
| Leakage and metric choice | Duration predicts well but is only known after the call. Accuracy is 88.5% for a model that always says 'no', and the threshold 0.5 finds only 14.4% of the subscribers | Left duration out, selected by validation PR-AUC and tuned the threshold on the validation set | Features without leakage and a sound validation matter more than a more complex model. |
| Model selection noise | Gradient boosting had the best test PR-AUC but a lower validation PR-AUC than the random forest | Kept the rule that was set before the comparison and reported both results | Choosing on the test set would make the test score meaningless. |
| Partition tuning | Sixteen partitions were slower than four, extra partitions on one core added overhead, and the timings were noisy | Seven interleaved runs after a warm-up, AQE off, medians and ranges reported | Measure on the machine that will be used, and choose the number of partitions from cores and data size. |
| Errors on a busy PC | `WinError 10055` ('no buffer space') stopped two benchmark starts | Waited and started again. The benchmark can also run as a separate script | Long Spark jobs should be separate steps that can be repeated. |


## 9.1 What I learned

- Small settings such as Hive partitions, watermarks, checkpoints and the number of partitions have large effects.
- With 104 subscribers in the test set, the data cannot separate the random forest from gradient boosting. Leaving out the leaking column and tuning the threshold on separate data made a bigger difference than the choice between them.
- A missing column can mislead. The data has no year, and `month` carries part of that information. I found this only when the question about the change from year to year made me reconstruct the date order.
- Streaming raises questions that batch work does not. One has to decide what happens to late data and how long Spark keeps a window.
- The set-up was part of the work: Hadoop files for Windows, network errors on a busy PC and the Python path of the Spark workers. Writing these steps down makes the project repeatable.


## 9.2 What I would do differently

- Run the project once on a real cluster, for example three nodes with HDFS and YARN or a managed service such as Dataproc or EMR. The Hadoop scripts would then be tested as well.
- Keep a small random control group in a campaign. It would show how many extra subscribers the score brings, and the threshold could follow from the cost of a call and the margin of a deposit.
- Train on earlier campaigns and test on later ones, using the date order of `bank-full.csv`. The current random split mixes calls from 2008 and 2010 in training and test, so it probably overstates how well the model would do in the next campaign.
- Test the stream on labelled fraud cases, for example a public dataset, from a later period than the one used to set the rules. Velocity over several days and a list of announced trips could reduce the false alarms.
- Run `scripts/setup_env.py` and a short test automatically before the notebook.


# 10. Limitations and responsible use

These limits apply to every result in this report:

- The sample is small: 4,521 rows with 521 subscribers, and a test set of 904 rows with 104. The bootstrap intervals are wide (AUC 0.72 to 0.82), and the order of random forest and gradient boosting was decided by the validation rule.
- The project does not forecast markets. 'Financial forecasting' means predicting the behaviour of clients for a campaign and has nothing to do with share prices, returns or trading.
- Year and month are mixed. The subscription rate rose from 5% in 2008 to 52% in 2010, and `month` partly stands in for the year (Section 4.4). The random split does not test how the model handles such a change.
- `day`, `month` and `campaign` are only known when a call is planned or the campaign is running. A model for the time before a campaign would have to drop them. The reported lift also assumes that the next campaign works like this one.
- The model shows no causes. Job, month, contact channel and duration are related to the outcome and to the way the bank ran its campaigns. Nothing here shows that changing one of them would change the result.
- The transactions and the anomalies in them are simulated. Precision 0.857 and recall 1.000 check the pipeline on planted patterns and do not measure real fraud detection.
- Hive ran locally, with `file://` storage and an embedded Derby metastore. No HDFS, YARN or HiveServer2 daemon ran. The MapReduce jobs ran as local processes, and the cluster scripts in `hadoop/` have not been executed.
- The timings come from a PC that was running other programs, so I report medians of seven runs. The exact seconds will differ on another machine.
- The threshold maximises F1, which is a statistical and not an economic goal. A real campaign needs the cost of a call, the margin of a deposit and the number of available agents to choose it. At a precision of 43.5%, most of the marked clients still say no.
- Age, marital status and job are sensitive features, and I did no fairness check. Client behaviour and the economy change, so the model would need regular monitoring and retraining.
- The data comes from one Portuguese bank in the years 2008–2010. The rates and effects may not hold for another bank, product or period.


# 11. Future work


*Table 23. Possible next steps. Each one addresses a limitation from Sections 8 to 10.*

| Area | Next steps |
| :--- | :--- |
| Modelling | Validation over time and repeated splits with confidence intervals. A threshold based on expected value (probability of a yes × deposit margin − cost of a call). Calibrated probabilities. Fairness measures for age, marital status and education. |
| Features & data | Economic indicators, which the UCI variant `bank-additional` includes (Euribor, employment, consumer confidence). A separate set of features for scoring before a campaign starts. |
| Streaming | Kafka as the source. Velocity rules over hours or days. Labelled fraud cases, and a model for anomalies next to the rules. A way to pass alerts to a case-management system and to suppress them for announced trips. |
| Platform | Run the `hadoop/` scripts on a real cluster. Store the warehouse in a table format such as Iceberg or Delta. Schedule the steps with Airflow or Dagster and keep the models in MLflow. |
| Monitoring & governance | Follow AUC, PR-AUC, calibration and lift for each campaign, watch for changes in the features and in the number of alerts, and have a person review high-risk alerts. |

I would start with three of these steps: run the same pipeline on a real cluster with HiveServer2 and Kafka, test the score against a random control group, and keep the model in a registry with monitoring. Storage, batch work, modelling, streaming and benchmark are separate modules in the code, so each can be changed without the others.


# 12. Conclusion

This project covers the five parts of the brief on a public dataset. The Hive tables and HiveQL queries show partitioned storage and partition pruning. Spark SQL and DataFrames produced the exploratory analysis and the association tests. The Spark ML model uses no information from the call itself and reaches a test AUC of 0.774, a PR-AUC of 0.379, an F1 of 0.443 and a lift of 3.82 in the top decile. The streaming job processed a simulated feed with time windows and rules and gave the same alerts as a batch run. The benchmark showed that more partitions help up to the number of cores and then slow the job down.

Two decisions mattered most for the model. Leaving out the call duration lowered the AUC by about 0.12 compared with the best model that uses it, but it made the score usable before a call. Choosing by validation PR-AUC gave a useful order of clients, where accuracy would have rewarded a model that never says yes. The main open point is time. A next version should train on earlier campaigns and be tested on later ones.

> **In short**: Calling the 10% of clients with the highest scores reaches 38.5% of the subscribers (3.82× lift). The streaming job caught all 30 injected anomalies with 5 false alarms, on simulated data. Four partitions on four cores halved the run time of the aggregation. All of it ran on one PC, without a Hadoop cluster.


# Appendix A. How to repeat the project

I used Python 3.13.5, PySpark 4.3.0, OpenJDK 25.0.5.1, pandas 3.1.2, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0 and Matplotlib 3.11.2. All versions are in `requirements.txt`. Spark 4.3 requires Java 17 or later and Python 3.11 or later.

Install the packages first with `python -m pip install -r requirements.txt`. `python scripts/setup_env.py` then checks Java, PySpark and the data. On Windows it also downloads `winutils.exe` and `hadoop.dll` (Hadoop 3.3.6 build from `cdarlint/winutils`) into `.tools/hadoop/bin`, because Spark's Hive support needs them there.

```text
python scripts/setup_env.py                 # check Java, PySpark and data, fetch the Windows files
python scripts/predict_example.py           # score clients with the saved model
python scripts/run_pipeline.py              # Hive, analysis, models, streaming and benchmark
python scripts/run_benchmark.py             # benchmark only
python scripts/run_questions.py             # answers to the five question documents
python scripts/build_parts.py               # Word files in reports/parts/
python scripts/build_notebook.py            # write and run the notebook (10 to 15 minutes)
```

The seed 42 is used for the split, the random forest, gradient boosting, the scikit-learn model and the streaming simulator. The timings of the benchmark vary from run to run.

The folders are `data/` (UCI files), `src/` (Hive, analysis, models, streaming and benchmark, with the answers to the question documents in `src/questions/`), `scripts/` (set-up and run scripts), `notebooks/`, `models/` (saved Spark model, comparison, lift and predictions), `artifacts/` (tables from Hive, the analysis and the questions), `streaming/` (input files and alerts), `benchmarks/`, `hive_warehouse/` (Parquet tables), `hadoop/` (MapReduce programs and cluster scripts), `docs/` (reflective summary), `reports/` and `slides/`.

The notebook covers the set-up, data quality and Hive, the exploratory analysis, the models, the streaming simulation, the benchmark and the conclusions. It was executed without errors, and its outputs are saved in the file. Figures 1, 6, 17, 18, 21 and 24 were redrawn after that run from the saved results to correct labels and an axis limit. In Figure 24 the cells for false positives and false negatives had been swapped. The numbers did not change.


# Appendix B. Metrics, formulas and thresholds


*Table 24. Definitions of the metrics. The model metrics use the 904 test clients, and the streaming metrics use 1,800 customer windows with 30 planted anomalies.*

| Metric | Definition / formula | Why it is used here |
| :--- | :--- | :--- |
| ROC-AUC | Probability that a random subscriber gets a higher score than a random non-subscriber | Quality of the ranking, 0.5 is random. Breaks ties in the selection. |
| PR-AUC (average precision) | Area under the precision-recall curve. The baseline is the positive rate (11.52%) | Says more than ROC-AUC when positives are rare. Used to select the model. |
| Precision | TP / (TP + FP) | How many of the marked clients subscribe, so how well agents spend their time. |
| Recall | TP / (TP + FN) | Share of the subscribers that are found. |
| F1 | 2 × precision × recall / (precision + recall) | Used to tune the threshold on the validation set. |
| Accuracy | (TP + TN) / N | Reported for completeness. Always saying 'no' already gives 88.5%. |
| Lift | Precision in a decile ÷ base rate | How much better the selected group is than a random one. |
| Cumulative capture / gains | Subscribers in top k% ÷ all subscribers | How many of the subscribers a limited number of calls reaches. |
| Chi-square / Cramér's V | χ² = Σ(O−E)²/E; V = √(χ² / (n × (min(r,c)−1))) | Tests whether a categorical feature and the target are related. V is the strength. |
| Cramér's V guide | 0.1 small, 0.3 medium, 0.5 large (rough) | Helps to judge V when p-values are tiny because of n = 4,521. |
| Threshold | Predict 'yes' if the score is at least t | t = 0.19, the value with the highest F1 on the validation set. |
| Window-level detection | TP: planted windows with an alert. FP: normal windows with an alert. FN: planted windows without an alert | Streaming evaluation at customer-window level (5-minute windows). |


# Appendix C. Links and files


*Table 25. Links and files.*

| Item | Location / value |
| :--- | :--- |
| Author | Mitesh Chavan |
| Date | December 2026 |
| Module / project | Module 7: Distributed Machine Learning · Project ID 96 · Financial Forecasting Frontier: Distributed ML |
| GitHub repository | https://github.com/miteshchvm/financial-forecasting-frontier |
| Presentation video | Link to be added |
| Executed notebook | `notebooks/Financial_Forecasting_Frontier_Distributed_ML.ipynb` |
| Report | `reports/Financial_Forecasting_Frontier_Report` (`.md`, `.docx`, `.pdf`) |
| Five part documents | `reports/parts/` (`Part_1_Hadoop_and_Hive.docx` to `Part_5_Data_Parallelism.docx`) |
| Slides | `slides/Financial_Forecasting_Frontier_Slides` (`.pptx`, `.pdf`) |
| Reflective summary | `docs/REFLECTIVE_SUMMARY.md` |
| Model | `models/best_model/` (Spark PipelineModel), `model_metadata.json`, `model_comparison.csv`, `lift_table.csv` |
| Hive | `hive_warehouse/`, `artifacts/hive/` (queries and results) |
| Streaming | `streaming/input/` (15 JSON files), `streaming/output/` (alerts, channels, planted anomalies, summary) |
| Benchmark | `benchmarks/parallelism_benchmark.csv`, `benchmark_summary.json` |
| MapReduce and cluster scripts | `hadoop/mapreduce/` (run locally), `hadoop/01` to `05` (not executed) |


# Appendix D. Where each official question is answered

The IDs are the ones used in the five documents in `reports/parts/`. The saved output of each answer is in `artifacts/questions/part<N>/<ID>.txt`. The last column gives the section of this report that uses the result.


*Table 26. The 67 questions of the five question documents.*

| ID | Question | Report |
| :--- | :--- | :--- |
| H1 | Create a directory in HDFS and transfer the banking dataset from the local system to the HDFS directory. | 4.1 |
| H2 | Write a MapReduce program in Python that calculates the average account balance for each job type. | 4.1 |
| H3 | Write another MapReduce program that counts the number of individuals with and without a housing loan in each education category. | 4.1 |
| H4 | Perform a MapReduce job to determine the number of clients contacted in each month and their subscription status to term deposits ('y' column). | 4.1 |
| H5 | Analyze the average duration of contact (in seconds) per campaign outcome ('poutcome'). | 4.1 |
| H6 | Examine the relationship between the age of clients and their balance, and present findings in a summarized form. | 4.1 |
| V1 | Create a Hive database named banking_data. | 4.4 |
| V2 | Define and create a Hive table client_info with appropriate data types for the bank.csv dataset. | 4.4 |
| V3 | Load the data from the bank.csv file into the client_info table. | 4.4 |
| V4 | Write a HiveQL query to count the total number of clients in the dataset. | 4.4 |
| V5 | Display the first 10 rows of the dataset. | 4.4 |
| V6 | Retrieve all records of clients who are married and have a personal loan. | part document |
| V7 | List the top 10 clients with the highest balance, displaying their job, marital status, and balance. | part document |
| V8 | Calculate the average age of clients for each job category. | part document |
| V9 | Find the total number of clients for each education level who have defaulted on credit. | part document |
| V10 | Identify the top 5 job categories with the highest average balance and the percentage of clients in each of these job categories who have subscribed to a term deposit. | 4.4 |
| V11 | Determine the month with the highest number of contacts and the success rate of the campaign in that month (percentage of clients who subscribed to a term deposit). | 4.3, 5.2 |
| V12 | Calculate the correlation between age and balance for the clients. | 4.4 |
| V13 | Analyze the year-over-year trend in the number of clients contacted. | 4.4 |
| V14 | Identify any unusual patterns in the average yearly balance across different education levels. | part document |
| V15 | Analyze the impact of previous campaign outcomes (poutcome) on the current campaign's success. Calculate the subscription rate (to term deposits) for each poutcome category. | 5.2 |
| V16 | Compare the average contact duration for clients who subscribed and who did not subscribe to a term deposit. | 4.3, 5.3 |
| S1 | Load the bank.csv dataset into a Spark DataFrame. | 2.2 |
| S2 | Perform basic data inspection tasks such as showing the first few rows, printing the schema, and displaying a summary of numerical columns. | 2.2 |
| S3 | Filter the dataset to include only clients with a balance greater than a certain threshold (e.g., 1000). | 5.6 |
| S4 | Extract the month from the 'month' column and create a new column for the quarter of the year. | 5.6 |
| S5 | Group the data by job type and calculate the average balance and median age for each job category. | 4.1 |
| S6 | Find the total number of clients for each marital status who have subscribed to a term deposit. | 5.6 |
| S7 | Write a UDF that categorizes clients into age groups ('<30', '30-60', '>60') and apply it to create a new column age_group. | 5.6 |
| S8 | Calculate the subscription rate (percentage of clients who subscribed to a term deposit) for each education level. | 5.1 |
| S9 | Identify the top 3 professions that have the highest loan default rate. | 5.6 |
| S10 | Concatenate the 'job' and 'marital' columns into a new column 'job_marital'. | part document |
| S11 | Use string functions to convert the 'contact' column to uppercase. | part document |
| S12 | Convert the Spark DataFrame to a Pandas DataFrame. | part document |
| S13 | Create a bar plot showing the count of clients by job type. | 5.1 |
| S14 | Analyze which month of the year has the highest number of clients contacted, and determine the success rate of the campaign in that month. | 5.2 |
| S15 | Find the average duration of contact for clients who subscribed versus those who did not. | 5.3 |
| S16 | Calculate the correlation coefficient between 'age' and 'balance' to see if there's any linear relationship between these two variables. | 5.6 |
| S17 | Analyze the proportion of clients with and without a credit default and visualize the count of defaulters and non-defaulters. | 1 |
| S18 | Investigate which contact method ('cellular', 'telephone', etc.) has the highest success rate for term deposit subscriptions. | 5.6 |
| S19 | Calculate the average account balance for different age groups or the most common job types. (Use CREATE TEMPORARY VIEW in Spark SQL to query data using SQL syntax.) | part document |
| M1 | Load the bank.csv dataset into a Spark DataFrame. Perform basic exploratory data analysis (EDA) to understand the dataset. Display the schema and the first few rows. | 2.2, 5 |
| M2 | Handle missing values in the dataset. | 2.2 |
| M3 | Handle Outliers in the dataset | 2.2, 5.7 |
| M4 | Convert categorical variables to numerical format using StringIndexer or OneHotEncoder. | 6.1 |
| M5 | Create a feature vector using VectorAssembler by combining all feature columns. | 6.1 |
| M6 | Choose a classification model (e.g., Logistic Regression, Decision Tree Classifier) for predicting the subscription to a term deposit. | 6.3 |
| M7 | Split the data into training and test sets. | 6.2 |
| M8 | Train the model on the training dataset. | 6.3 |
| M9 | Evaluate the model on the test dataset using appropriate metrics. | 6.4 |
| M10 | Perform hyperparameter tuning (using ParamGridBuilder and CrossValidator.) | 6.8 |
| M11 | Analyze the feature importances (if applicable) or coefficients of the model to gain insights into which features are most influential in predicting the outcome. | 6.5 |
| T1 | Implement a Spark Streaming application that reads a stream of data simulating real-time bank transactions, with columns such as 'age', 'job', 'balance', 'duration', and 'y', by breaking the bank.csv dataset into smaller chunks. | 7.4 |
| T2 | Use Spark Streaming to calculate the average account balance and transaction duration, aggregating the data by job category in real-time. Display the aggregated results as they are updated. | 7.4 |
| T3 | Develop a machine learning model using the historical data from the "bank.csv" dataset to predict whether a client will subscribe to a term deposit ('y'). You may choose any classification algorithm. | 7.4 |
| T4 | Integrate the trained model into the Spark Streaming application. Use the model to make real-time predictions as new transaction data is streamed. Ensure that each incoming transaction is accompanied by a prediction of whether the client will subscribe to a term deposit. | 7.4 |
| T5 | Implement window operations in your Spark Streaming application to analyze trends over different time windows (e.g., 10 seconds, 1 minute). Calculate and display the count of transactions and the average balance within these windows. | 7.4 |
| T6 | Write a brief analysis of the trends observed in the streaming data. Discuss any interesting patterns or anomalies detected in the transaction count or average balance over the specified windows. | 7.4 |
| T7 | Modify your Spark Streaming application to handle late and out-of-order data using watermarking. Explain your approach and how it improves the accuracy of real-time analytics. | 7.5 |
| P1 | Load the "bank.csv" dataset into a Spark DataFrame and inspect the first few rows. | 8.3 |
| P2 | Implement a method to divide the dataset into smaller partitions for parallel processing. What strategy did you use for partitioning, and why? | 8.3 |
| P3 | Identify and calculate the average balance for each job category in the "bank.csv" dataset. Use parallel processing to perform this calculation. Describe your approach and the results. | 8.3 |
| P4 | Perform a parallel operation to identify the top 5 age groups in the dataset that have the highest loan amounts. Explain your methodology and present your findings. | part document |
| P5 | Choose a classification model to predict whether a client will subscribe to a term deposit (target variable 'y'). Briefly explain why you selected this model. | 8.3 |
| P6 | Partition the dataset into training and testing sets and train your model on these partitions. Discuss any challenges you faced in parallelizing the training process and how you addressed them. | 8.3 |
| P7 | Implement resource monitoring during data processing and model training. What observations did you make regarding CPU and memory usage? | 8.4 |
| P8 | Manage multiple parallel tasks, such as different preprocessing tasks. How did you ensure the effective management of these tasks? | 8.5 |


# References

- Moro, S., Laureano, R., & Cortez, P. (2011). *Using Data Mining for Bank Direct Marketing: An Application of the CRISP-DM Methodology.* Proceedings of the European Simulation and Modelling Conference (ESM'2011), 117–121. EUROSIS.
- Moro, S., Cortez, P., & Novais, P. (2014). *A Data-Driven Approach to Predict the Success of Bank Telemarketing.* Decision Support Systems, 62, 22–31. https://doi.org/10.1016/j.dss.2014.03.001
- Moro, S., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306 (CC BY 4.0; accessed 21 December 2026).
- Apache Spark 4.3.0 documentation: Spark SQL, Structured Streaming, MLlib. https://spark.apache.org/docs/latest/
- Apache Hive documentation: Hive Metastore, partitioned tables, HiveQL. https://hive.apache.org/
- Apache Hadoop documentation: HDFS, YARN. https://hadoop.apache.org/
- Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR 12, 2825–2830.
- McKinney, W. (2010). *Data Structures for Statistical Computing in Python.* Proceedings of the 9th Python in Science Conference.
- Windows Hadoop helper binaries: `cdarlint/winutils` (Hadoop 3.3.6 `winutils.exe` / `hadoop.dll`), used only to run Spark's Hive metastore on Windows.

*Educational capstone project prepared for the MS in Computer Science: Machine Learning & AI Engineering programme at AlmaBetter, Module 7. Not investment, credit, marketing or fraud advice.*
