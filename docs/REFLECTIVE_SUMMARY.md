# Reflective summary: challenges, learning outcomes and next steps

Project: Financial Forecasting Frontier: Distributed ML (Module 7, Project ID 96)  
Author: Mitesh Chavan · Date: December 2026  
Repository: https://github.com/miteshchvm/financial-forecasting-frontier

This is the reflective summary requested in the brief's final checklist. Section 9 of the report covers the same ground in more detail.

## What I set out to do

The brief asks for five things on the `bank.csv` marketing data: storage and queries with Hadoop and Hive, exploratory analysis with Spark, predictive modelling with Spark ML, real-time transactions with Spark Streaming, and data parallelism. I built all five on one Windows PC, with Spark limited to four cores. Each official question document is answered in its own Word file in `reports/parts/`.

## Challenges faced

**1. Spark and Hive on Windows.** Spark started with the installed Java 25, but the Hive catalogue failed with `HADOOP_HOME and hadoop.home.dir are unset`. Hadoop's Windows file layer needs `winutils.exe`. Spark's launcher also could not write its temporary command file. `scripts/setup_env.py` now fetches the two Hadoop files, and `src/config.py` sets the temporary folder and the Python path.

**2. No Hadoop cluster.** No HDFS, YARN or HiveServer2 was available. The Hive catalogue, HiveQL, partitioned tables, Spark ML and Structured Streaming all ran, on local storage. The MapReduce jobs follow the Hadoop Streaming contract and ran as separate mapper, sort and reducer processes. The scripts for a real cluster are in `hadoop/` and have not been executed.

**3. Questions the data cannot answer as written.** Some official questions ask for a loan amount, a year or a stream of transactions. `bank.csv` has none of these. For each one I say so, and use the nearest measure or a simulation. The year could be rebuilt, because `bank-full.csv` is ordered by date.

**4. Streaming rules.** Structured Streaming does not allow `countDistinct` on a stream, so the location rule counts domestic and foreign payments separately. I checked the stream by running the same rules in batch over the same files. Both give the same 35 alert windows.

**5. Late data.** With a watermark of 40 seconds, all 60 slightly late rows were counted in the right window. Ten of the 20 very late rows were dropped. Spark only promises to keep data inside the watermark. It does not promise to drop everything outside it.

**6. Leakage.** Call duration has the strongest correlation with the target (median 442 seconds for subscribers, 167 for the others), but it is only known after the call. With it, the test AUC of logistic regression rises from 0.761 to 0.897 and that of gradient boosting from 0.766 to 0.896. I left it out of the model and report the difference.

**7. A close model choice.** Gradient boosting had the better test PR-AUC (0.429 against 0.379), but the random forest was better on validation, and validation was the rule. The 95% bootstrap interval of the gap is −0.003 to +0.096. With 104 subscribers in the test set, I cannot say which model is really better. Class weights made the tree models worse.

**8. Timing on a shared PC.** On 1.8 million rows, four partitions were 2.02 times faster than one, and 16 partitions were 1.64 times slower than four. I used seven interleaved repeats and report medians, because other programs were running.

## Learning outcomes

- The month can hide the year. The May subscription rate rose from 3.2% in 2008 to 57.3% in 2010, while far fewer clients were called. A chart by month alone suggests "avoid May", which is not what the data shows.
- Accuracy can mislead. The model has 87.0% accuracy, below the 88.5% of always answering "no". Its value is in the ranking: the top 10% of scores holds 38.5% of the subscribers.
- A query can also become faster by reading less. For May, partition pruning reads 1,398 of the 4,521 rows.
- The size of each partition matters as well as the number. Splitting by job put 2,576 rows in one of four partitions, 2.3 times the mean. The other cores would wait for it.
- Fixing the seed is not enough in Spark. The same forest gave a test AUC between 0.769 and 0.778 when only the number of partitions changed.

## What I would do next

1. Run the `hadoop/` scripts once on a real cluster or a managed Spark service.
2. Compare called and not-called clients in a randomised campaign test, and set the threshold from call cost and deposit margin.
3. Validate over time, using the rebuilt year, to see how the model holds up when the market changes.
4. Read the stream from Kafka and test the rules on labelled fraud cases.
5. Check fairness across age, marital status and education before any real use.

## Result in short

The model reaches a test AUC of 0.774, a PR-AUC of 0.379 and an F1 of 0.443 at a threshold of 0.19. The stream caught all 30 planted anomalies with 5 false alerts. These anomalies were synthetic and written together with the rules, so this checks the pipeline and says nothing about real fraud.
