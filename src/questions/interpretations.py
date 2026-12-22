"""What each answer means, written from the saved outputs in artifacts/questions/.

If the questions are run again, compare the timings quoted for P6, P7 and P8 with the new output.
"""

NOTES = {
    # Part 1: Hadoop and Hive -------------------------------------------------------------
    "H1": "The directory was created, the file arrived, and its size matches the source. This shows the ingestion steps, not HDFS itself: "
          "there was no NameNode, no block placement and no replication across machines. On a cluster the listing would show the "
          "configured replication factor, usually 3.",
    "H2": "Retired clients hold the highest average balance (2,319 euros), then housemaids (2,084) and management (1,767). Blue-collar and "
          "unemployed clients are lowest, near 1,085 to 1,089. The combiner cut the shuffled records from 4,521 to 48, which is the saving that "
          "matters on a real network.",
    "H3": "Housing loans are most common in the secondary group (1,430 of 2,306, or 62 percent) and the primary group (383 of 678, or 56 percent). In "
          "the tertiary group the split is almost even: 663 with and 687 without.",
    "H4": "May has the most clients by far: 1,398, of whom 93 subscribed. March, September, October and December are small months with high shares "
          "of subscribers. Question V13 shows why this month pattern needs care.",
    "H5": "Calls were longest for clients whose previous campaign was a success (339 seconds on average). The other three groups are close "
          "together, between 254 and 274 seconds.",
    "H6": "Average balance rises with every age band, from 1,064 euros in the twenties to 3,003 above seventy. The correlation is still only 0.084. "
          "Both are true: the group averages rise, but balances inside each band vary so much that age says little about one client.",
    "V1": "The database exists in the metastore. Its files live under hive_warehouse/banking_data.db.",
    "V2": "Seventeen columns with the types they need. default is a reserved word in HiveQL, so it is written in backticks.",
    "V3": "All 4,521 rows were loaded and no cast failed, so the typed table holds the same data as the file.",
    "V4": "4,521 clients.",
    "V5": "The rows match the first lines of bank.csv. poutcome is 'unknown' whenever pdays is minus 1, because those clients were never contacted before.",
    "V6": "453 clients, about 10 percent of the file, are married and have a personal loan.",
    "V7": "One retired client holds 71,188 euros, far above the second (42,045) and the third (27,733). Values like this pull averages up, which "
          "matters in question V14.",
    "V8": "Retired clients average 61.9 years and students 26.8. All other known jobs sit between about 38 and 47.",
    "V9": "Secondary education has the most clients in default (46), but it is also the largest group. As a rate it is still the highest at 1.99 percent, "
          "against 1.26 percent for tertiary. Only 76 clients are in default in total, so these differences are uncertain.",
    "V10": "A high balance does not guarantee a subscription. Retired clients and students subscribe at about 23 percent, twice the overall rate of "
           "11.5 percent. Entrepreneurs are in the top five by balance but subscribe at only 8.9 percent.",
    "V11": "May is the busiest month on both measures, with 1,398 clients and 3,410 calls. Its success rate is 6.65 percent, the lowest of all months.",
    "V12": "0.084 is a very weak positive relationship. Age explains less than one percent of the variation in balance.",
    "V13": "Contacts fell sharply. Comparing the months all three years share, May to November, the number of clients dropped by 70 percent in 2009 and by "
           "another 80 percent in 2010. Over the same period the subscription rate rose from 5 to 17 to 52 percent. The bank called fewer people and "
           "converted far more of them. The data does not say why. This also changes how the month results should be read. Most May contacts come from "
           "2008, when every busy month converted poorly, so part of the 'May effect' is really a 2008 effect.",
    "V14": "Three things stand out. The mean is about three times the median in every group, so averages describe a few rich accounts more than typical "
           "clients. The primary group holds the largest single balance (71,188 euros), and dropping the top one percent lowers its mean by "
           "about 230 euros. And clients with unknown education have almost the same balance figures as the tertiary group. One possible "
           "reason is that many of them have a degree that was not recorded, but the data cannot confirm it.",
    "V15": "A previous success is the strongest signal in the data: 64.3 percent of those clients subscribed again, seven times the rate of clients with no "
           "history (9.1 percent). The group is small, 129 clients. This is an association. The bank may also have called these clients differently.",
    "V16": "Subscribers stayed on the call more than twice as long: 553 seconds against 226 on average. The length is only known after the call, and a "
           "client who is interested naturally talks longer. It must not be used to decide whom to call.",
    # Part 2: Spark EDA -------------------------------------------------------------------
    "S1": "4,521 rows and 17 columns, in one partition because the file is small.",
    "S2": "Balance runs from minus 3,313 to 71,188 with a median of 444, so it is strongly right-skewed. The median of pdays is minus 1: most clients had "
          "never been contacted before.",
    "S3": "1,481 clients, about a third, hold more than 1,000 euros.",
    "S4": "The second quarter has about half of all contacts (2,222) and the lowest success rate (9.2 percent). The first and fourth quarters convert at "
          "about 17 to 18 percent on far fewer clients.",
    "S5": "The averages match the MapReduce job in Part 1, which is a useful cross-check of two separate implementations. Retired clients have the highest "
          "balance and the highest median age (59). Students are the youngest, with a median of 26.",
    "S6": "Married clients give the most subscribers (277) because they are the largest group. Their rate is the lowest at 9.9 percent. Single "
          "and divorced clients subscribe at 14.0 and 14.6 percent.",
    "S7": "The middle group holds 87 percent of clients but has the lowest rate, 10.2 percent. Clients over 60 subscribe most often, at 37.8 percent, "
          "but there are only 127 of them.",
    "S8": "The rate rises with education, from 9.4 percent for primary to 14.3 percent for tertiary.",
    "S9": "Entrepreneurs have the highest rate, 4.17 percent, then unemployed and self-employed clients. These are 7, 3 and 4 people. The ranking of "
          "second and third could change with one more case.",
    "S10": "The largest combined group is married blue-collar clients, 693 people.",
    "S11": "2,896 clients were reached by cell phone, 301 by telephone. For 1,324 the method was not recorded.",
    "S12": "The pandas copy has 19 columns: the 17 originals plus age_group and job_marital.",
    "S13": "Management (969) and blue-collar (946) are nearly equal and lead the chart. Together with technicians they make up 59 percent of the clients.",
    "S14": "May, with 1,398 clients and a 6.65 percent success rate. The same answer comes from Hive in Part 1. See question V13 there for the "
           "effect of the year on these month figures.",
    "S15": "553 seconds against 226. The medians, 442 and 167, tell the same story, so it is not caused by a few very long calls.",
    "S16": "Both coefficients are below 0.1. There is no useful linear or ranked relationship between age and balance.",
    "S17": "76 clients, 1.68 percent, have credit in default. That is too few to train a reliable default model, which is one reason the project "
           "predicts term deposit subscription instead.",
    "S18": "Telephone has the highest rate at 14.6 percent and cellular follows at 14.4. The intervals overlap almost completely, so the two are tied. The "
           "clear finding is that clients with an unknown contact method subscribe far less often, at 4.6 percent.",
    "S19": "Average balance rises with the age group, from 1,058 to 2,676 euros. Among the five most common jobs, management has the highest average "
           "and blue-collar the lowest.",
    # Part 3: Spark ML --------------------------------------------------------------------
    "M1": "Only 11.5 percent of clients subscribed. A model that always says no would be right 88.5 percent of the time, so accuracy cannot be the main "
          "measure here.",
    "M2": "No values are missing in the technical sense. 'unknown' is informative: clients with an unknown contact method subscribe at 4.6 percent, well below "
          "average.",
    "M3": "11 percent of balances lie outside the fences, so deleting them would throw away many real clients, including the wealthiest. For "
          "previous, the fences collapse to zero because most clients have no history, so the rule is not useful there. The logarithm reduces the skew of "
          "balance from 6.6 to minus 1.6.",
    "M4": "Management is index 0 because StringIndexer orders by frequency. The number has no meaning of its own, which is why the one-hot step follows. "
          "The vector for job has 13 places: twelve jobs and one for a job never seen in training.",
    "M5": "Each client becomes a vector of 61 numbers, stored sparsely because most one-hot places are zero.",
    "M6": "The forest had the best validation PR-AUC, 0.403 against 0.364 and 0.358. On the test set gradient boosting scored higher (0.421 against "
          "0.379). The choice was still made on validation data, because choosing on test results would make the test score meaningless.",
    "M7": "All three parts have 11.5 percent subscribers, so their scores can be compared.",
    "M8": "300 trees in a few seconds on four cores.",
    "M9": "The model ranks clients clearly better than chance: PR-AUC 0.379 against 0.115 for a random order. At the 0.19 threshold it finds 47 of 104 "
          "subscribers, and 44 percent of the clients it flags do subscribe. Its accuracy, 87.0 percent, is lower than always saying no. That "
          "is the price of finding any subscribers at all.",
    "M10": "Random forests win again over logistic regression, so the choice of model family holds. Within the forests the differences between settings are "
           "about 0.01, much smaller than the spread between folds of about 0.03. Cross-validation prefers shallower trees (depth 6), but its refitted model scores "
           "no better on the test set (PR-AUC 0.373 against 0.379). Further tuning is unlikely to change much here. More data might.",
    "M11": "Contact month and previous outcome lead, followed by age and job. Month should be read with care. It partly stands in for the year "
           "of the campaign, as Part 1 shows, and it says when the bank called, not what the client is like.",
    # Part 4: Streaming -------------------------------------------------------------------
    "T1": "Spark found nine files while the query was running and read each one as its own micro-batch. All 904 rows arrived once.",
    "T2": "The averages move a lot at first and then settle. Management starts at 1,143 euros after 23 transactions and ends near 1,795 after 195. "
          "Early values of a running average should not trigger decisions. The final table equals the batch result.",
    "T3": "The model has not seen any of the streamed clients, so its predictions in the stream are a fair test.",
    "T4": "Every one of the 904 transactions got a probability and a yes or no. The scores are identical to the saved batch test scores, so moving the model "
          "into the stream changed nothing. That is the check that matters before a model goes live.",
    "T5": "The 1-minute windows are steady, between 1,324 and 1,589 euros. The 10-second windows jump between 712 and 2,161, because each holds only "
          "about 50 transactions.",
    "T6": "Transaction count: the windows vary by 7.8 around a mean of 50, close to the 7.1 expected from random arrivals. There is no burst or gap to "
          "explain, which is right, because the arrival times were simulated that way. Average balance: the peak at 09:02:00 comes largely from "
          "one client with 27,069 euros. Without that client the average falls from 2,161 to 1,745. The median is far steadier. In a real "
          "system I would alert on the median or on counts, and use the 1-minute window for trends and the 10-second window only for fast detection.",
    "T7": "Grouping by arrival time puts late rows into the wrong windows and gives a total count error of 86. With event time and a watermark the error is 10. "
          "All 60 rows that came one chunk late were counted in the right window. Of the 20 that came four chunks late, 10 were rejected. "
          "The other 10 were still accepted, because the watermark only moves between micro-batches and their windows had not been "
          "closed yet. So the promise goes one way: data within the 40-second limit is never lost, while later data may or may not be counted. A longer "
          "watermark would catch more, but every result would be published later and more windows would stay in memory.",
    # Part 5: Parallelism -----------------------------------------------------------------
    "P1": "With one partition only one core can work, whatever the machine has.",
    "P2": "The even split gives four parts of about 1,130 rows. Splitting by job puts 2,576 rows into one partition, 2.3 times the mean, so three cores would "
          "wait for the fourth. This is data skew. It is also why partitioning by a business key needs a look at the group sizes first.",
    "P3": "The four partitions built 48 small summaries, and only those crossed the network step instead of 4,521 rows. Retired clients have the "
          "highest average balance, 2,319 euros. The result agrees with the DataFrame query, with MapReduce and with Hive.",
    "P4": "Clients aged 30 to 39 hold the most personal loans (271), because they are the largest group. Clients in their fifties are the most likely "
          "to have one, at 18.7 percent. The fifth group, ages 60 to 69, has only 8 loans. These are counts of loan holders, not amounts of money.",
    "P5": "300 trees of depth 10, the settings of the delivered model.",
    "P6": "More partitions helped only a little: from 11.5 seconds with one partition to 7.4 with eight, a gain of 1.56 times on four cores. I see three reasons. "
          "The training set is small, so each task has little to do. After every tree level the workers must send their statistics back and wait for each "
          "other. And the driver chooses the splits alone. A second challenge was less obvious: the scores change slightly with the number of "
          "partitions (test AUC 0.769 to 0.778), because each partition draws its own random sample of rows. Fixing the seed is not enough. The partition "
          "count has to be fixed too, and the delivered model does that by training on the cached split as it is.",
    "P7": "Spark used about 3 cores on average for the aggregation and for training, out of four task slots. On average one slot was free, because stages wait for "
          "each other. Short peaks above four come from other JVM threads, such as garbage collection and compilation. Memory stayed near 1.6 GB "
          "and peaked at 2.0 GB during training. The JVM did not give memory back quickly when the work ended. The heap limit was set to 2 GB, "
          "so a larger dataset would need more memory as well as more cores. The machine was also running other programs, so the timings are approximate.",
    "P8": "The four jobs took 0.68 seconds one after the other and 0.31 seconds together, about twice as fast. Each single job became slower when sharing the "
          "cores, but the total time fell because no core stood idle between jobs. Three things kept this under control: a fixed number of threads, "
          "one scheduler pool per task, and collecting every result so that a failure cannot pass unnoticed.",
}
