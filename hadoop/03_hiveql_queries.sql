-- =============================================================================
-- HiveQL used in the report (HiveServer2 / Beeline / Spark SQL with Hive catalog)
-- The same queries are executed locally through Spark's Hive catalog by
-- src/hive_layer.py; results are saved under artifacts/hive/.
-- =============================================================================
USE bankdb;

-- Q1. Target summary: base rate, balances and call duration by outcome.
SELECT y AS subscribed,
       COUNT(*) AS clients,
       ROUND(AVG(balance), 1) AS avg_balance,
       ROUND(AVG(duration), 1) AS avg_duration_sec,
       ROUND(AVG(age), 1) AS avg_age
FROM bank_clients
GROUP BY y
ORDER BY subscribed;

-- Q2. Subscription rate by job (the targeting segments).
SELECT job,
       COUNT(*) AS clients,
       SUM(CASE WHEN y = 'yes' THEN 1 ELSE 0 END) AS subscribers,
       ROUND(100.0 * SUM(CASE WHEN y = 'yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS subscribe_rate_pct
FROM bank_clients
GROUP BY job
ORDER BY subscribe_rate_pct DESC;

-- Q3. Monthly volume and conversion, read across the 12 month partitions.
SELECT month,
       COUNT(*) AS clients,
       SUM(CASE WHEN y = 'yes' THEN 1 ELSE 0 END) AS subscribers,
       ROUND(100.0 * SUM(CASE WHEN y = 'yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS subscribe_rate_pct
FROM bank_clients
GROUP BY month;

-- Q4. Contact channel x prior campaign outcome.
SELECT contact, poutcome,
       COUNT(*) AS clients,
       SUM(CASE WHEN y = 'yes' THEN 1 ELSE 0 END) AS subscribers,
       ROUND(100.0 * SUM(CASE WHEN y = 'yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS subscribe_rate_pct
FROM bank_clients
GROUP BY contact, poutcome
ORDER BY subscribe_rate_pct DESC;

-- Q5. Top job x education segments with at least 50 clients.
SELECT job, education,
       COUNT(*) AS clients,
       SUM(CASE WHEN y = 'yes' THEN 1 ELSE 0 END) AS subscribers,
       ROUND(100.0 * SUM(CASE WHEN y = 'yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS subscribe_rate_pct
FROM bank_clients
GROUP BY job, education
HAVING COUNT(*) >= 50
ORDER BY subscribe_rate_pct DESC
LIMIT 10;

-- Q6. Partition-pruning demonstration: only the May partition should be read.
EXPLAIN
SELECT COUNT(*) FROM bank_clients WHERE month = 'may';

-- Q7. Month-level conversion on the larger bank_full table (benchmark workload).
SELECT month,
       COUNT(*) AS clients,
       ROUND(100.0 * SUM(CASE WHEN y = 'yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS subscribe_rate_pct
FROM bank_full
GROUP BY month;

-- Q8. Storage-side partition listing (warehouse evidence).
SHOW PARTITIONS bank_clients;
SHOW PARTITIONS bank_full;
