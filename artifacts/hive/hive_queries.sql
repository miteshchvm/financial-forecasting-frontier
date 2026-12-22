-- HiveQL executed through Spark's Hive catalog (local embedded metastore)
CREATE DATABASE IF NOT EXISTS bankdb;
USE bankdb;

-- hive_q1_target
SELECT y AS subscribed,
                   COUNT(*) AS clients,
                   ROUND(AVG(balance), 1) AS avg_balance,
                   ROUND(AVG(duration), 1) AS avg_duration_sec,
                   ROUND(AVG(age), 1) AS avg_age
            FROM bank_clients
            GROUP BY y
            ORDER BY subscribed;

-- hive_q2_rate_by_job
SELECT job,
                   COUNT(*) AS clients,
                   SUM(CASE WHEN y = 'yes' THEN 1 ELSE 0 END) AS subscribers,
                   ROUND(100.0 * SUM(CASE WHEN y = 'yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS subscribe_rate_pct
            FROM bank_clients
            GROUP BY job
            ORDER BY subscribe_rate_pct DESC;

-- hive_q3_rate_by_month
SELECT month,
                   COUNT(*) AS clients,
                   SUM(CASE WHEN y = 'yes' THEN 1 ELSE 0 END) AS subscribers,
                   ROUND(100.0 * SUM(CASE WHEN y = 'yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS subscribe_rate_pct
            FROM bank_clients
            GROUP BY month;

-- hive_q4_rate_by_contact_poutcome
SELECT contact, poutcome,
                   COUNT(*) AS clients,
                   SUM(CASE WHEN y = 'yes' THEN 1 ELSE 0 END) AS subscribers,
                   ROUND(100.0 * SUM(CASE WHEN y = 'yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS subscribe_rate_pct
            FROM bank_clients
            GROUP BY contact, poutcome
            ORDER BY subscribe_rate_pct DESC;

-- hive_q5_top_segments
SELECT job, education,
                   COUNT(*) AS clients,
                   SUM(CASE WHEN y = 'yes' THEN 1 ELSE 0 END) AS subscribers,
                   ROUND(100.0 * SUM(CASE WHEN y = 'yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS subscribe_rate_pct
            FROM bank_clients
            GROUP BY job, education
            HAVING COUNT(*) >= 50
            ORDER BY subscribe_rate_pct DESC
            LIMIT 10;

-- hive_q6_full_table_partitions
SELECT month, COUNT(*) AS clients,
                   ROUND(100.0 * SUM(CASE WHEN y = 'yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS subscribe_rate_pct
            FROM bank_full
            GROUP BY month;

