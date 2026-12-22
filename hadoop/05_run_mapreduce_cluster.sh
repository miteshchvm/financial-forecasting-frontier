#!/usr/bin/env bash
# Submit the five Hadoop Streaming jobs to YARN. Run on a Hadoop edge node after
# 01_load_to_hdfs.sh. NOT executed for this project: no HDFS or YARN daemon was
# available. The same mapper and reducer files were run locally with
#   python hadoop/mapreduce/run_local.py all
set -euo pipefail

MR_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/mapreduce"
INPUT="${INPUT:-/data/bank/bank.csv}"
OUTPUT="${OUTPUT:-/data/bank/mapreduce}"
STREAMING_JAR="${STREAMING_JAR:-$(ls "${HADOOP_HOME}"/share/hadoop/tools/lib/hadoop-streaming-*.jar | head -1)}"

# submit <job name> <mapper> <reducer> [combiner command]
submit() {
  hdfs dfs -rm -r -f "${OUTPUT}/$1"
  local combiner=()
  [ -n "${4:-}" ] && combiner=(-combiner "$4")
  hadoop jar "${STREAMING_JAR}" \
    -D mapreduce.job.name="bank_$1" \
    -D mapreduce.job.reduces=2 \
    -files "${MR_DIR}/$2,${MR_DIR}/$3" \
    -input "${INPUT}" -output "${OUTPUT}/$1" \
    -mapper "python3 $2" "${combiner[@]}" -reducer "python3 $3"
  hdfs dfs -cat "${OUTPUT}/$1/part-*"
}

submit balance_by_job       mapper_balance_by_job.py       reducer_average.py "python3 reducer_average.py --combine"
submit housing_by_education mapper_housing_by_education.py reducer_count.py   "python3 reducer_count.py"
submit contacts_by_month    mapper_contacts_by_month.py    reducer_count.py   "python3 reducer_count.py"
submit duration_by_poutcome mapper_duration_by_poutcome.py reducer_average.py "python3 reducer_average.py --combine"
submit age_balance          mapper_age_balance.py          reducer_age_balance.py
