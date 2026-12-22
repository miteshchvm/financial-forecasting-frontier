"""Run a Hadoop Streaming job locally:  input | mapper | sort | reducer.

This is the standard way to test streaming scripts before a cluster run. The
mapper and reducer run as real, separate processes and exchange only text, as
they would on a cluster. What it does not do is use HDFS, YARN or several
machines. To imitate more than one map task, the input is cut into splits, each
split gets its own mapper process, and the mapper outputs meet only at the sort.
"""
from __future__ import annotations

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOBS = {
    "balance_by_job": ("mapper_balance_by_job.py", "reducer_average.py", ["reducer_average.py", "--combine"]),
    "housing_by_education": ("mapper_housing_by_education.py", "reducer_count.py", ["reducer_count.py"]),
    "contacts_by_month": ("mapper_contacts_by_month.py", "reducer_count.py", ["reducer_count.py"]),
    "duration_by_poutcome": ("mapper_duration_by_poutcome.py", "reducer_average.py", ["reducer_average.py", "--combine"]),
    "age_balance": ("mapper_age_balance.py", "reducer_age_balance.py", None),
}


def _process(script: list[str], text: str) -> str:
    """Run one mapper, combiner or reducer script as a child process."""
    cmd = [sys.executable, str(HERE / script[0]), *script[1:]]
    return subprocess.run(cmd, input=text, capture_output=True, text=True, encoding="utf-8", check=True).stdout


def _sorted(text: str) -> str:
    """The shuffle: order records by key so equal keys reach the reducer together."""
    return "".join(sorted(text.splitlines(keepends=True), key=lambda r: r.split("\t")[0]))


def run_job(name: str, input_path: str | Path, splits: int = 4) -> tuple[str, dict]:
    mapper, reducer, combiner = JOBS[name]
    lines = Path(input_path).read_text(encoding="utf-8").splitlines(keepends=True)
    size = -(-len(lines) // splits)
    chunks = ["".join(lines[i:i + size]) for i in range(0, len(lines), size)]

    def map_task(chunk: str) -> tuple[int, str]:
        mapped = _process([mapper], chunk)
        records = mapped.count("\n")
        return records, _process(combiner, _sorted(mapped)) if combiner else mapped

    with ThreadPoolExecutor(max_workers=splits) as pool:       # one process per split
        parts = list(pool.map(map_task, chunks))
    shuffled = _sorted("".join(text for _, text in parts))
    counters = {"map_tasks": len(chunks), "map_output_records": sum(n for n, _ in parts),
                "records_after_combiner": shuffled.count("\n")}
    return _process([reducer], shuffled), counters


if __name__ == "__main__":
    data = sys.argv[2] if len(sys.argv) > 2 else HERE.parents[1] / "data" / "bank.csv"
    wanted = [sys.argv[1]] if len(sys.argv) > 1 and sys.argv[1] != "all" else list(JOBS)
    for job in wanted:
        result, stats = run_job(job, data)
        print(f"--- {job}  {stats}\n{result}")
