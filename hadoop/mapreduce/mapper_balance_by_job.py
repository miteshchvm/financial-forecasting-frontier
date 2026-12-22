#!/usr/bin/env python3
"""Job 1 mapper: emit  job <TAB> balance <TAB> 1  for every client."""
import csv
import sys

for row in csv.reader(sys.stdin, delimiter=";"):
    if not row or row[0] == "age":          # skip blank lines and the header
        continue
    job, balance = row[1], row[5]
    print(f"{job}\t{balance}\t1")
