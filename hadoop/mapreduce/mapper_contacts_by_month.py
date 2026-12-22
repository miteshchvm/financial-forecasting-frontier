#!/usr/bin/env python3
"""Job 3 mapper: emit  month|y <TAB> 1  for every client."""
import csv
import sys

for row in csv.reader(sys.stdin, delimiter=";"):
    if not row or row[0] == "age":
        continue
    month, subscribed = row[10], row[16]
    print(f"{month}|y={subscribed}\t1")
