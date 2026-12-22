#!/usr/bin/env python3
"""Job 2 mapper: emit  education|housing <TAB> 1  for every client."""
import csv
import sys

for row in csv.reader(sys.stdin, delimiter=";"):
    if not row or row[0] == "age":
        continue
    education, housing = row[3], row[6]
    print(f"{education}|housing={housing}\t1")
