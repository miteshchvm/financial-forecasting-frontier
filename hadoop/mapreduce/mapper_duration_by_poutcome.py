#!/usr/bin/env python3
"""Job 4 mapper: emit  poutcome <TAB> duration <TAB> 1  for every client."""
import csv
import sys

for row in csv.reader(sys.stdin, delimiter=";"):
    if not row or row[0] == "age":
        continue
    duration, poutcome = row[11], row[15]
    print(f"{poutcome}\t{duration}\t1")
