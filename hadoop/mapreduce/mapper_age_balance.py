#!/usr/bin/env python3
"""Job 5 mapper: emit the sums needed for a mean per age band and one correlation.

key <TAB> n, sum(age), sum(balance), sum(age^2), sum(balance^2), sum(age*balance)
The key is a ten-year age band, plus a second record under ALL for the total.
"""
import csv
import sys

for row in csv.reader(sys.stdin, delimiter=";"):
    if not row or row[0] == "age":
        continue
    age, balance = int(row[0]), int(row[5])
    band = "70+" if age >= 70 else f"{age // 10 * 10}-{age // 10 * 10 + 9}"
    values = (1, age, balance, age * age, balance * balance, age * balance)
    for key in (band, "ALL"):
        print(key + "\t" + "\t".join(str(v) for v in values))
