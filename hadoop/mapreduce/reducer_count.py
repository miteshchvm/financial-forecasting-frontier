#!/usr/bin/env python3
"""Count reducer (jobs 2 and 3). Also valid as the combiner: counts just add up."""
import sys

current, count = None, 0
for line in sys.stdin:
    key, n = line.rstrip("\n").split("\t")
    if key != current:
        if current is not None:
            print(f"{current}\t{count}")
        current, count = key, 0
    count += int(n)
if current is not None:
    print(f"{current}\t{count}")
