#!/usr/bin/env python3
"""Average reducer (jobs 1 and 4). Input is sorted by key: key, sum, count.

With --combine it emits partial sums instead of the mean, so the same file can
run as the combiner. Averages of averages would be wrong; sums and counts are not.
"""
import sys

combine = "--combine" in sys.argv
current, total, count = None, 0.0, 0


def emit(key, total, count):
    if key is None:
        return
    print(f"{key}\t{total:.0f}\t{count}" if combine else f"{key}\t{total / count:.2f}\t{count}")


for line in sys.stdin:
    key, value, n = line.rstrip("\n").split("\t")
    if key != current:                      # a new key means the last one is complete
        emit(current, total, count)
        current, total, count = key, 0.0, 0
    total += float(value)
    count += int(n)
emit(current, total, count)
