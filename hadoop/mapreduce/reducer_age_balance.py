#!/usr/bin/env python3
"""Job 5 reducer: clients, mean age, mean balance per band; Pearson r for ALL."""
import math
import sys


def emit(key, s):
    if key is None:
        return
    n, sx, sy, sxx, syy, sxy = s
    line = f"{key}\tclients={n:.0f}\tmean_age={sx / n:.1f}\tmean_balance={sy / n:.2f}"
    if key == "ALL":
        r = (n * sxy - sx * sy) / math.sqrt((n * sxx - sx * sx) * (n * syy - sy * sy))
        line += f"\tpearson_r={r:.4f}"
    print(line)


current, sums = None, [0.0] * 6
for line in sys.stdin:
    key, *values = line.rstrip("\n").split("\t")
    if key != current:
        emit(current, sums)
        current, sums = key, [0.0] * 6
    sums = [a + float(b) for a, b in zip(sums, values)]
emit(current, sums)
