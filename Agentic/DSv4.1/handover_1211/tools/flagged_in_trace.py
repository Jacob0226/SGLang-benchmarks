#!/usr/bin/env python3
"""Which kernels from co_meta_all.py's table actually run in a torch profiler trace, with their GPU time.

usage: flagged_in_trace.py <c22_vs_c23.tsv> <trace.json.gz> [<trace.json.gz> ...]
Prints every traced kernel that is in the table (flagged or not), sorted by total time, with the A/B metadata.
"""
import collections
import csv
import gzip
import json
import subprocess
import sys

table = {}
for r in csv.DictReader(open(sys.argv[1]), delimiter="\t"):
    table[r["kernel"]] = r

tot = collections.Counter()
calls = collections.Counter()
for path in sys.argv[2:]:
    for e in json.load(gzip.open(path, "rt"))["traceEvents"]:
        if e.get("cat") == "kernel" and "dur" in e:
            tot[e["name"]] += e["dur"]
            calls[e["name"]] += 1

names = list(tot)
mangled = [n for n in names if n.startswith("_Z")]
dm = {}
if mangled:
    out = subprocess.run(["c++filt"], input="\n".join(mangled), capture_output=True, text=True).stdout.splitlines()
    dm = dict(zip(mangled, out))
all_us = sum(tot.values())
print(f"traced kernels {len(names)}, total {all_us / 1e3:.1f} ms")
print("share%\ttotal ms\tcalls\tus/call\tmodule\tvgpr c22/c23\tagpr\tvspill\tscratch\twaves/SIMD\tflag\tkernel")
hit = 0
for n in sorted(names, key=lambda x: -tot[x]):
    r = table.get(dm.get(n, n))
    if r is None:
        continue
    hit += 1
    print(f"{100 * tot[n] / all_us:.2f}\t{tot[n] / 1e3:.2f}\t{calls[n]}\t{tot[n] / calls[n]:.1f}\t{r['module']}"
          f"\t{r['vgpr A/B']}\t{r['agpr A/B']}\t{r['vspill A/B']}\t{r['scratch A/B']}\t{r['waves/SIMD A/B']}"
          f"\t{r['flag'] or '-'}\t{dm.get(n, n)[:150]}")
print(f"matched {hit} traced kernels to the aiter table")
