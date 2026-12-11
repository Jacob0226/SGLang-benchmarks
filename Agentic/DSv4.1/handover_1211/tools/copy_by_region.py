#!/usr/bin/env python3
"""copy/memset kernel time of SGLang decode cycles (VERIFY start to next VERIFY start, bs 16-23), split by region
(VERIFY, DRAFT, gap after verify, gap after draft) and by kernel.

usage: copy_by_region.py trace.json.gz
"""
import bisect
import collections
import gzip
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trace_breakdown import categorize  # noqa: E402

ev = json.load(gzip.open(sys.argv[1], "rt"))["traceEvents"]
ann = sorted((e for e in ev if e.get("cat") == "gpu_user_annotation" and e["name"].startswith("step[")),
             key=lambda e: e["ts"])
ks = sorted((e["ts"], e.get("dur", 0), e["name"], e.get("args", {}).get("stream")) for e in ev
            if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"))
kst = [k[0] for k in ks]
region = collections.Counter()
kern = collections.Counter()
calls = collections.Counter()
n = 0
for a, b, c in zip(ann, ann[1:], ann[2:]):
    m = re.match(r"step\[(\w+) bs=(\d+)", a["name"])
    if not (m and m.group(1) == "VERIFY" and 16 <= int(m.group(2)) <= 23):
        continue
    if not (b["name"].startswith("step[DRAFT") and c["name"].startswith("step[VERIFY")):
        continue
    n += 1
    bounds = [("VERIFY", a["ts"], a["ts"] + a["dur"]), ("gap V->D", a["ts"] + a["dur"], b["ts"]),
              ("DRAFT", b["ts"], b["ts"] + b["dur"]), ("gap D->V", b["ts"] + b["dur"], c["ts"])]
    for name, t0, t1 in bounds:
        for ts, d, kn, _ in ks[bisect.bisect_left(kst, t0):bisect.bisect_left(kst, t1)]:
            if categorize(kn) != "copy/memset":
                continue
            region[name] += d
            short = re.sub(r"std::array.*|\(int.*", "", kn).replace("void at::native::", "")[:110]
            kern[(name, short)] += d
            calls[(name, short)] += 1
print(f"{n} cycles; copy/memset us per cycle: total {sum(region.values()) / n:.0f}")
for r in ("VERIFY", "gap V->D", "DRAFT", "gap D->V"):
    print(f"  {r:9s} {region[r] / n:6.0f}")
print("top kernels (region, us/cycle, calls/cycle, us/call):")
for (r, k), d in kern.most_common(40):
    print(f"  {r:9s} {d / n:6.1f} {calls[(r, k)] / n:5.1f} {d / calls[(r, k)]:6.1f}  {k}")
