#!/usr/bin/env python3
"""Mean us a call of every kernel name that both traces run, inside decode steps (one batch range) or prefill passes.

usage: same_kernel_cmp.py --phase decode|prefill [--bs 16-23] [--min-calls 50] sglang_trace.json.gz atom_trace.json.gz

The aiter csrc is identical in both containers, so for aiter's hipcc-built kernels (same name, same shapes)
the ratio is the compiler: SGLang = AMD clang 23 (ROCm 10), ATOM = AMD clang 22 (ROCm 7.2.4).
"""
import argparse
import bisect
import collections
import gzip
import json
import re

DEC = {"sglang": re.compile(r"step\[VERIFY bs=(\d+)"), "atom": re.compile(r"decode\[[^\]]*?bs=(\d+)")}
PRE = {"sglang": re.compile(r"step\[EXTEND"), "atom": re.compile(r"prefill\[")}


def collect(path, fw, phase, lo, hi):
    ev = json.load(gzip.open(path, "rt"))["traceEvents"]
    ann = [e for e in ev if e.get("cat") == "gpu_user_annotation"]
    ks = sorted((e["ts"], e.get("dur", 0), e["name"], tuple(e.get("args", {}).get("grid", [])))
                for e in ev if e.get("ph") == "X" and e.get("cat") == "kernel")
    kst = [k[0] for k in ks]
    if phase == "decode":
        dec = sorted((e["ts"], int(m.group(1))) for e in ann if (m := DEC[fw].match(e["name"])))
        pre = sorted(e["ts"] for e in ann if PRE[fw].match(e["name"]))
        spans = []
        for (s, bs), (e, _) in zip(dec, dec[1:]):
            i = bisect.bisect_left(pre, s)
            if (i < len(pre) and pre[i] < e) or not lo <= bs <= hi:
                continue
            spans.append((s, e))
    else:
        spans = [(e["ts"], e["ts"] + e.get("dur", 0)) for e in ann if PRE[fw].match(e["name"])]
    out = collections.defaultdict(list)
    for s, e in spans:
        for _, d, n, g in ks[bisect.bisect_left(kst, s):bisect.bisect_left(kst, e)]:
            out[(n, g)].append(d)
    return out, len(spans)


ap = argparse.ArgumentParser()
ap.add_argument("--phase", choices=["decode", "prefill"], default="decode")
ap.add_argument("--bs", default="16-23")
ap.add_argument("--min-calls", type=int, default=50)
ap.add_argument("sgl")
ap.add_argument("atom")
a = ap.parse_args()
lo, hi = map(int, a.bs.split("-"))
s, ns = collect(a.sgl, "sglang", a.phase, lo, hi)
t, nt = collect(a.atom, "atom", a.phase, lo, hi)
print(f"{a.phase}: SGLang {ns} spans, ATOM {nt} spans; same (name, grid) with >= {a.min_calls} calls each side")
print(f"{'SGL us':>8s} {'ATOM us':>8s} {'ratio':>6s} {'SGL calls':>9s} {'ATOM calls':>10s}  grid  kernel")
rows = []
for k in s.keys() & t.keys():
    if len(s[k]) >= a.min_calls and len(t[k]) >= a.min_calls:
        ms, mt = sum(s[k]) / len(s[k]), sum(t[k]) / len(t[k])
        rows.append((sum(s[k]) / ns, ms, mt, len(s[k]), len(t[k]), k))
for _, ms, mt, cs, ct, (n, g) in sorted(rows, reverse=True):
    print(f"{ms:8.2f} {mt:8.2f} {ms / mt:6.3f} {cs:9d} {ct:10d}  {list(g)}  {n[:120]}")
