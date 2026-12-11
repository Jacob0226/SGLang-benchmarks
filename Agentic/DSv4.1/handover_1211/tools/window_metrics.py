"""Throughput and P90 interactivity of the first N minutes of an AgentX measured phase.

usage: python3 window_metrics.py <result_dir> [<result_dir> ...]
Tokens are prompt + output of profiling-phase requests that end inside the window, per GPU (8).
P90 interactivity is 1000 / p90(inter_token_latency ms), as p90_intvty.py.
"""
import json
import statistics
import sys
from pathlib import Path

WINDOWS_MIN = (10, 15, 20, 30, 45, 60)
GPUS = 8


def records(path):
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            md, m = r.get("metadata", {}), r.get("metrics", {})
            if md.get("benchmark_phase") != "profiling" or md.get("was_cancelled"):
                continue
            yield md, m


for d in sys.argv[1:]:
    path = Path(d) / "aiperf_artifacts" / "profile_export.jsonl"
    rows = []
    for md, m in records(path):
        end = md.get("request_end_ns")
        if end is None:
            continue
        tok = m.get("usage_prompt_tokens", {}).get("value", 0) + m.get("output_sequence_length", {}).get("value", 0)
        rows.append((md["request_start_ns"], end, tok, m.get("inter_token_latency", {}).get("value")))
    if not rows:
        print(f"{d}: no profiling records")
        continue
    t0 = min(r[0] for r in rows)
    last = max(r[1] for r in rows)
    out = []
    for w in WINDOWS_MIN:
        lim = t0 + w * 60e9
        if lim > last:
            break
        sel = [r for r in rows if r[1] <= lim]
        itl = [r[3] for r in sel if r[3]]
        if len(itl) < 20:
            continue
        ttt = sum(r[2] for r in sel) / (w * 60) / GPUS
        p90 = 1000 / statistics.quantiles(itl, n=100, method="inclusive")[89]
        out.append(f"{w}m {ttt:,.0f}/{p90:.1f}")
    print(f"{Path(d).name}: " + "  ".join(out))
