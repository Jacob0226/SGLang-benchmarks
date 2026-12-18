"""How many CTAs stream weights (GEMM1 tile, GEMM2 run, shared GEMM2) in each time bucket of one launch."""
import json
import sys
from collections import defaultdict

US = 0.01


def main(path, step=10.0):
    d = json.load(open(path))
    names = {v: k for k, v in d["names"].items()}
    launches = defaultdict(lambda: defaultdict(list))
    for r in d["records"]:
        if r["wave_id"] == 0:
            launches[r["dispatch_id"]][r["block"][0]].append((r["ts"], r["slot"], names[r["event_id"]]))
    blocks = launches[sorted(launches)[-1]]
    t0 = min(t for evs in blocks.values() for t, _, n in evs if n == "mm_entry")
    spans = []  # (start us, end us, kind)
    for evs in blocks.values():
        evs.sort()
        seq = [(t, n) for t, _, n in evs]
        for i, (t, n) in enumerate(seq):
            nxt = seq[i + 1] if i + 1 < len(seq) else None
            if n == "mm_g1_fetched" and nxt and nxt[1] == "mm_g1_tile_end" and nxt[0] - t > 20:
                spans.append(((t - t0) * US, (nxt[0] - t0) * US, "g1"))
            elif n == "mm_g2_ready" and nxt and nxt[1] == "mm_g2_unit_end":
                spans.append(((t - t0) * US, (nxt[0] - t0) * US, "g2"))
            elif n == "mm_g2_done" and nxt and nxt[1] == "mm_sh2_done":
                spans.append(((t - t0) * US, (nxt[0] - t0) * US, "sh2"))
    end = max(e for _, e, _ in spans)
    print(f"== {path}: CTAs streaming per {step:.0f} us bucket (avg over the bucket; 512 CTAs, 2 a CU)")
    print(f"{'t_us':>6s} {'g1':>6s} {'g2':>6s} {'sh2':>6s} {'all':>6s}")
    t = 0.0
    while t < end + step:
        occ = defaultdict(float)
        for s, e, k in spans:
            ov = min(e, t + step) - max(s, t)
            if ov > 0:
                occ[k] += ov / step
        print(f"{t:6.0f} {occ['g1']:6.0f} {occ['g2']:6.0f} {occ['sh2']:6.0f} {sum(occ.values()):6.0f}")
        t += step


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
