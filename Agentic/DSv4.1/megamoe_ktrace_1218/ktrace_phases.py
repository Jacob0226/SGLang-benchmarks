"""Per-launch phase timeline of the MegaMoE small-input kernel from ktrace marks (wave 0 of every block)."""
import json
import sys
from collections import defaultdict

NS_PER_TICK = 10.0
ORDER = ["mm_entry", "mm_p_tok", "mm_p_sent", "mm_p_counted", "mm_p_drained", "mm_p_ticket", "mm_prod_done",
         "mm_o_srcs", "mm_plan_ready", "mm_g1_done", "mm_g2_start", "mm_g2_done", "mm_sh2_done",
         "mm_comb_done"]


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def load(path):
    d = json.load(open(path))
    names = {v: k for k, v in d["names"].items()}
    launches = defaultdict(lambda: defaultdict(dict))
    for r in d["records"]:
        if r["wave_id"] != 0:
            continue
        launches[r["dispatch_id"]][r["block"][0]][names[r["event_id"]]] = r["ts"]
    return launches


def phases(blocks):
    t0 = min(b["mm_entry"] for b in blocks.values() if "mm_entry" in b)
    out = {}
    for name in ORDER:
        ts = [(b[name] - t0) * NS_PER_TICK / 1000 for b in blocks.values() if name in b]
        if ts:
            out[name] = (len(ts), min(ts), pct(ts, 0.5), pct(ts, 0.9), max(ts))
    g1 = [(b["mm_g1_done"] - b["mm_plan_ready"]) * NS_PER_TICK / 1000 for b in blocks.values()
          if "mm_g1_done" in b and "mm_plan_ready" in b]
    g2 = [(b["mm_g2_done"] - b["mm_g2_start"]) * NS_PER_TICK / 1000 for b in blocks.values()
          if "mm_g2_done" in b and "mm_g2_start" in b]
    gap = [(b["mm_g2_start"] - b["mm_g1_done"]) * NS_PER_TICK / 1000 for b in blocks.values()
           if "mm_g2_start" in b and "mm_g1_done" in b]
    return out, {"g1_span": g1, "g1_to_g2": gap, "g2_span": g2}


def main():
    paths = sys.argv[1:]
    last = int(__import__("os").environ.get("LAST", "3"))
    for path in paths:
        launches = load(path)
        ids = sorted(launches)[-last:]
        print(f"== {path}: {len(launches)} launches, showing last {len(ids)}")
        for lid in ids:
            out, spans = phases(launches[lid])
            print(f"-- launch {lid} blocks={len(launches[lid])}")
            print(f"{'mark':16s} {'n':>5s} {'min':>7s} {'p50':>7s} {'p90':>7s} {'max':>7s}  (us from first entry)")
            for name in ORDER:
                if name in out:
                    n, a, b, c, e = out[name]
                    print(f"{name:16s} {n:5d} {a:7.1f} {b:7.1f} {c:7.1f} {e:7.1f}")
            for k, v in spans.items():
                if v:
                    print(f"{k:16s} {len(v):5d} {min(v):7.1f} {pct(v, .5):7.1f} {pct(v, .9):7.1f} {max(v):7.1f}")


if __name__ == "__main__":
    main()
