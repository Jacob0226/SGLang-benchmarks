"""Per-unit busy / bubble split of the MegaMoE small-input kernel's GEMM1 and GEMM2 loops (wave 0 marks), and the
CTA-time budget of one launch (every CTA's wave 0 from the launch's first entry to its last combine)."""
import json
import sys
from collections import defaultdict

US = 0.01  # 10 ns ticks


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))] if xs else float("nan")


def main(path):
    d = json.load(open(path))
    names = {v: k for k, v in d["names"].items()}
    launches = defaultdict(lambda: defaultdict(list))
    for r in d["records"]:
        if r["wave_id"] == 0:
            launches[r["dispatch_id"]][r["block"][0]].append((r["ts"], r["slot"], names[r["event_id"]]))
    lid = sorted(launches)[-1]
    blocks = launches[lid]
    t0 = min(t for evs in blocks.values() for t, _, n in evs if n == "mm_entry")
    t_end = max(t for evs in blocks.values() for t, _, n in evs if n == "mm_comb_done")
    acc = defaultdict(list)
    budget = defaultdict(float)
    for evs in blocks.values():
        evs.sort()
        seq = [(t, n) for t, _, n in evs]
        first = {}
        for t, n in seq:
            first.setdefault(n, t)
        last = {n: t for t, n in seq}
        budget["launch_skew"] += (first["mm_entry"] - t0) * US
        budget["head (dispatch, plan, shared G1)"] += (first["mm_plan_ready"] - first["mm_entry"]) * US
        # GEMM1 loop: plan ready -> fetch -> tile -> tile end -> fetch ...
        prev_end = first["mm_plan_ready"]
        n_tiles = 0
        g1 = [(t, n) for t, n in seq if n in ("mm_g1_fetched", "mm_g1_tile_end")]
        for i, (t, n) in enumerate(g1):
            if n != "mm_g1_fetched":
                prev_end = t
                continue
            budget["g1 fetch bubble"] += (t - prev_end) * US
            acc["g1_bubble"].append((t - prev_end) * US)
            end = g1[i + 1][0] if i + 1 < len(g1) else t
            if end - t > 20:
                n_tiles += 1
                acc["g1_tile"].append((end - t) * US)
            budget["g1 tile"] += (end - t) * US
        acc["g1_tiles_per_cta"].append(n_tiles)
        budget["g1 -> g2 switch"] += (first["mm_g2_start"] - last["mm_g1_done"]) * US
        # GEMM2 loop: start -> fetch -> (ready wait) -> run -> unit end -> fetch ...
        prev = first["mm_g2_start"]
        n_units = 0
        start = ready = None
        for t, n in seq:
            if t < first["mm_g2_start"]:
                continue
            if n == "mm_g2_fetched":
                budget["g2 fetch bubble"] += (t - prev) * US
                acc["g2_bubble"].append((t - prev) * US)
                start, prev = t, t
            elif n == "mm_g2_ready":
                ready = t
                budget["g2 ready wait"] += (t - start) * US
                acc["g2_ready_wait"].append((t - start) * US)
            elif n == "mm_g2_unit_end":
                budget["g2 run"] += (t - ready) * US
                acc["g2_run"].append((t - ready) * US)
                n_units += 1
                prev = t
        acc["g2_units_per_cta"].append(n_units)
        budget["g2 fetch bubble"] += (last["mm_g2_done"] - prev) * US
        g2_end = last["mm_g2_done"]
        if "mm_sh2_done" in last:
            budget["shared G2"] += (last["mm_sh2_done"] - g2_end) * US
            g2_end = last["mm_sh2_done"]
        budget["combine (wait + reduce)"] += (last["mm_comb_done"] - g2_end) * US
        budget["after own combine"] += (t_end - last["mm_comb_done"]) * US
    total = len(blocks) * (t_end - t0) * US
    print(f"== {path} launch {lid} blocks={len(blocks)} span={(t_end - t0) * US:.1f} us")
    print(f"{'metric':18s} {'n':>6s} {'sum':>9s} {'min':>7s} {'p50':>7s} {'p90':>7s} {'max':>7s}")
    for k, v in acc.items():
        print(f"{k:18s} {len(v):6d} {sum(v):9.1f} {min(v):7.2f} {pct(v, .5):7.2f} {pct(v, .9):7.2f} {max(v):7.2f}")
    print(f"CTA-time budget (sum over CTAs / ({len(blocks)} x span)):")
    for k, v in budget.items():
        print(f"  {k:34s} {100 * v / total:5.1f}%  ({v / len(blocks):6.1f} us per CTA)")
    print(f"  {'(sum)':34s} {100 * sum(budget.values()) / total:5.1f}%")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
