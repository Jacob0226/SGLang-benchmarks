"""Ring pipeline split of each GEMM call in the MegaMoE small-input kernel (wave 0 marks): pre (last kernel mark ->
rg_start), warmup (rg_start -> first MFMA, rg_k0), K loop (rg_k0 -> rg_end) and epilogue (rg_end -> next kernel mark).
Calls are grouped by the kernel mark that precedes them (mm_g1_fetched = GEMM1 tile, mm_g2_ready = GEMM2 unit, ...)."""
import json
import sys
from collections import defaultdict

US = 0.01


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
    acc = defaultdict(lambda: defaultdict(list))
    for evs in launches[lid].values():
        evs.sort()
        seq = [(t, n) for t, _, n in evs]
        ctx = ctx_t = None
        i = 0
        while i < len(seq):
            t, n = seq[i]
            if n.startswith("mm_"):
                ctx, ctx_t = n, t
            elif n == "rg_start":
                k0 = end = nxt = None
                for t2, n2 in seq[i + 1:]:
                    if n2 == "rg_k0" and k0 is None:
                        k0 = t2
                    elif n2 == "rg_end" and end is None:
                        end = t2
                    elif n2.startswith("mm_") and end is not None:
                        nxt = (t2, n2)
                        break
                    elif n2 == "rg_start":
                        break
                if k0 is None or end is None:
                    i += 1
                    continue
                a = acc[ctx]
                a["pre"].append((t - ctx_t) * US)
                a["warmup"].append((k0 - t) * US)
                a["kloop"].append((end - k0) * US)
                if nxt:
                    a[f"epi->{nxt[1][3:]}"].append((nxt[0] - end) * US)
            i += 1
    print(f"== {path} launch {lid} blocks={len(launches[lid])}")
    print(f"{'context':16s} {'metric':22s} {'n':>6s} {'sum/CTA':>8s} {'p10':>7s} {'p50':>7s} {'p90':>7s} {'max':>7s}")
    nb = len(launches[lid])
    for c, a in acc.items():
        for k, v in a.items():
            print(f"{str(c):16s} {k:22s} {len(v):6d} {sum(v) / nb:8.2f} {pct(v, .1):7.2f} {pct(v, .5):7.2f} "
                  f"{pct(v, .9):7.2f} {max(v):7.2f}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
