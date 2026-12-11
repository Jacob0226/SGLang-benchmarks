#!/usr/bin/env python3
"""aiter fused_norm_rope_attn_rope_cast across query-row counts T (decode/verify sizes up to a 16K prefill chunk),
H64, for the two DSV4.1 layer shapes: SWA 128 only, and top-k 512 + SWA 128. Compare .so builds by PYTHONPATH /
AITER_JIT_DIR.

usage: PYTHONPATH=<aiter> [AITER_JIT_DIR=...] python3 bench_attn_sweep.py   (inside jacchang_dsv41_1203, idle GPU)
"""
import sys

sys.path.insert(0, "/sgl-workspace/pydeps_fly055")
import torch
from aiter.ops.fused_norm_rope_attn_rope_cast import fused_norm_rope_attn_rope_cast

dev = "cuda"
H, D = 64, 512
cos = torch.randn(65536, 32, device=dev, dtype=torch.bfloat16)
sin = torch.randn(65536, 32, device=dev, dtype=torch.bfloat16)
sink = torch.zeros(H, device=dev, dtype=torch.float32)


def rows(n):
    v = (torch.randn(n, 512, device=dev) * 0.5).to(torch.float8_e4m3fn)
    s = 120 + torch.randint(0, 8, (n, 16), device=dev, dtype=torch.uint8)
    return v, s


def case(T):
    reqs = min(4, T)
    per = T // reqs
    seg = per + 128
    t = torch.arange(T, device=dev)
    r, i = t // per, t % per
    end = r * seg + 127 + i
    swa_i = (end[:, None] - torch.arange(127, -1, -1, device=dev)[None]).reshape(-1).to(torch.int32)
    swa_p = torch.arange(T + 1, device=dev, dtype=torch.int32) * 128
    span = 35000
    top_i = torch.stack([torch.sort(torch.randperm(span, device=dev)[:512]).values + (x // per) * span
                         for x in range(T)]).reshape(-1).to(torch.int32)
    top_p = torch.arange(T + 1, device=dev, dtype=torch.int32) * 512
    return swa_i, swa_p, top_i, top_p


def timed(f, iters):
    for _ in range(3):
        f()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters):
        f()
    en.record()
    torch.cuda.synchronize()
    return st.elapsed_time(en) / iters * 1e3


torch.manual_seed(0)
swa_v, swa_s = rows((16384 // 4 + 128) * 4)
cmp_v, cmp_s = rows(35000 * 4)
print(f"{'T':>6s} {'SWA128 us':>10s} {'topk512+SWA128 us':>18s}")
for T in (16, 48, 96, 192, 512, 1024, 4096, 16384):
    q = torch.randn(T, H, D, device=dev, dtype=torch.bfloat16)
    pos = torch.randint(0, 65536, (T,), device=dev, dtype=torch.int32)
    zero_ptr = torch.zeros(T + 1, device=dev, dtype=torch.int32)
    swa_i, swa_p, top_i, top_p = case(T)
    iters = 200 if T <= 1024 else 20
    swa = timed(lambda: fused_norm_rope_attn_rope_cast(
        q, swa_v, swa_s, swa_i[:1], zero_ptr, swa_v, swa_s, swa_i, swa_p, sink, D ** -0.5,
        cos=cos, sin=sin, positions=pos, q_is_rotated=True), iters)
    top = timed(lambda: fused_norm_rope_attn_rope_cast(
        q, cmp_v, cmp_s, top_i, top_p, swa_v, swa_s, swa_i, swa_p, sink, D ** -0.5,
        cos=cos, sin=sin, positions=pos, q_is_rotated=True), iters)
    print(f"{T:6d} {swa:10.1f} {top:18.1f}", flush=True)
