#!/usr/bin/env python3
"""aiter fused_norm_rope_attn_rope_cast on SGLang's interleaved KV rows ([S,528] bytes, data + scale per row) vs
ATOM's separate planes ([S,512] fp8 + [S,16] e8m0), same CSR, at prefill and decode shapes.

usage: PYTHONPATH=<aiter> python3 bench_attn_layout.py   (inside jacchang_dsv41_1203, on an idle GPU)
Each token reads TOPK rows of one request's compressed range (sorted random) and the SWA rows before it.
"""
import sys

# aiter_p2 needs flydsl >= 0.5; /opt/venv keeps 0.4.2 for the image's aiter.
sys.path.insert(0, "/sgl-workspace/pydeps_fly055")
import torch
from aiter.ops.fused_norm_rope_attn_rope_cast import fused_norm_rope_attn_rope_cast

torch.manual_seed(0)
dev = "cuda"
H, D = 64, 512


STRIDES = (528, 576, 640)


def make_cache(rows):
    """{layout: (values, scales)}: interleaved rows at each stride in STRIDES, and separate planes."""
    data = (torch.randn(rows, 512, device=dev) * 0.5).to(torch.float8_e4m3fn).view(torch.uint8)
    scale = 120 + torch.randint(0, 8, (rows, 16), device=dev, dtype=torch.uint8)
    out = {}
    for stride in STRIDES:
        raw = torch.zeros(rows, stride, dtype=torch.uint8, device=dev)
        raw[:, :512], raw[:, 512:528] = data, scale
        out[f"rows {stride}"] = (raw[:, :512].view(torch.float8_e4m3fn), raw[:, 512:528])
    out["split planes"] = (data.view(torch.float8_e4m3fn), scale)
    return out


def csr(rows_per_tok):
    ptr = torch.zeros(len(rows_per_tok) + 1, dtype=torch.int32, device=dev)
    ptr[1:] = torch.cumsum(torch.tensor([len(r) for r in rows_per_tok], device=dev), 0)
    return torch.cat(rows_per_tok).to(torch.int32), ptr


SPAN = 35000  # compressed rows of one request (a 140k context at ratio 4)


def build(T, topk, swa, reqs):
    """Each request: SPAN compressed rows, then a SWA region holding swa - 1 history rows before its tokens."""
    per_req, seg = T // reqs, T // reqs + swa
    pre, ext = [], []
    for r in range(reqs):
        for i in range(per_req):
            pre.append(torch.sort(torch.randperm(SPAN, device=dev)[:topk] + r * SPAN).values)
            s = r * seg + swa - 1 + i
            ext.append(torch.arange(s - swa + 1, s + 1, device=dev))
    return csr(pre), csr(ext), SPAN * reqs, seg * reqs


def run(T, topk, swa, reqs, label):
    (pi, pp), (ei, ep), prefix_rows, swa_rows = build(T, topk, swa, reqs)
    if pi.numel() == 0:
        pi = ei[:1]
    p_caches, s_caches = make_cache(prefix_rows), make_cache(swa_rows)
    q = torch.randn(T, H, D, device=dev, dtype=torch.bfloat16)
    cos = torch.randn(65536, 32, device=dev, dtype=torch.bfloat16)
    sin = torch.randn(65536, 32, device=dev, dtype=torch.bfloat16)
    pos = torch.randint(0, 65536, (T,), device=dev, dtype=torch.int32)
    sink = torch.zeros(H, device=dev, dtype=torch.float32)
    res = {}
    for name in p_caches:
        (pv, ps), (sv, ss) = p_caches[name], s_caches[name]
        f = lambda: fused_norm_rope_attn_rope_cast(q, pv, ps, pi, pp, sv, ss, ei, ep, sink, D ** -0.5,
                                                   cos=cos, sin=sin, positions=pos)
        out = f()
        for _ in range(3):
            f()
        torch.cuda.synchronize()
        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        n = 10 if T > 1024 else 200
        st.record()
        for _ in range(n):
            f()
        en.record()
        torch.cuda.synchronize()
        res[name] = (st.elapsed_time(en) / n * 1e3, out[0].view(torch.uint8).float().sum().item())
    ref = res["split planes"]
    print(f"{label:28s} " + "  ".join(f"{k} {v[0]:8.1f} us ({v[0] / ref[0]:.2f}x)" for k, v in res.items())
          + f"  same output {len({v[1] for v in res.values()}) == 1}", flush=True)


run(16384, 512, 128, 4, "prefill T=16384 topk512")
run(16384, 0, 128, 4, "prefill T=16384 SWA only")
run(120, 512, 128, 20, "verify T=120 topk512")
run(120, 0, 128, 20, "verify T=120 SWA only")
