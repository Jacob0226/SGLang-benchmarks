## Motivation

DeepSeek-V4.1-Flash's fused norm / RoPE / attention kernel runs 1.46x to 1.61x slower in prefill when aiter is built with clang 23 instead of clang 22. Its `__launch_bounds__` allows one block per CU for the instances without a split tail. Clang 22 still fits them in 239 to 249 VGPRs at two waves per SIMD. Clang 23 uses 256 VGPRs plus 26 to 31 AGPRs, which halves occupancy. This PR requires two blocks per CU under clang 23 only (`FP8_QK_DECODE_64_MIN_BLOCKS`). Clang 23 then spills about 26 registers, which costs far less than losing half the waves.

## Test Plan

MI355X (gfx950), `<image tag TODO>`, ROCm `<TODO>`, clang 22 `<TODO>` and clang 23 `<TODO>`. The A/B rebuilds aiter's `module_fused_norm_rope_attn_rope_cast` with each compiler, with and without this commit, on aiter `6fec74f9d`.

    python3 op_tests/test_fused_norm_rope_attn_rope_cast.py -b 1 <T> -H 64 --topk 512 --modes unprepared   # TODO confirm the T sweep flags

`-H 64` is V4.1-Flash's head count at attention TP 1 (DP attention). Top-k 512 plus a 128-token sliding window is its sparse prefill. Register counts come from the code object's `.vgpr_count` / `.agpr_count` notes.

## Test Result

Prefill, T = 16384 rows, H = 64, us/call (TODO: re-measure on `6fec74f9d`; these rows are from aiter `86f6e`):

| case | clang 22 | clang 23 before | clang 23 after |
|---|---|---|---|
| top-k 512 + SWA 128 | 1894.8 | 2760.2 | **2017.3** |
| SWA 128 extend | 666.9 | 1071.1 | **819.8** |
| registers | 249 VGPR | 256 VGPR + 26 AGPR | 26 spilled |
| waves / SIMD | 2 | 1 | **2** |

Decode (T = 120) is unchanged at 32 us. Clang 22 builds compile the same as before; forcing two blocks there would cost about 1%, so they keep the old bound. TODO: full T sweep (120 to 16384) on both compilers, showing no row slower than before.
