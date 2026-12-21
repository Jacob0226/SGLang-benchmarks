# ROCm/aiter PR draft 2: keep fp8_qk_decode_64 at two waves a SIMD under clang 23

- Branch: `jacob/dsv41-clang23-occupancy` at `~/PR/wt-aiter-dsv41-clang23-occupancy`, commit `e6af871a6` on upstream/main `c04002c78`. Local only; not pushed.
- The kernel body moved into `fp8_qk_decode_64_step` on main, so this change was ported by hand. The numbers below were measured on aiter `86f6e` with our `tools/bench_attn_rows.py`.
- **TODO before filing:**
  - Rebuild on `c04002c78` with clang 22 and clang 23.
  - Rerun the sweep with the op test's own perf mode, so a reviewer can reproduce it.
  - Fill in the ROCm and compiler versions.
- Related: the LLVM issue draft (same bitcode: 239 VGPRs at occupancy 2 on clang 22, 256 VGPRs + 31 AGPRs at occupancy 1 on clang 23). This PR is the aiter-side workaround and should link that issue once it is filed.
- Labels: none. The kernel is DeepSeek-V4 / V4.1's attention, and no CI suite runs those models.

## Title

`Keep fp8_qk_decode_64 at two waves a SIMD under clang 23`

## Body

## Motivation

DeepSeek-V4.1-Flash's fused norm / RoPE / attention kernel runs 1.46x to 1.61x slower in prefill when aiter is built with clang 23 instead of clang 22. Its `__launch_bounds__` allows one block per CU for the non-split-tail instances. Clang 22 still fits them in 239 to 249 VGPRs at two waves per SIMD. Clang 23 uses 256 VGPRs plus 26 to 31 AGPRs, which halves occupancy. This PR requires two blocks under clang 23 only. Clang 23 then spills about 26 registers, but that costs far less than losing half the waves. Clang 22 builds keep the old bound.

## Test Plan

MI355X (gfx950), `<image tag TODO>`, ROCm `<TODO>`, clang 22 `<TODO>` and clang 23 `<TODO>`. The A/B rebuilds aiter's `module_fused_norm_rope_attn_rope_cast` with each compiler, with and without this commit.

    python3 op_tests/test_fused_norm_rope_attn_rope_cast.py -b 1 <T> -H 64 --topk 512 --modes unprepared   # TODO confirm T sweep flags

`-H 64` is V4.1-Flash's head count at attention TP 1 (DP attention). Top-k 512 plus a 128-token sliding window is its sparse prefill. Register counts come from the code object's `.vgpr_count` / `.agpr_count` notes.

## Test Result

Prefill, T = 16384 rows, H = 64, us/call (aiter `86f6e`; TODO re-measure on `c04002c78`):

| case | clang 22 | clang 23 before | clang 23 after |
|---|---|---|---|
| top-k 512 + SWA 128 | 1894.8 | 2760.2 | **2017.3** |
| SWA 128 extend | 666.9 | 1071.1 | **819.8** |
| registers | 249 VGPR | 256 VGPR + 26 AGPR | 26 spilled |
| waves / SIMD | 2 | 1 | **2** |

Decode (T = 120) is unchanged at 32 us. Clang 22 builds compile the same as before; forcing two blocks there would cost about 1%, so they keep the old bound. TODO: full T sweep (120 .. 16384) on both compilers, showing no row slower than before.
