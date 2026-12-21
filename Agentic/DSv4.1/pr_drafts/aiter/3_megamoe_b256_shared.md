# ROCm/aiter PR draft 3: spread V4.1-Flash A8W4 EP8 256-row shared GEMM1 across XCDs

- Branch: `jacob/dsv41-megamoe-b256-shared` at `~/PR/wt-aiter-dsv41-megamoe-b256-shared`, commit `114f857a8` on upstream/main `c04002c78`. Local only; not pushed.
- Measured on aiter `86f6e` with our 8-rank `tools/bench_megamoe_small.py` (at `/shared_nfs/jacchang/dsv41_1125/tools/`).
- **TODO before filing:**
  - Re-measure on `c04002c78`.
  - Sweep every row count in the bucket (129..256 a rank), not only 160 and 224.
  - Attach or upstream the bench script so the command is reproducible from the aiter tree.
- E2E relevance: this only reaches MegaMoE (`--moe-a2a-backend megamoe`, our stack). The SA image's V4.1 path refuses MegaMoE on HIP.
- Labels: none. This only changes V4.1-Flash's A8W4 EP8 tuning, which no CI suite runs.

## Title

`Spread V4.1-Flash A8W4 EP8 256-row shared GEMM1 across XCDs`

## Body

## Motivation

At 129 to 256 tokens a rank, DeepSeek-V4.1-Flash's MegaMoE (A8W4, EP8) runs its shared expert's first GEMM on only 62 CTAs, about a quarter of MI355X's 256 CUs. The shared GEMM1 runs only on CUs with no dispatch producer. `_tune_v41_flash_ep8_a8w4_small` tunes only the 512 bucket, so the 256 bucket keeps the default `shared_dispatch_cu=0` (as many producers as stage1's dispatch), which leaves few free CUs. This PR gives the 256 bucket 128 producers packed into whole XCDs (`shared_dispatch_cu=128`, `shared_dispatch_xcd=True`) and a 128x64x128 `shared_tile`, so the shared GEMM1 gets 254 CTAs on the other XCDs. Other buckets resolve exactly as before.

## Test Plan

MI355X (gfx950), 8 GPUs, `<image tag TODO>`, aiter `c04002c78` with and without this commit.

    python3 op_tests/test_mega_moe_v41_shared.py
    torchrun --nproc-per-node 8 <bench_megamoe_small.py TODO path> --dtype a8w4 --tokens <T>   # TODO exact flags

The op test checks the shared tiles against a reference. The benchmark runs the full MegaMoE layer on all 8 ranks with V4.1-Flash's shapes: hidden 5120, shared intermediate 2304, top-k routing over 384 experts. `<T>` is tokens a rank. It is a kernel-level A/B on synthetic routing, not a serving run.

## Test Result

MegaMoE layer, us/call, A8W4 bucket 256 (aiter `86f6e`; TODO full sweep on `c04002c78`):

| tokens / rank | before | after |
|---|---|---|
| 160 | 188.4 | 188.4 |
| 224 | 203.9 | **197.1** |

The output is bit-for-bit identical to before. At 224 tokens a rank the layer is 3.3% faster, about 6 us per layer. At 160 it is unchanged. Rows at or above 257 a rank fall in the 512 bucket and resolve to the same config as before, field for field.
