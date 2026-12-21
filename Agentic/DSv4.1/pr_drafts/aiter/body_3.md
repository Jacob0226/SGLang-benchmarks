## Motivation

At 129 to 256 tokens a rank, DeepSeek-V4.1-Flash's MegaMoE (A8W4, EP8) runs its shared expert's first GEMM on only 62 CTAs, about a quarter of MI355X's 256 CUs. The shared GEMM1 runs only on CUs that are not dispatch producers. `_tune_v41_flash_ep8_a8w4_small` tunes only the 512 bucket, so the 256 bucket keeps the default `shared_dispatch_cu=0` (as many producers as stage1's dispatch), which leaves few free CUs. This PR gives the 256 bucket 128 producers packed into whole XCDs (`shared_dispatch_cu=128`, `shared_dispatch_xcd=True`) and a 128x64x128 `shared_tile`, so the shared GEMM1 gets 254 CTAs on the other XCDs. Other buckets resolve exactly as before.

## Test Plan

MI355X (gfx950), 8 GPUs, `<image tag TODO>`, aiter `6fec74f9d` with and without this commit.

    python3 op_tests/test_mega_moe_v41_shared.py
    torchrun --nproc-per-node 8 <bench script TODO> --dtype a8w4 --tokens <T>   # TODO exact flags

The op test checks the shared tiles against a reference. The benchmark runs the full MegaMoE layer on all 8 ranks with V4.1-Flash's shapes: hidden 5120, shared intermediate 2304, top-k routing over 384 experts. `<T>` is tokens a rank. It is a kernel-level A/B on synthetic routing, not a serving run.

## Test Result

MegaMoE layer, us/call, A8W4 bucket 256 (TODO: full sweep on `6fec74f9d`; these rows are from aiter `86f6e`):

| tokens / rank | before | after |
|---|---|---|
| 160 | 188.4 | 188.4 |
| 224 | 203.9 | **197.1** |

The output is bit-for-bit identical to before. At 224 tokens a rank the layer is 3.3% faster, about 6 us per layer. At 160 it is unchanged. Rows at or above 257 a rank fall in the 512 bucket and resolve to the same config as before, field for field.
