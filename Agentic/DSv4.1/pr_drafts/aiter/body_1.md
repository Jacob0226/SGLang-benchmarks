## Motivation

DeepSeek-V4's FP4 indexer prefill compiles one FlyDSL module per shape key, and the key includes `max_blocks_per_seq` and `block_table_stride`. Both follow the longest sequence in each prefill batch, so a serving run produces far more than 32 keys. `compile_pa_mqa_logits_fp4_prefill` keeps only 32 modules (`lru_cache(maxsize=32)`), so it keeps evicting and recompiling them in the middle of serving. SGLang has patched this to `@cache` in its ROCm Dockerfile since [sgl-project/sglang#37353](https://github.com/sgl-project/sglang/pull/37353) ("fix for v4 fp4 indexer, may be removed in next aiter upgrade"). This PR makes the same change here so that patch can go.

## Test Plan

MI355X (gfx950), `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261209`, aiter `6fec74f9d` with and without this commit.

    python3 op_tests/test_flydsl_pa_mqa_logits_fp4_prefill.py

That is the correctness check: the kernel is unchanged and only the cache policy moves. The compile counts come from an SGLang DeepSeek-V4.1-Flash AgentX serving run at concurrency 512 (DP attention 8, 20 min), reading `compile_pa_mqa_logits_fp4_prefill.cache_info()` at shutdown.

## Test Result

| | `lru_cache(maxsize=32)` | `@cache` |
|---|---|---|
| op test | TODO | TODO |
| distinct keys, 20 min c512 | TODO | TODO |
| compiles (cache misses) | TODO | **TODO** |

The kernel and its launch are unchanged; only how long a compiled module lives changes.
