# ROCm/aiter PR draft 1: keep every compiled FP4 paged MQA logits prefill module

- Branch: `jacob/dsv41-pa-mqa-cache` at `~/PR/wt-aiter-dsv41-pa-mqa-cache`, commit `99ef9cd4e` on upstream/main `c04002c78`. Local only; not pushed.
- Labels: none. Only DeepSeek-V4 / V4.1 call this kernel, and no CI suite runs them.
- **TODO before filing:**
  - Run the op test on the worktree build.
  - Fill the compile-count row from a 20 min AgentX c512 run. Wrap `compile_pa_mqa_logits_fp4_prefill.cache_info()` in a log line at server shutdown, or count the cache misses with a patched counter.

## Title

`Keep every compiled FP4 paged MQA logits prefill module`

## Body

## Motivation

DeepSeek-V4's FP4 indexer prefill compiles one FlyDSL module per shape key, and the key includes `max_blocks_per_seq` and `block_table_stride`. Both follow the longest sequence in each prefill batch, so a serving run produces far more than 32 keys, and `compile_pa_mqa_logits_fp4_prefill`'s `lru_cache(maxsize=32)` keeps evicting and recompiling modules. SGLang has patched this to `@cache` in its ROCm Dockerfile since [sgl-project/sglang#37353](https://github.com/sgl-project/sglang/pull/37353) ("fix for v4 fp4 indexer, may be removed in next aiter upgrade"). This PR makes the same change here so that patch can go.

## Test Plan

MI355X (gfx950), `<image tag TODO>`, aiter `c04002c78` with and without this commit.

    python3 op_tests/test_flydsl_pa_mqa_logits_fp4_prefill.py

That is the correctness check: the kernel is unchanged and only the cache policy moves. The compile counts come from an SGLang DeepSeek-V4.1-Flash AgentX serving run at concurrency 512 (DP attention 8, 20 min), reading `compile_pa_mqa_logits_fp4_prefill.cache_info()` at shutdown.

## Test Result

| | `lru_cache(maxsize=32)` | `@cache` |
|---|---|---|
| op test | TODO pass | TODO pass |
| distinct keys, 20 min c512 | TODO | TODO |
| compiles (cache misses) | TODO | **TODO = distinct keys** |

The kernel and its launch are unchanged; only how long a compiled module lives changes.
