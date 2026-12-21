## Summary

DeepSeek-V4.1 keeps each request's last `window` (128) tokens in a per-request ring buffer. Every decode and verify row needs the ring slot of each of those tokens. `direct_window_layout` builds the slots with about ten torch ops (an `arange` subtract, two masks, a modulo, a `where`, a row sum, casts). At about 100 rows the cost is launch latency. This PR computes the slots, lengths, write slot and int64 copies of `req` and `pos` in one Triton program per row, `direct_window_layout_hip`. It follows torch's modulo sign rule, so a padding row at position -1 writes the same slot as before.

| | before | after |
|---|---|---|
| launches per `direct_window_layout` call | about 10 | 1 |

## Scope

DeepSeek-V4.1's request-window KV (`mem_cache/dsv41_request_window.py`), decode and target-verify rows, on gfx950 (`is_gfx95_supported()`) with GPU tensors and a power-of-two window. CUDA, MI300, CPU tensors and other windows keep the torch path, moved unchanged into `_direct_window_layout_torch`. Outputs are identical in value and dtype. The kernel has no gfx950-specific code; the gate only limits it to the GPU it was measured on.

## Test plan

Base: `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261209` with SGLang `main` `25f6c62e69`; this PR is the only change. DeepSeek-V4.1-Flash, MI355X, TP8 / EP8 / DP attention 8, DSpark.

* Accuracy

  | Check | baseline | this PR |
  |---|---|---|
  | `test/registered/kernels/ops/kvcache/test_dsv41_window_layout_hip.py` (bitwise vs `_direct_window_layout_torch`: rows 1 / 8 / 108 / 512, window 64 / 128, floor on and off, int32 / int64, positions below the window, the ring wrap, a padding row at -1) | n/a | TODO |
  | GSM8K, real acceptance | TODO | TODO |

* Perf
    * Kernel Level: `direct_window_layout`, window 128, us/call

      | rows | torch | this PR |
      |---|---|---|
      | 8 | TODO | TODO |
      | 108 | TODO | TODO |
      | 512 | TODO | TODO |

    * E2E: AgentX, 1 h

      | Concurrency | TTT/GPU baseline | this PR | P90 interactivity baseline | this PR |
      |---|---|---|---|---|
      | 256 | TODO | TODO | TODO | TODO |
      | 384 | TODO | TODO | TODO | TODO |
      | 512 | TODO | TODO | TODO | TODO |
