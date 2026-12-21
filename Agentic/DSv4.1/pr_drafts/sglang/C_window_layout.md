# SGLang PR draft C: DSV4.1 request-window layout in one launch on ROCm

- Source: g9 `0006` (`/tmp/g9p/`), applies cleanly to main `8dd7b1e9de`.
- `dsv41_request_window.py` is shared code. The new path is gated on `_is_hip and pos.is_cuda`, and CUDA keeps the torch path (moved verbatim into `_direct_window_layout_torch`).
- The Triton kernel has nothing HIP-specific. A reviewer may ask why CUDA does not take it too; the answer is that only ROCm was measured.
- **TODO:**
  - Worktree `~/PR/wt-sglang-dsv41-window-layout`.
  - Unit test against `_direct_window_layout_torch`: floor on and off, padding row at position -1, positions below `window`, `capacity` wrap, window 128.
  - Kernel table.
  - E2E on main.
  - Decide whether to gate to `is_gfx95_supported()`.

## Title

`[Perf] [AMD] DSV4.1: One-launch request-window layout on ROCm`

## Summary

`direct_window_layout` builds each decode or verify row's sliding-window KV slots with about ten torch ops: positions minus `arange(window)`, the validity mask, the ring-slot modulo, a `where`, a sum and two casts. On ROCm at about 100 rows, launch latency dominates. This PR computes the indices, lengths, write slots and int64 copies of `req` and `pos` in one Triton program per row, `direct_window_layout_hip`. The kernel follows torch's modulo sign rule for the padding row at position -1.

| | before | after |
|---|---|---|
| launches per call | about 10 | 1 |

## Scope

DeepSeek-V4.1 request-window KV (`dsv41_request_window.direct_window_layout`) on ROCm, decode and target-verify rows. CUDA and CPU tensors keep the torch path unchanged. Outputs are identical in value and dtype.

## Test plan

Base: `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261209` with SGLang `main` `<TODO>`; this PR is the only change. DeepSeek-V4.1-Flash, MI355X, DP attention 8.

* Accuracy

  | Check | Result |
  |---|---|
  | `test/registered/<TODO>/test_dsv41_window_layout_hip.py` (bitwise vs torch path) | TODO |
  | GSM8K | TODO base / TODO PR |

* Perf
    * Kernel Level

      | rows | torch (us) | this PR (us) |
      |---|---|---|
      | 8 | TODO | TODO |
      | 108 | 39 (g9 stack) | 2 (g9 stack) |
      | 512 | TODO | TODO |

    * E2E: AgentX, 1 h, concurrency 512 (TTT/GPU, P90 interactivity): TODO base / TODO PR.
