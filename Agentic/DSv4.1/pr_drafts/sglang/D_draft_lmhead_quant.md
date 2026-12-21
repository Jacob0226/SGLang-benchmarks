# SGLang PR draft D: DSpark fp8 draft lm_head per-row quant in one launch on ROCm

- Source: g9 `0011` (`/tmp/g9p/`), applies cleanly to main `8dd7b1e9de`. Touches `models/dspark.py` (gated `_is_hip and 2-D and unit stride`) and adds `kernels/ops/quantization/fp8_per_row_quant.py`.
- Check that main has no existing per-row fp8 quant kernel that could serve, as happened with draft A. Grep `per_token_quant`, `per_row`, `scaled_fp8_quant` before filing.
- **TODO:**
  - Worktree `~/PR/wt-sglang-dspark-lmhead-quant`.
  - Bitwise unit test against `_fp8_quant_per_row`: bf16 / fp16 input, an all-zero row (the amax clamp), K 5120, M 0 / 1 / 90 / 512.
  - Kernel table.
  - Real-acceptance check: the draft logits must be unchanged.
  - E2E on main.
  - Gate to `is_gfx95_supported()` or test gfx942.

## Title

`[Perf] [AMD] DSpark: One-launch fp8 draft lm_head activation quant`

## Summary

DSpark's fp8 draft lm_head quantizes its hidden states per row before the fp8 GEMM, using about six torch ops: `abs`, `amax`, a float cast, `clamp`, a divide and an fp8 cast. On ROCm at about 90 rows x 5120, launch latency dominates. This PR does the same arithmetic in one Triton program per row, `fp8_quant_per_row`. It divides with `div_rn` and multiplies by the fp32 reciprocal of `fp8_max`, as torch does, so `q` and `scale` match the torch path bit for bit.

## Scope

DSpark fp8 draft lm_head (`models/dspark.py::_fp8_lm_head_matmul`) on ROCm, 2-D hidden states with unit last-dim stride. Other inputs, CUDA and NPU keep `_fp8_quant_per_row`. The GEMM is unchanged.

## Test plan

Base: `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261209` with SGLang `main` `<TODO>`; this PR is the only change. DeepSeek-V4.1-Flash, MI355X, DP attention 8, DSpark block 5.

* Accuracy

  | Check | Result |
  |---|---|
  | `test/registered/<TODO>/test_fp8_quant_per_row.py` (bitwise vs `_fp8_quant_per_row`) | TODO |
  | DSpark real mean accept length | TODO base / TODO PR |
  | GSM8K | TODO base / TODO PR |

* Perf
    * Kernel Level

      | rows x K | torch (us) | this PR (us) |
      |---|---|---|
      | 90 x 5120 | 28.9 (g9 stack) | 2.7 (g9 stack) |
      | 512 x 5120 | TODO | TODO |

    * E2E: AgentX, 1 h, concurrency 512 (TTT/GPU, P90 interactivity): TODO base / TODO PR.
