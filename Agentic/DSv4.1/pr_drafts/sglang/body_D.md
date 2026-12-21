## Summary

DSpark's fp8 draft lm_head quantizes its hidden states per row before the fp8 GEMM. `_fp8_quant_per_row` does this with six torch ops: `abs`, `amax`, a float cast, `clamp`, a divide and an fp8 cast. At about 90 rows of 5120 the work is tiny, so the cost is launch latency. This PR does the same math in one Triton program per row, `fp8_quant_per_row`. It rounds the same way torch does, so the fp8 codes and scales match bit for bit and the draft logits do not change. Main's `quantize_rows_per_token_fp8` (LoRA MoE) rounds differently, so it is not reused.

| | before | after |
|---|---|---|
| draft lm_head activation quant | 6 torch launches | 1 Triton launch |

## Scope

`models/dspark.py::_fp8_lm_head_matmul` on gfx950 (`is_gfx95_supported()`), for 2-D hidden states with unit column stride. Other inputs, MI300, CUDA and NPU keep `_fp8_quant_per_row`. The weight quantization (once, then cached) and the `torch._scaled_mm` GEMM are unchanged.

## Test plan

Base: `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261209` with SGLang `main` `25f6c62e69`; this PR is the only change. DeepSeek-V4.1-Flash, MI355X, TP8 / EP8 / DP attention 8, DSpark block 5, fp8 draft lm_head.

* Accuracy

  | Check | baseline | this PR |
  |---|---|---|
  | `test/registered/kernels/ops/quantization/test_fp8_per_row_quant.py` (bitwise vs the torch reference: rows 0 / 1 / 90 / 512, K 4096 / 5120, bf16 / fp16, an all-zero row, a padded row stride) | n/a | TODO |
  | DSpark mean accept length, real acceptance | TODO | TODO |
  | GSM8K, real acceptance | TODO | TODO |

* Perf
    * Kernel Level: activation quant, bf16, us/call

      | rows x K | torch | this PR |
      |---|---|---|
      | 1 x 5120 | TODO | TODO |
      | 90 x 5120 | TODO | TODO |
      | 512 x 5120 | TODO | TODO |

    * E2E: AgentX, 1 h

      | Concurrency | TTT/GPU baseline | this PR | P90 interactivity baseline | this PR |
      |---|---|---|---|---|
      | 256 | TODO | TODO | TODO | TODO |
      | 384 | TODO | TODO | TODO | TODO |
      | 512 | TODO | TODO | TODO | TODO |
