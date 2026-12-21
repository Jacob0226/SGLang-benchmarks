## Summary

On ROCm, `sampling.argmax` falls back to `torch.argmax`, which reduces each row in one workgroup. A DeepSeek-V4.1-Flash DSpark verify step takes the argmax of about 100 rows over a 129,280-token vocabulary, so about 100 workgroups each scan a whole row while most of MI355X's 256 CUs wait. Main already has a split-vocab Triton argmax, `_medium_row_argmax` in `kernels/ops/speculative/row_argmax.py` (used by `div_argmax`): one program per 4096-wide slice of a row, then one merge program per row. This PR sends gfx950 `sampling.argmax` to it with `ignore_nan=True`. No new kernel.

| | before | after |
|---|---|---|
| gfx950 `sampling.argmax`, wide fp32 rows | `torch.argmax`, one workgroup per row | `_medium_row_argmax`, `rows x ceil(vocab / 4096)` programs, then `rows` merge programs |

## Scope

gfx950 only (`is_gfx95_supported()`), for 2-D fp32 logits with unit column stride, at least one row and a vocabulary of at least 16384. Every other input, MI300, CUDA and NPU keep their current path. Callers are the sampler's greedy branch and the EAGLE, DFlash and DSpark verify argmax. Ties take the lowest index, as before. A NaN is never picked, which is the CUDA JIT kernel's rule; `torch.argmax` picks a NaN, so only a row that holds a NaN can get a different token.

## Test plan

Base: `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261209` with SGLang `main` `25f6c62e69`; this PR is the only change. DeepSeek-V4.1-Flash, MI355X, TP8 / EP8 / DP attention 8, DSpark.

* Accuracy

  | Check | baseline | this PR |
  |---|---|---|
  | `test/registered/kernels/ops/sampling/test_argmax_rocm.py` (first-max reference, ties across slices, NaN, -inf rows, padded rows, inputs that keep `torch.argmax`) | n/a | TODO |
  | GSM8K, real acceptance | TODO | TODO |
  | DSpark mean accept length, real acceptance | TODO | TODO |

* Perf
    * Kernel Level: `sampling.argmax`, fp32, us/call

      | rows x vocab | `torch.argmax` | this PR |
      |---|---|---|
      | 1 x 129280 | TODO | TODO |
      | 108 x 129280 | TODO | TODO |
      | 512 x 129280 | TODO | TODO |
      | 108 x 8192 (below the gate) | TODO | unchanged |
      | 108 x 16384 (at the gate) | TODO | TODO |

    * E2E: AgentX, 1 h

      | Concurrency | TTT/GPU baseline | this PR | P90 interactivity baseline | this PR |
      |---|---|---|---|---|
      | 256 | TODO | TODO | TODO | TODO |
      | 384 | TODO | TODO | TODO | TODO |
      | 512 | TODO | TODO | TODO | TODO |
