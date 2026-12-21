# SGLang PR draft A: split-vocab argmax for ROCm `sampling.argmax`

- Source: g9 `0001` + `0004` (`/tmp/g9p/`). **Rewrite before filing.** Main already has the same two-stage split-vocab argmax in `kernels/ops/speculative/row_argmax.py` (`_medium_row_argmax`, used by `div_argmax`). The g9 patch adds a second copy (`argmax_triton.py`); the PR should route to the existing kernel instead (about 6 lines).
- Gate: `torch.version.hip` reaches gfx942 too. Either use `is_gfx95_supported()` or measure MI300 as well.
- **TODO:**
  - Worktree `~/PR/wt-sglang-hip-argmax` off upstream/main.
  - Unit test: tie, NaN, -inf rows, bf16 / fp32, rows 0 / 1 / 512, vocab below and above 16384.
  - Kernel timing of `_medium_row_argmax` (num_warps 4) against the g9 kernel (num_warps 8) at [108, 129280]. If the existing kernel is slower, tune its warps for HIP rather than adding a kernel.
  - E2E on main with the SA image.

## Title

`[Perf] [AMD] sampling: Split-vocab argmax on ROCm`

## Summary

On ROCm, `sampling.argmax` falls back to `torch.argmax`, which reduces each row in one workgroup. The DSpark verify argmax is about 100 rows of a 129,280-token vocabulary, so most of MI355X's 256 CUs sit idle. Main already has a split-vocab Triton argmax (`row_argmax._medium_row_argmax`): one program per 4096-wide slice, then one merge program per row. This PR routes ROCm `sampling.argmax` to it with `ignore_nan=True`, the CUDA JIT kernel's rule. DSpark's simulated-acceptance bonus argmax also calls `sampling.argmax` instead of `Tensor.argmax`.

| | before | after |
|---|---|---|
| ROCm `sampling.argmax` | `torch.argmax`, one workgroup a row | `_medium_row_argmax`, `rows x ceil(vocab / 4096)` programs |

## Scope

ROCm gfx950, `sampling.argmax` for 2-D unit-stride logits with a vocabulary of at least 16384. Narrower or strided inputs keep `torch.argmax`. CUDA keeps its JIT kernel and NPU keeps its operator. Callers: sampler greedy, EAGLE, DFlash and DSpark verify. Ties take the lowest index. NaN never wins, matching CUDA; `torch.argmax` lets NaN win, so a NaN row's pick changes on ROCm. The DSpark simulated-bonus hunk runs only under simulated acceptance (benchmark config).

## Test plan

Base: `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261209` with SGLang `main` `<TODO>`; this PR is the only change. DeepSeek-V4.1-Flash, MI355X, DP attention 8.

* Accuracy

  | Check | Result |
  |---|---|
  | `test/registered/<TODO>/test_rocm_sampling_argmax.py` (ties, NaN, -inf rows, dtypes, sizes) | TODO |
  | GSM8K, DSpark real acceptance | TODO base / TODO PR |

* Perf
    * Kernel Level

      | rows x vocab | `torch.argmax` (us) | this PR (us) |
      |---|---|---|
      | 1 x 129280 | TODO | TODO |
      | 108 x 129280 | 39 (g9 stack) | TODO (g9 kernel: 11) |
      | 512 x 129280 | TODO | TODO |

    * E2E: AgentX, 1 h, concurrency 512 (TTT/GPU, P90 interactivity): TODO base / TODO PR.
