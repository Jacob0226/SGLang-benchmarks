# SGLang PR draft B: DSV4 HIP verify / draft-block metadata prologue in one launch

- Source: g9 `0005` (`/tmp/g9p/`), applies cleanly to main `8dd7b1e9de`. Touches only `attn_glue_hip.py` and `deepseek_v4_backend_hip_radix.py` (the HIP backend), so CUDA cannot reach it.
- **TODO:**
  - Worktree `~/PR/wt-sglang-dsv4-hip-verify-prologue`.
  - Unit test comparing `expand_same_length` with the torch expressions it replaces: `qo_len` 1 / 5 / 6, `seq_offset` 0 / n, `bs` 0 / 1 / 512, `per_request` on and off, int32 and int64 `seq_lens`, and seq_lens below `qo_len` for the clamp.
  - Count the launches before and after in one decode cycle (a trace) and fill in the kernel table.
  - E2E on main.
  - Check gfx942: the backend also runs on MI300. Triton-only, so it should be fine, but test it or gate it.

## Title

`[Perf] [AMD] DSV4: One-launch verify and draft-block metadata prologue`

## Summary

Every DSpark decode cycle on the DeepSeek-V4 HIP backend builds the verify and draft-block attention metadata from small torch ops: `seq_lens + n`, the per-request extend lengths, then `expand_extend_with_same_length` for the causal row positions and the repeated request slots. Each op is a separate launch on tensors of a few hundred elements, so the cost is launch latency, not work. This PR computes all four in one Triton launch, `expand_same_length`, and calls it from both prologues.

| per cycle | before | after |
|---|---|---|
| verify prologue launches | TODO | 1 |
| draft-block prologue launches | TODO | 1 |

## Scope

DeepSeek-V4 / V4.1 on the HIP radix attention backend (`DeepseekV4HipRadixBackend`), target-verify and DSpark draft-block metadata only. Outputs have the same values and dtypes as the torch ops they replace. CUDA, the non-radix HIP path and prefill metadata are untouched.

## Test plan

Base: `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261209` with SGLang `main` `<TODO>`; this PR is the only change. DeepSeek-V4.1-Flash, MI355X, DP attention 8, DSpark block 5.

* Accuracy

  | Check | Result |
  |---|---|
  | `test/registered/<TODO>/test_dsv4_hip_expand_same_length.py` (bitwise vs torch) | TODO |
  | GSM8K | TODO base / TODO PR |

* Perf
    * Kernel Level: prologue time per decode cycle from a trace at 64 rows a rank: TODO base / TODO PR (g9 stack: about 70 us a cycle saved).
    * E2E: AgentX, 1 h, concurrency 512 (TTT/GPU, P90 interactivity): TODO base / TODO PR.
