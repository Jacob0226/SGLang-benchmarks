## Summary

Every DSpark decode cycle on the DeepSeek-V4 HIP attention backend builds per-token metadata twice: once for target verify and once for the draft block. Each build is a chain of tiny torch ops: `seq_lens + n`, a `full_like` / `minimum` / `clamp_min_` for the extend lengths, an `arange` add for each token's causal length, and an `arange` / `repeat_interleave` / gather for the request slots. The tensors hold a few hundred elements, so each op costs a launch and almost no work. This PR computes them in one Triton kernel, `expand_same_length`, called from both builds and from `expand_extend_with_same_length`.

| per decode cycle | before | after |
|---|---|---|
| verify metadata launches | TODO | 1 |
| draft-block metadata launches | TODO | 1 |

## Scope

The HIP radix backend only (`DeepseekV4HipRadixBackend`, `deepseek_v4_backend_hip_radix.py`); CUDA cannot reach it. Target verify takes the kernel when the batch carries no per-request extend lengths, so every request extends by the draft token count; a batch that carries them keeps the torch path. Values are identical to the torch ops. The causal lengths are now int32 for int64 `seq_lens` too; `make_core_attn_metadata` already narrows them to int32 first thing. The kernel is plain Triton with no gfx950-specific code, so MI300 takes it as well, and the unit test runs on the AMD kernel-unit suite.

## Test plan

Base: `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261209` with SGLang `main` `25f6c62e69`; this PR is the only change. DeepSeek-V4.1-Flash, MI355X, TP8 / EP8 / DP attention 8, DSpark block 5.

* Accuracy

  | Check | baseline | this PR |
  |---|---|---|
  | `test/registered/kernels/ops/attention/dsv4/test_dsv4_expand_same_length_hip.py` (bitwise vs the torch ops: `bs` 0 / 1 / 7 / 512, `qo_len` 1 / 5 / 6, offset 0 / 5, int32 / int64, short sequences for the clamp) | n/a | TODO |
  | GSM8K, real acceptance | TODO | TODO |

* Perf
    * Kernel Level: verify and draft-block metadata time per decode cycle, from a trace at 64 rows a rank: TODO baseline / TODO this PR.
    * E2E: AgentX, 1 h

      | Concurrency | TTT/GPU baseline | this PR | P90 interactivity baseline | this PR |
      |---|---|---|---|---|
      | 256 | TODO | TODO | TODO | TODO |
      | 384 | TODO | TODO | TODO | TODO |
      | 512 | TODO | TODO | TODO | TODO |
