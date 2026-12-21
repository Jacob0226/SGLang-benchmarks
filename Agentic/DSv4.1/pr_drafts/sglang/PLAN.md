# SGLang PR plan for the DSV4.1-Flash MI355X stack (2026-12-21)

Rules (sglang-pr skill): one mechanism per PR, measured on plain `main`, no new env flag per optimization, Summary / Scope / Test plan, accuracy (with RULER 32K / 128K when output can change) before perf, self-review with sglang-pr-review, draft PR.

## Tier 1: applies cleanly to main `8dd7b1e9de`, no env flag, no open-PR dependency

| PR | source | mechanism | kernel number (our stack) | output |
|---|---|---|---|---|
| A | g9 `0001` (+ `0004`) | split-vocab Triton argmax | 39 -> 11 us at [108, 129280] | bit-equal (lowest-index tie, NaN never picked) |
| B | g9 `0005` | verify / draft-block prologue in one launch | ~70 us a decode cycle (several launches -> 1) | equal |
| C | g9 `0006` | request-window layout in one launch | 39 -> 2 us at 108 rows | equal |
| D | g9 `0011` | fp8 draft lm_head per-row quant in one launch | 28.9 -> 2.7 us at 90 x 5120 | bitwise torch |

- Drafts are in `A_argmax.md`, `B_verify_prologue.md`, `C_window_layout.md` and `D_draft_lmhead_quant.md`.
- Every one of these still needs work before filing:
  - Narrow the gate. `_is_hip` and `torch.version.hip` also reach MI300 (gfx942); either gate to `is_gfx95_supported()` or test on MI300.
  - Register a unit test on the AMD suite, covering the boundaries: 0 rows, rows below and above the gate, non-contiguous input and graph capture.
  - Re-measure on plain main with the SA image (`lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261209` plus `main` `8dd7b1e9de`), both at kernel level and with E2E AgentX. On plain main the DEP8 path is `moe-a2a-backend none` (see the SA PR), so measure there.
  - Remove the stray `__pycache__/*.pyc` files the g9 commits carry. Also drop the `.gitignore` hunk from `0003`.
- These are small cycle savings (tens of us a cycle on a roughly 25 ms cycle). Each one alone is about +0.1–0.3% E2E, which is within AgentX's 20 min noise. A kernel-level table plus a 1 h AgentX run is the honest evidence. One option is to combine B and C into one "DSV4.1 HIP decode metadata in single launches" PR if a reviewer prefers fewer PRs. That would still be one mechanism: per-cycle metadata launches.

## Tier 2: our kernels, need a rewrite without env flags (each is its own PR)

| source | mechanism | flag to remove | measured on our stack | blocker |
|---|---|---|---|---|
| `patches/0001` K1/K2 | Mega-mHC on HIP + fused attn wo_a | `MEGA_MHC_HIP`, `FUSED_ATTN_WO_A` | c512 TTT +1.1%, P90 +1.6% | must re-measure on main; two mechanisms, so split into two PRs |
| `patches/0002` K3 | top-k CSR cache | `TOPK_CSR_CACHE` | part of g8 | |
| `patches/0003` | static EPLB map in ROCm router gate | `ROUTER_GATE_STATIC_EPLB` | 1 h c512 +2.1% / +4.6% | needs `rocm_router_gate.py` from #54844 (open) |
| `patches/0004` | wo_a fused quant, prefill fused attn, draft radix bytes | several | +0.2% / +1.1% | three mechanisms, so split |
| `patches/0005` | fused q-norm + k-store | `FUSED_QNORM_KSTORE` | 20 min P90 +1.2–1.8% | |
| g9 `0002` | compressed-attn metadata 2D grid | none | | pyc-only conflict; small |
| g9 `0003` | Triton stream mean on HIP | none | | conflicts on main |
| g9 `0007`–`0010`, `0012`–`0014` | draft Mega-mHC, SWA page indices, indexer split-K GEMV, strided commit KV | `DRAFT_MEGA_MHC` | | conflicts; need a port onto main's DSpark code |

## Tier 3: depends on open PRs

- [#54844](https://github.com/sgl-project/sglang/pull/54844): lifts the bounded-replay plus MegaMoE refusal on HIP DP attention, and adds `rocm_router_gate.py`. The SA DEP8 config can switch to MegaMoE only after this merges and lands in an image. Our stack measured `none` about 11% below MegaMoE in throughput.
- [#56082](https://github.com/sgl-project/sglang/pull/56082), [#53528](https://github.com/sgl-project/sglang/pull/53528) (kkHuang-amd) and [#52771](https://github.com/sgl-project/sglang/pull/52771) are open. Tier 2 items that touch the same files wait for them.

## Order

1. SA config PR now (`../sa_inferencex/`); it does not depend on any SGLang or aiter PR.
2. aiter: draft 1 (`@cache`) is ready after the op test. Drafts 2 and 3 need re-measurement on aiter main.
3. SGLang Tier 1 A to D: narrow the gates, add tests, measure on main. Each is about half a day of GPU time.
4. SGLang Tier 2 after #54844 merges, starting with the EPLB gate (largest measured gain), then K1/K2 split.
5. When #54844 and the aiter MegaMoE configs are in a released image, a second SA PR switches DEP8 to `megamoe`.
