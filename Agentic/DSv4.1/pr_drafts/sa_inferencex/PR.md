# SemiAnalysisAI/InferenceX PR draft: DSV4.1-Flash MI355X SGLang DEP8 c256 / c384 / c512

Status: draft, not filed. Numbers marked TBD come from the 1 h runs on 151 / 152 (12-21 afternoon).

## Files

| file | change |
|---|---|
| `inferencex-e2e/configs/amd-master.yaml` | new key `dsv41flash-fp4-mi355x-sglang-agentic-dspark-dep8` (below) |
| `inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/sglang/mi355x-fp4-mtp/agentic.yaml` | append `agentic_dep8_overrides.yaml` |
| `inferencex-e2e/perf-changelog.yaml` | append the entry below at the physical end |

`amd-master.yaml`, after `dsv41flash-fp4-mi355x-sglang-agentic-dspark` (a separate key, as `dsv41flash-fp4-mi355x-vllm-agentic-dspark-dep8` does, so the sweep reruns only the new points):

```yaml
dsv41flash-fp4-mi355x-sglang-agentic-dspark-dep8:
  image: lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261209@sha256:acf04a5e60cd8596609fde5ff5aa74f20c1c795a6425249f7e14380c3e1ecb0e
  model: deepseek-ai/DeepSeek-V4.1-Flash
  model-prefix: dsv41flash
  runner: cluster:mi355x-amds
  precision: fp4
  framework: sglang
  multinode: false
  srt-recipe-dir: dsv41flash/sglang/mi355x-fp4-mtp
  scenarios:
    agentic-coding:
    - search-space:
      - { gpus-per-worker: 8, tp: 8, ep: 8, dp-attn: true, kv-offloading: none, spec-decoding: mtp, conc-list: [256, 384, 512], srt-recipe: agentic.yaml }
```

`perf-changelog.yaml`, appended:

```yaml
- config-keys:
    - dsv41flash-fp4-mi355x-sglang-agentic-dspark-dep8
  scenario-type:
    - agentic-coding
  description:
    - "Add DeepSeek-V4.1-Flash MI355X SGLang DEP8 AgentX points at concurrency 256, 384 and 512 (TP8, EP8, attention DP8) on the image of the existing SGLang points, lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261209 (sgl-project/sglang 03f956eadd, pinned by digest)."
    - "MoE runs as all-gather, aiter fused MoE and reduce-scatter (moe-a2a-backend none, SGLANG_DP_USE_GATHERV, SGLANG_DP_USE_REDUCE_SCATTER, shared expert per rank): this image refuses aiter MegaMoE for V4.1 on HIP. Decoder SWA bounded replay stays on."
    - "prefill-decode-interval 96 / 80 / 48 at concurrency 256 / 384 / 512, chunked-prefill-size 131072 (16k a rank), shortest-prefill-first, swa-prefix-tails 6144, no KV offloading: the device pool holds the 1 h working set."
    - "HSA_ENABLE_SDMA=0 and GPU_FORCE_BLIT_COPY_SIZE=1048576: ROCr's copy engines and blit queue deadlocked DEP8 under load."
    - "sgl-router session_aware on x-smg-routing-key, as the TP2 DP-attention points."
  pr-link: https://github.com/SemiAnalysisAI/InferenceX/pull/XXXX
```

---

## Title

`[AMD][MI35X] DSV41 sglang mtp agentic: DEP8 c256/c384/c512 / [AMD][MI35X] DSV41 sglang mtp agentic：新增 DEP8 c256/c384/c512`

## Body

## Summary

- Add `dsv41flash-fp4-mi355x-sglang-agentic-dspark-dep8`: DeepSeek-V4.1-Flash AgentX on one MI355X node as TP8 / EP8 with attention DP8, at concurrency 256, 384 and 512. It uses the image of the existing SGLang points, `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261209` (digest-pinned, sglang `03f956eadd`). Config only; no image or harness change.
- MoE is all-gather, aiter fused MoE, then reduce-scatter (`moe-a2a-backend: none`). This image refuses aiter MegaMoE for V4.1 on HIP (`MoE A2A requires CUDA MegaMoE`), and on HIP it allows decoder SWA bounded replay with DP attention only for `none`.
- Prefill-decode interval 96 / 80 / 48 by concurrency. No KV offloading: one rank's device pool holds the 1 h working set.
- `HSA_ENABLE_SDMA=0` and `GPU_FORCE_BLIT_COPY_SIZE=1048576`: ROCr's copy engines and its blit queue deadlocked DEP8 runs under load.
- Frontend: `sgl-router` `session_aware`, as the TP2 DP-attention points.

| Concurrency | TTT/GPU | P90 interactivity | errors |
|---|---|---|---|
| 256 | TBD | TBD | TBD |
| 384 | TBD | TBD | TBD |
| 512 | TBD | TBD | TBD |

1 h AgentX on MI355X (Crusoe), golden acceptance 3.51, this recipe on the image above.

<details>
<summary>Validation details</summary>

- Recipe flags and envs checked against the sglang `03f956eadd` source in the image: every env is read by that tree, `moe-a2a-backend megamoe` fails at start-up with `ValueError: V4.1 vision supports TP/EP/DP and prefill CP without PP; MoE A2A requires CUDA MegaMoE`, and `megamoe` with `enable-decoder-swa-bounded-replay` fails with `--enable-decoder-swa-bounded-replay cannot be combined with DP attention other than attention TP 1 with supported MoE backends yet`.
- The 1 h runs used a launcher equivalent to this recipe outside srt-slurm (same image, args and envs; the image's `/usr/local/bin/sgl-router` with `--session-id-header x-correlation-id`, since the client there sends the session in `x-correlation-id`).
- `python -m infx.matrix.changed --base origin/main`: TBD.

</details>

<details>
<summary>AI model disclosure</summary>

- Model/version: Claude Opus 5.5 (Anthropic), as reported by the Cursor agent runtime.
- Role: checked the recipe against the image's SGLang source, ran the validation runs, drafted the recipe and this description. Reviewed by the author.

</details>

<details>
<summary>PR checklist and change type</summary>

## Type of Change

- [ ] Bug fix
- [ ] New feature
- [x] Configuration change
- [ ] Documentation update
- [ ] Other (please describe)

## Checklist

- [x] I have completed the AI model disclosure and kept it current
- [x] I have tested my changes locally
- [ ] I have updated documentation if necessary
- [ ] **If `python -m infx.matrix.changed --base origin/main` lists affected config keys, I have appended one new entry covering them to the physical end of `inferencex-e2e/perf-changelog.yaml`; if it lists none, I have added none. I have not edited historical entries**
- [ ] **If this PR appends an `inferencex-e2e/perf-changelog.yaml` entry, it carries exactly one primary sweep label** (a maintainer applies it on fork PRs): `full-sweep-fail-fast` (recommended), `full-sweep-enabled`, or `non-canary-full-sweep-enabled`. Optional modifiers `all-evals`, `evals-only`, `agentx-fast`, `evals-last`, and `low-priority` require a primary label; `evals-only` and `agentx-fast` block reuse while applied.
- [ ] **Before merging via reuse, a maintainer with write access to the repository has commented `/use <run_id>` (or the legacy `/reuse-sweep-run`) on this PR**. Do this **only once there is a final full sweep that is all green with evals passing**, since after this comment the primary sweep label will no longer automatically kick off new sweeps. Remove and re-add the primary sweep label to force a new sweep.

</details>

<details>
<summary>中文</summary>

## 概要

- 新增 `dsv41flash-fp4-mi355x-sglang-agentic-dspark-dep8`：DeepSeek-V4.1-Flash 在单个 MI355X 节点上以 TP8 / EP8、attention DP8 运行 AgentX，并发 256、384、512。镜像与现有 SGLang 点相同：`lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261209`（按 digest 固定，sglang `03f956eadd`）。只改配置，不改镜像和测试框架。
- MoE 采用 all-gather、aiter fused MoE、reduce-scatter（`moe-a2a-backend: none`）。该镜像在 HIP 上不允许 V4.1 使用 aiter MegaMoE（`MoE A2A requires CUDA MegaMoE`），且在 HIP 上只有 `none` 能与 DP attention 和 decoder SWA bounded replay 一起使用。
- prefill-decode interval 按并发设为 96 / 80 / 48。不使用 KV offloading：单个 rank 的显存池能容纳 1 小时的工作集。
- `HSA_ENABLE_SDMA=0`、`GPU_FORCE_BLIT_COPY_SIZE=1048576`：ROCr 的 copy engine 和 blit queue 在 DEP8 高负载下发生过死锁。
- 前端：`sgl-router` `session_aware`，与 TP2 DP-attention 点相同。

## 验证

1 小时 AgentX 基准测试结果见上方表格（MI355X，golden acceptance 3.51，本配置，上述镜像）。配置中的参数和环境变量已对照镜像中的 sglang `03f956eadd` 源码检查；`megamoe` 的两种启动失败见上方 Validation details。

## AI 模型使用说明

- 模型/版本：Claude Opus 5.5（Anthropic），由 Cursor agent 运行时报告。
- 工作内容：对照镜像源码检查配置、运行验证、起草配置和本说明；作者已审阅。

</details>

---

## Notes for Jacob (not part of the PR)

- **Override selection follows the naming pattern but is unverified.** The existing SGLang key uses plain `srt-recipe: agentic.yaml`. Its overrides are named `override_tp{tp}_c{conc}`, with a `_dp` suffix for attention DP at EP1 and `_dep` for EP > 1, so the new points are `override_tp8_c{256,384,512}_dep`. Before filing, confirm on a fresh clone that `python -m infx.matrix.changed --base origin/main` picks them up.
- **The new key is optional.** Adding the line to the existing key also works, but then the sweep reruns every SGLang point. The vLLM DEP8 change used a separate `-dep8` key.
- **`enforce-shared-experts-fusion: false` is unverified.** The base sets it to `true`. The validation runs left the flag out entirely. Check that srt-slurm drops a `false` boolean rather than passing `--enforce-shared-experts-fusion false`.
- **These numbers will be below the 1 h results of our stack.** Those were 214,406 / 235.7 at c256, 297,244 / 208.1 at c384 and 382,537 / 169.4 at c512. The image lacks MegaMoE, our kernels and the clang 22 attention build, and on our stack `none` was about 11% lower in throughput than MegaMoE.
- **Start-up hang risk:** 1 of 5 starts on this image (154's first, fresh container) hung on its first warm-up verify step. All ranks sat in `Event.synchronize` with the GPUs at 100%. The other four passed, including two fresh containers, and a fresh container then served c512 for 30 min with 0 errors. InferenceX starts a fresh container for every job, so at this rate a 3-point sweep has a real chance of one hang. Decide whether to file now with this noted, or first repeat fresh-container starts. Runs are in `chains/run_154_1221_sa1209_{hang_bisect,cold_t2b}.sh`.
- The perf-changelog entry gets its PR link after filing. A maintainer applies the sweep label (`full-sweep-fail-fast`).
