# [MI355X][ROCm 10.0.0] 8-GPU inference stalls forever in cross-GPU kernels (MegaMoE or RCCL all-reduce): peer flags never observed, memory requests never return

## Summary

SGLang serving DeepSeek-V4.1-Flash on one MI355X node (DP8 attention + EP8 MoE, XGMI) stops making progress at random times: about 8 of 10 one-hour runs stall. Every GPU sits inside a cross-GPU kernel, waiting for another GPU. With the MoE all-to-all in FlyDSL's MegaMoE, the waiting kernel is MegaMoE. With MegaMoE disabled (`--moe-a2a-backend none`, RCCL collectives instead), the run still hung, and all 8 GPUs sat in RCCL's ring all-reduce, each polling a peer flag that never changed. A rocgdb attach (which suspends and resumes the queues) often makes a stalled run continue.

## Environment

| item | value |
|---|---|
| GPU | 8 x AMD Instinct MI355X (gfx950), one node, XGMI |
| host kernel / amdgpu | 6.8.12 / 6.16.13 |
| firmware | CP_MEC 41, RLC 43, SDMA 12, TA_XGMI 20.00.00.14 |
| user space | ROCm 10.0.0 (TheRock wheels: rocm-sdk-core 10.0.0, HIP 7.15.26333), torch 2.11.0+rocm10.0.0 |
| nodes | three different nodes stall the same way |

## What the stalled GPUs are doing (rocgdb, two dumps per rank, 60-80 s apart, no attach before the first dump)

| shape | runs | state |
|---|---|---|
| A | 3 | one rank's MegaMoE waves stopped at ordinary memory instructions (`buffer_load_dwordx4`, `s_waitcnt lgkmcnt(0)`, `v_mfma_ld_scale`, `s_barrier`), same PCs in both dumps; the other 7 ranks poll for it |
| B | 5 | one rank's MegaMoE dispatch still active with 0 waves (finished, never retired); recovered once after the first attach |
| C | 5 | a rank runs nothing although its compute queue has packets, or a dense GEMM's waves never move |
| D (MegaMoE off) | 1 | all 8 ranks inside `ncclDevKernel_Generic_1` (`runRing<bf16, FuncSum, ProtoSimple>`), waves alive in the `s_sleep` / `global_load_dwordx2 ... sc0 sc1` / `buffer_inv sc0 sc1` wait loops; queue read index unchanged for 90 s; GPU use 0% |

- In shape A a wave waits at `s_waitcnt` for 80 s with no PC change: a memory request that never returns, not a software spin.
- In shape D the waves are executing (PCs change between dumps), but each one waits for a flag a peer GPU should have written.

## Ruled out

- Doorbells: an LD_PRELOAD shim on the HSA queue API shows every rank rang the doorbell for its last packet.
- KFD queue eviction: `evicted_ms` does not change during a stall.
- Scratch reclaim; host-memory KV cache offload (disabled); one specific node or GPU (moved with GPU rotation).
- MegaMoE alone: a standalone stress test of the same MegaMoE kernels (11.77 M calls) never stalled.
- CLR submission flags that differ from ROCm 7.2.4 (`DEBUG_CLR_DOORBELL_SKIP=0`, `DEBUG_CLR_USE_MOVDIR64B=0`, `DEBUG_HIP_DYNAMIC_QUEUES=0`, `ROC_CPU_WAIT_FOR_SIGNAL=1`): still stalls.

## Reproducer

- Full workload: SGLang DP8 + EP8, AgentX trace replay at 512 concurrency, stalls within about 1 h. Commands, environment and every dump are attached.
- Torch-only candidate (`ar_stress.py`, attached): a CUDA graph of 40 x (bf16 GEMM, RCCL all_reduce, add), a D2H copy on a side stream and a host sync per step, 8 GPUs. Result: 1 h, 622,852 steps (about 25 M graph-captured all_reduces plus 25 k large eager ones), no stall. The plain graph-captured RCCL ring does not hang on its own, so the trigger needs something more of the serving workload (concurrent streams, custom all-reduce / flag-polling kernels, memory pressure).

## Questions

- What can keep a wave's memory request outstanding for minutes (shape A), or keep a finished dispatch from retiring (shape B), on MI355X with this driver and firmware?
- Why would attaching rocgdb (queue suspend / resume) make a stalled run continue?
- Is there a known coherence or ordering issue for cross-GPU flag writes over XGMI with ROCm 10.0.0 user space?
