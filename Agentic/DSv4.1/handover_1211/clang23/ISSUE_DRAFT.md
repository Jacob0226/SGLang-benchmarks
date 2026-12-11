# [AMDGPU][gfx950] Register regression: same optimized IR needs 287 VGPRs (256 + 31 AGPR, occupancy 1) with clang 23 vs 239 (occupancy 2) with clang 22

## Summary

Codegen of the same optimized bitcode for one gfx950 kernel uses 239 VGPRs with clang 22 and 256 VGPRs plus 31 AGPRs with clang 23. Occupancy drops from 2 to 1, and the kernel is 1.45x slower. The kernel carries `"amdgpu-agpr-alloc"="0"`, but clang 23 still allocates AGPRs. It emits 62 `v_accvgpr_read`/`v_accvgpr_write` that act as VGPR spill slots. clang 22 emits none.

| Compiler | NumVgprs | NumAgprs | Total | Spill | Occupancy | Kernel time (us) |
|---|---|---|---|---|---|---|
| clang 22 (roc-7.2.4 f58b06dc) | 239 | 0 | 239 | 0 | 2 | 1895 |
| clang 23 (8f497e09) | 256 | 31 | 287 | 0 | 1 | 2760 |

- Kernel time is from the full translation unit built by each compiler, measured on MI355X in the same harness.
- If the attribute is forced to `amdgpu-waves-per-eu=2` (`__launch_bounds__(256, 2)`), clang 23 gets back to occupancy 2. It then spills 26 VGPRs and runs in 2017 us, still 6% behind clang 22.

## Reproducer

`kernel.bc` (51 KB, attached) holds one kernel. It was produced by clang 22's `opt` from the HIP source, then reduced with `opt -passes=internalize,globaldce`. Both compilers run codegen only:

```
clang -x ir -target amdgcn-amd-amdhsa -mcpu=gfx950 -O3 -nogpulib -Xclang -disable-llvm-passes -S kernel.bc -o out.s
grep -E "; (NumVgprs|NumAgprs|TotalNumVgprs|Occupancy):" out.s
```

Kernel attributes: `"amdgpu-flat-work-group-size"="1,256"`, `"amdgpu-waves-per-eu"="1"`, `"amdgpu-agpr-alloc"="0"`. The kernel contains 40 MFMA instructions.

## What was tried (clang 23, none recovers 239 VGPRs or occupancy 2)

`-mllvm` options passed to the same codegen:

- `-amdgpu-sched-strategy` (max-ilp, max-memory-clause, iterative-minreg, iterative-maxocc, iterative-ilp)
- `-enable-misched=0`
- `-amdgpu-disable-rewrite-mfma-form-sched-stage`
- `-amdgpu-mfma-vgpr-form`
- pending-queue limit
- GCN RP tracker variants
- disabling the unclustered-high-RP / rematerialization reschedule stages
- partial register uses
- pre-RA scheduling off
- uniform intrinsic combine off
- lower-exec-sync off
- VGPR live-range splitting off
- DCE in RA off
- load scalarization off
- object linking off
- `-vgpr-regalloc=basic`
- load-store vectorizer off
- CodeGenPrepare off

## Expected

clang 23 should be able to allocate this kernel within 256 VGPRs at occupancy 2, as clang 22 does from the same IR, and it should not allocate AGPRs when `"amdgpu-agpr-alloc"="0"`.
