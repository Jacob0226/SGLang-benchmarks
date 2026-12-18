#!/bin/bash
# Shared GEMM2 in the head (MM_SH2_HEAD=1) vs at the end, fused shared_in path, aiter_ktrace tree without tracing.
# Both arms share kernel names, so the compile caches stay off. Logs in sh2head_<arm>_<round>.log.
W=/sgl-workspace
O=/shared_nfs/jacchang/dsv41_1125/cycle_1218/mm_bench
export PYTHONPATH=$W/pydeps_fly055:$W/mori:/shared_nfs/jacchang/dsv41_1125/aiter_ktrace
export MORI_SHMEM_HEAP_SIZE=15032385536 PYTHONDONTWRITEBYTECODE=1
export FLYDSL_RUNTIME_ENABLE_CACHE=0 AITER_FLYDSL_AOT_CACHE=0 AITER_MEGA_SHARED_IN=1
cd $O/tests
BS=${BS:-64,128,192,256,384}
for r in 1 2; do
  for arm in ${ARMS:-0 1}; do
    MM_SH2_HEAD=$arm timeout 1500 torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite routes --network v41_flash \
      --mtpr 1024 --shared-in-only --shared-in-time-bs $BS > $O/sh2head_${arm}_$r.log 2>&1
  done
done
echo done > $O/sh2head.done
