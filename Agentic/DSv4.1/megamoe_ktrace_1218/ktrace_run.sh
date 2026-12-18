#!/bin/bash
# MegaMoE small-input kernel with FlyDSL ktrace marks (aiter_ktrace copy), routed-only, one bs per run.
# KT_TAG: suffix of the output dir / log; KT_KNOBS: file holding an MM_KNOBS json.
W=/sgl-workspace
O=/shared_nfs/jacchang/dsv41_1125/cycle_1218/mm_bench
export PYTHONPATH=$W/pydeps_fly055:$W/mori:/shared_nfs/jacchang/dsv41_1125/aiter_ktrace
export MORI_SHMEM_HEAP_SIZE=15032385536 PYTHONDONTWRITEBYTECODE=1
export FLYDSL_KTRACE_ENABLE=1 FLYDSL_KTRACE_BUFFER_BYTES=$((1536 << 20)) FLYDSL_RUNTIME_ENABLE_CACHE=0
export AITER_FLYDSL_AOT_CACHE=0
[ -n "$KT_KNOBS" ] && export MM_KNOBS="$(cat $KT_KNOBS)"
cd $O/tests
if [ -n "$KT_SHARED" ]; then
  # Fused shared expert (the serving path): dumps land in ktrace/sh<tag>_sh<bs>.
  MM_KTRACE=$O/ktrace/sh$KT_TAG AITER_MEGA_SHARED_IN=1 torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite routes \
    --network v41_flash --mtpr 1024 --shared-in-only --shared-in-time-bs ${BS_LIST// /,} --time-calls 3 \
    --time-trials 2 > $O/ktrace_sh$KT_TAG.log 2>&1
  exit
fi
for bs in ${BS_LIST:-128 64}; do
  MM_KTRACE=$O/ktrace/bs$bs$KT_TAG torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite routes --network v41_flash \
    --mtpr 1024 --time-only --time-bs $bs --time-calls 3 --time-trials 2 > $O/ktrace_bs$bs$KT_TAG.log 2>&1
done
