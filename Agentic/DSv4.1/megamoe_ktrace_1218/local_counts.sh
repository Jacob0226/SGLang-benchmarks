#!/bin/bash
# local_counts (rank-local route slots, no returning remote fetch-add per route) on every small-input bucket of the
# EP8 V4.1-Flash runtime vs the serving tune: correctness on the routes suite, then timing; logs in lc/.
W=/sgl-workspace
O=/shared_nfs/jacchang/dsv41_1125/cycle_1218/mm_bench
export PYTHONPATH=$W/pydeps_fly055:$W/mori:$W/aiter_dsv41
export MORI_SHMEM_HEAP_SIZE=15032385536 PYTHONDONTWRITEBYTECODE=1
mkdir -p $O/lc
cd $O/tests
LC='{"1": {"fused_stage1": {"local_counts": true}}'
for b in 4 8 16 32 64 128 256 512 1024; do
  LC="$LC, \"$b\": {\"fused_stage1\": {\"local_counts\": true}}"
done
LC="$LC}"
BS=${BS:-1,16,64,128,192,256,384}
MM_KNOBS="$LC" timeout 1500 torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite routes --network v41_flash \
  --mtpr 1024 --time-bs $BS > $O/lc/lc_check.log 2>&1
echo "check exit=$?" >> $O/lc/index.txt
for i in 1 2; do
  timeout 1200 torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite routes --network v41_flash \
    --mtpr 1024 --time-only --time-bs $BS > $O/lc/base_$i.log 2>&1
  MM_KNOBS="$LC" timeout 1200 torchrun --nproc-per-node 8 test_mega_moe_v2.py --suite routes --network v41_flash \
    --mtpr 1024 --time-only --time-bs $BS > $O/lc/lc_$i.log 2>&1
done
echo done >> $O/lc/index.txt
