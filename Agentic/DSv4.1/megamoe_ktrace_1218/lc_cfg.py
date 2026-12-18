import json
import os

from aiter.ops.flydsl.kernels.mega_moe import mega_moe_config as mmc

if os.environ.get("MM_KNOBS"):
    for bucket, groups in json.loads(os.environ["MM_KNOBS"]).items():
        entry = mmc._V41_FLASH_EP8_SMALL_KNOBS.setdefault(int(bucket), {})
        for group, fields in groups.items():
            entry[group] = {**entry.get(group, {}), **fields}
    mmc._fused_config.cache_clear()
print("LARGE", mmc.LARGE_M_MTPRS, "SMALL_MAX", mmc.SMALL_M_MAX_MTPR)
for bucket, mtpr in ((64, 512), (128, 512), (256, 512), (256, 1024)):
    cfg = mmc.select_fused_config(bucket, mtpr, world_size=8, experts_per_rank=48, model_dim=5120, inter_dim=2304,
                                  quant="a8w4")
    k = cfg.fused_stage1
    print(bucket, mtpr, "local_counts", k.local_counts, "tok_counters", k.tok_counters, "direct_done", k.direct_done,
          "dispatch_cu", cfg.stage1.num_dispatch_cu)
