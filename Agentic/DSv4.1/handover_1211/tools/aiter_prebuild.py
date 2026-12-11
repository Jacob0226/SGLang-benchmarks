"""Build an aiter tree's JIT modules ahead of the first server start (CPU only).
usage: GPU_ARCHS=gfx950 HIP_VISIBLE_DEVICES= PYTHONPATH=<flydsl dir>:<aiter tree> python3 aiter_prebuild.py MOD [MOD ...]
"""

import sys
import time

from aiter.jit import core

for md in sys.argv[1:]:
    t = time.time()
    try:
        a = core.get_args_of_build(md)
        core.build_module(
            md,
            a["srcs"],
            a["flags_extra_cc"],
            a["flags_extra_hip"],
            a["blob_gen_cmd"],
            a["extra_include"],
            a["extra_ldflags"],
            a["verbose"],
            a["is_python_module"],
            a["is_standalone"],
            a["torch_exclude"],
            a.get("third_party", []),
            flags_extra_hip_per_source=a.get("flags_extra_hip_per_source", {}),
        )
        print(f"OK {md} {time.time() - t:.0f}s", flush=True)
    except Exception as e:
        print(f"FAIL {md} {time.time() - t:.0f}s {type(e).__name__}: {e}", flush=True)
