#!/usr/bin/env python3
"""Compare per-kernel AMDGPU metadata of two aiter JIT dirs (for example clang 22 vs clang 23 builds of one tree).

usage: co_meta_all.py <llvm-readelf> <jit dir A> <jit dir B> <out prefix>
Scans every <dir>/*.so for embedded gfx950 code objects (uncompressed bundles), reads the kernel metadata and
writes <out>.tsv (all kernels in both) and <out>.flagged.tsv (lower register occupancy, new or larger spill or
scratch in B).
"""
import glob
import os
import re
import struct
import subprocess
import sys
import tempfile

import yaml

KEYS = (".vgpr_count", ".agpr_count", ".sgpr_count", ".vgpr_spill_count", ".sgpr_spill_count",
        ".private_segment_fixed_size", ".group_segment_fixed_size", ".max_flat_workgroup_size")


def code_objects(path):
    data = open(path, "rb").read()
    for m in re.finditer(rb"\x7fELF\x02\x01", data):
        off = m.start()
        if struct.unpack_from("<H", data, off + 18)[0] != 0xE0:
            continue
        shoff, = struct.unpack_from("<Q", data, off + 40)
        shentsize, shnum = struct.unpack_from("<HH", data, off + 58)
        yield data[off:off + shoff + shentsize * shnum]


def load(readelf, jit_dir):
    out = {}
    for so in sorted(glob.glob(f"{jit_dir}/*.so")):
        mod = os.path.basename(so)[:-3]
        for co in code_objects(so):
            with tempfile.NamedTemporaryFile(suffix=".co") as f:
                f.write(co)
                f.flush()
                text = subprocess.run([readelf, "--notes", f.name], capture_output=True, text=True).stdout
            m = re.search(r"---\n(amdhsa\..*?)^\.\.\.", text, re.S | re.M)
            if not m:
                continue
            meta = yaml.safe_load(m.group(1))
            if "gfx950" not in str(meta.get("amdhsa.target", "")):
                continue
            for k in meta.get("amdhsa.kernels", []):
                out[(mod, k[".name"])] = {key: k.get(key, 0) or 0 for key in KEYS}
    return out


def waves_per_simd(r):
    # gfx950: .vgpr_count already counts the AGPRs (unified 512-entry file per lane), granule 8.
    total = max(8, -(-r[".vgpr_count"] // 8) * 8)
    return min(8, 512 // total)


def short(name):
    try:
        dm = subprocess.run(["c++filt", name], capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        dm = name
    return dm.replace("\t", " ")


readelf, a_dir, b_dir, out = sys.argv[1:5]
A, B = load(readelf, a_dir), load(readelf, b_dir)
common = sorted(set(A) & set(B))
hdr = "module\tkernel\tvgpr A/B\tagpr A/B\tvspill A/B\tscratch A/B\twaves/SIMD A/B\tflag\n"
flagged = []
with open(f"{out}.tsv", "w") as f:
    f.write(hdr)
    for key in common:
        a, b = A[key], B[key]
        wa, wb = waves_per_simd(a), waves_per_simd(b)
        flags = []
        if wb < wa:
            flags.append("occupancy")
        if b[".vgpr_spill_count"] > a[".vgpr_spill_count"] or b[".sgpr_spill_count"] > a[".sgpr_spill_count"]:
            flags.append("spill")
        if b[".private_segment_fixed_size"] > a[".private_segment_fixed_size"]:
            flags.append("scratch")
        if b[".agpr_count"] > 0 and a[".agpr_count"] == 0:
            flags.append("agpr")
        row = (f"{key[0]}\t{short(key[1])}\t{a['.vgpr_count']}/{b['.vgpr_count']}\t{a['.agpr_count']}/{b['.agpr_count']}"
               f"\t{a['.vgpr_spill_count']}/{b['.vgpr_spill_count']}"
               f"\t{a['.private_segment_fixed_size']}/{b['.private_segment_fixed_size']}\t{wa}/{wb}\t{','.join(flags)}\n")
        f.write(row)
        if flags:
            flagged.append(row)
with open(f"{out}.flagged.tsv", "w") as f:
    f.write(hdr)
    f.writelines(flagged)
print(f"kernels A {len(A)}, B {len(B)}, common {len(common)}, flagged {len(flagged)}")
for mod in sorted({k[0] for k in common}):
    n = sum(1 for k in common if k[0] == mod)
    nf = sum(1 for r in flagged if r.startswith(mod + "\t"))
    print(f"  {mod}: {n} kernels, {nf} flagged")
