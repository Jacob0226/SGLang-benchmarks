#!/usr/bin/env bash
# Build the DSV4.1 SGLang stack inside a rocm/sgl-dev:v1.0.0-rocm10-mi35x-20261202 container (run as root):
#   /sgl-workspace/{aiter_86f6e,pydeps_fly055,sglang_56082}  unpacked from STACK_TAR (built on node 150, 12-09)
#   /sgl-workspace/sglang_dsv41                              sglang_56082 + patches/*.patch
#   /sgl-workspace/aiter_dsv41                               aiter_86f6e + patches/aiter/000[2-9]*.patch (0001 is
#                                                            already in STACK_TAR), with the clang 22 build of
#                                                            module_fused_norm_rope_attn_rope_cast.so (CLANG22_ATTN_SO)
#   /sgl-workspace/pydeps_router_rdr                         sglang_router 0.3.2 (kk's build, request-id routing)
# patches/experimental/ is never applied here (A/B candidates, see the handover md).
# Re-running is a no-op unless the patches changed. ix_agentx_dsv41flash.sh calls it before every SGLang run.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
STACK_TAR=${STACK_TAR:-/shared_nfs/jacchang/dsv41_1125/stack_pkg/stack.tar}
ROUTER_WHEEL=${ROUTER_WHEEL:-/shared_nfs/jacchang/dsv41_1125/kk_router_wheel_rdr/sglang_router-0.3.2-cp38-abi3-manylinux_2_39_x86_64.whl}
# clang 23 (ROCm 10) builds this module's prefill attention 1.45x slower (occupancy 2 -> 1); the image has no
# clang 22, so a clang 22 build of the same source is copied in. Set CLANG22_ATTN_SO= to JIT-build it with the
# image's clang 23 instead (patches/aiter/0002 then recovers most, not all, of the loss).
CLANG22_ATTN_SO=${CLANG22_ATTN_SO-/shared_nfs/jacchang/dsv41_1125/stack_pkg/clang22_module_fused_norm_rope_attn_rope_cast.so}
W=/sgl-workspace

if [ ! -d $W/aiter_86f6e ] || [ ! -d $W/pydeps_fly055 ] || [ ! -d $W/sglang_56082 ]; then
  echo "unpacking $STACK_TAR into $W"
  tar xf "$STACK_TAR" -C $W
fi

# build_tree <base> <dst> <marker> <patch>...
build_tree() {
  local base=$1 dst=$2 sum=$3; shift 3
  if [ "$(cat "$dst/.dsv41_patches" 2>/dev/null)" = "$sum" ]; then return 0; fi
  echo "building $dst from $(basename "$base") + $(for p in "$@"; do basename "$p"; done | tr '\n' ' ')"
  rm -rf "$dst.tmp"
  cp -a "$base" "$dst.tmp"
  for p in "$@"; do patch -d "$dst.tmp" -p1 -s --no-backup-if-mismatch < "$p"; done
  echo "$sum" > "$dst.tmp/.dsv41_patches"
  rm -rf "$dst"
  mv "$dst.tmp" "$dst"
}

SGL_PATCHES=("$HERE"/patches/*.patch)
build_tree $W/sglang_56082 $W/sglang_dsv41 "$(cat "${SGL_PATCHES[@]}" | sha256sum | cut -d' ' -f1)" "${SGL_PATCHES[@]}"

AITER_PATCHES=("$HERE"/patches/aiter/000[2-9]*.patch)
ATTN_SO=aiter/jit/module_fused_norm_rope_attn_rope_cast.so
SUM=$( (cat "${AITER_PATCHES[@]}"; [ -n "$CLANG22_ATTN_SO" ] && md5sum < "$CLANG22_ATTN_SO") | sha256sum | cut -d' ' -f1)
if [ "$(cat $W/aiter_dsv41/.dsv41_patches 2>/dev/null)" != "$SUM" ]; then
  build_tree $W/aiter_86f6e $W/aiter_dsv41 "$SUM" "${AITER_PATCHES[@]}"
  rm -rf $W/aiter_dsv41/aiter/jit/build/module_fused_norm_rope_attn_rope_cast
  if [ -n "$CLANG22_ATTN_SO" ]; then
    cp "$CLANG22_ATTN_SO" "$W/aiter_dsv41/$ATTN_SO"
  else
    rm -f "$W/aiter_dsv41/$ATTN_SO"
  fi
fi

if [ ! -d $W/pydeps_router_rdr/sglang_router ]; then
  pip install -q --no-deps --target $W/pydeps_router_rdr "$ROUTER_WHEEL"
fi
# Same pip set as nodes 150-153 (pip freeze compared on 12-09).
pip show smg > /dev/null 2>&1 || pip install -q --no-deps smg==1.15.0 maturin==1.16.0
echo "stack ready: $W/sglang_dsv41 ($(cut -c1-12 $W/sglang_dsv41/.dsv41_patches)), $W/aiter_dsv41" \
  "($(cut -c1-12 $W/aiter_dsv41/.dsv41_patches), attention .so: ${CLANG22_ATTN_SO:-clang 23 JIT}), flydsl $W/pydeps_fly055"
